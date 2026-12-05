import json
import math
import os

TARGET = 100000
CAP = 25000

# platform drift (median weekly log change of established games) per kind of week
ZERO_DRIFT = -0.10
QUIET_DRIFT = -0.015
VIRAL_DRIFT = 0.10
# breakouts per kind of week, as the rules give them
T_RANGE = {"zero": (0, 0), "quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}

# log(growth days + 1) = H0 + HF * log favorites share + HD * drift
# (session length added nothing once favorites were counted)
H0, HF, HD = 2.8, 0.9, 1.09
LAUNCH_G = 0.0
LAUNCH_SHRINK = 0.2
# P(breakout) = sigmoid(A + B * margin), fitted on the 12 practice weeks
A, B = -1.8318, 1.1129


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def num(v, lo):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return lo
    return f if math.isfinite(f) and f >= lo else lo


def clean(g):
    """a game record with sane types and ranges, or None when it cannot be named safely"""
    if not isinstance(g, dict) or not isinstance(g.get("id"), str):
        return None
    try:
        visits = float(g.get("visits"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(visits):
        return None
    d = g.get("daily_visits")
    d = [min(num(x, 0.0), 1e9) for x in d] if isinstance(d, list) else []
    return {
        "id": g["id"],
        "visits": max(0.0, visits),
        "favorites": num(g.get("favorites"), 0.0),
        "avg_session_min": num(g.get("avg_session_min"), 0.0),
        "days_since_release": max(1, int(num(g.get("days_since_release"), 1.0))),
        "daily_visits": d,
    }


def platform_drift(games, days):
    rs = []
    h = days // 2
    for g in games:
        d = g["daily_visits"]
        if len(d) != days or g["days_since_release"] < 2 * days + 30:
            continue
        a, b = sum(d[:h]), sum(d[h:])
        if a > 50 * h and b > 0:
            rs.append(math.log(b / a) * 7.0 / h)
    return median(rs)


def regime(drift):
    if drift < ZERO_DRIFT:
        return "zero"
    if drift < QUIET_DRIFT:
        return "quiet"
    if drift < VIRAL_DRIFT:
        return "normal"
    return "viral"


def despike(d):
    # a one-day spike fades over the following days: from the jump on, use the level before it
    n = len(d)
    for i in range(3, n):
        pre = d[max(0, i - 5):i]
        if d[i] > 4.0 * median(pre) + 30 and d[i] > 2.5 * max(pre) + 30:
            return d[:i] + [median(d[:i])] * (n - i)
    return list(d)


def margin(g, drift):
    """log of projected 30-day visits over the visits still needed to reach the target"""
    d = g["daily_visits"]
    n = min(g["days_since_release"], len(d))
    if n == 0:
        return -30.0
    lg = [math.log1p(x) for x in despike(d[len(d) - n:])]
    level = sum(lg[-3:]) / len(lg[-3:])
    if n >= 8:
        gr = slope(lg)
    else:
        # launches: a few noisy days, so pull the slope toward a prior
        gr = LAUNCH_SHRINK * slope(lg) + (1 - LAUNCH_SHRINK) * LAUNCH_G
    gr = max(-0.2, min(0.35, gr))
    fav = g["favorites"] / max(1, g["visits"])
    lfav = math.log(min(fav, 1.0) + 0.01) - math.log(0.06)
    # growth lasts longer for games that keep their players
    hz = math.exp(min(5.0, H0 + HF * lfav + HD * drift)) - 1
    base = math.exp(level + gr)
    dd = drift / 7.0
    proj = sum(base * math.exp(gr * min(t, hz) + dd * t) for t in range(1, 31))
    return math.log1p(proj) - math.log1p(TARGET - g["visits"])


def probs(games, drift):
    out = []
    for g in games:
        if g["visits"] < CAP:
            z = A + B * margin(g, drift)
            out.append((1 / (1 + math.exp(-max(-30.0, min(30.0, z)))), g["id"]))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out


def choose(scored, reg):
    # list length with the best expected score, over the week kind's breakout counts
    lo, hi = T_RANGE[reg]
    if hi == 0 or not scored:
        return []
    disc = [1 / math.log2(i + 2) for i in range(10)]
    cum = [0.0]
    for v in disc:
        cum.append(cum[-1] + v)
    sizes = range(lo, hi + 1)
    best_k, best_v, gain = 1, -1.0, 0.0
    for k in range(1, min(10, len(scored)) + 1):
        gain += scored[k - 1][0] * disc[k - 1]
        v = gain * sum(1 / cum[max(k, min(t, 10))] for t in sizes) / len(sizes)
        if v > best_v + 1e-12:
            best_k, best_v = k, v
    return [gid for _, gid in scored[:best_k]]


def forecast(snap):
    raw = snap.get("games") if isinstance(snap, dict) else None
    games, seen = [], set()
    for g in raw if isinstance(raw, list) else []:
        c = clean(g)
        if c is not None and c["id"] not in seen:
            seen.add(c["id"])
            games.append(c)
    if not games:
        return []
    days = max(len(g["daily_visits"]) for g in games)
    if days < 14:
        # the brief's short example: no platform drift to read, so treat it as a
        # normal week and keep the games whose own growth reaches the target
        keep = set()
        for g in games:
            if g["visits"] < CAP:
                lg = [math.log1p(x) for x in g["daily_visits"] if x > 0]
                if len(lg) >= 3 and slope(lg) > 0.15 and margin(g, 0.0) > -1.0:
                    keep.add(g["id"])
        return [gid for _, gid in probs(games, 0.0) if gid in keep][:10]
    drift = platform_drift(games, days)
    return choose(probs(games, drift), regime(drift))


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(ind)):
        src = os.path.join(ind, name)
        if not name.endswith(".in") or len(name) <= 3 or not os.path.isfile(src):
            continue
        try:
            with open(src, encoding="utf-8-sig") as fh:
                ranked = forecast(json.load(fh))
        except Exception:
            ranked = []
        path = os.path.join(outd, name[:-3] + ".out")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
        os.chmod(path, 0o644)


if __name__ == "__main__":
    main()
