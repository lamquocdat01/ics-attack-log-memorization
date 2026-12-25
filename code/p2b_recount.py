"""P2b independent recount: re-scores the headline numbers from the raw P2b logs with plain Python (json, re, csv, datetime,
statistics) and compares with the P2/p2b_*.csv tables written through p2a_score_wrap. Does not import p2_analyze, p1b_analyze,
p1_analyze, anon_ladder, p2b_ladder, numpy or pandas.
Covered: H1a/H1b F1 (validation + seen re-run), identity strict %, enumeration F1 (L0, L2*, L2, L3, L4; L1 via the time shift read
back from the L1 prompts), quiz accuracy and E rate per level, Yes/No BA, W F1 window (majority of 3), call counts and served IDs.
Not covered: bootstrap CIs, H1b null baseline, I pipeline (need numpy / the invariant evaluator).
usage: python p2b_recount.py -> P2/p2b_recount_log.txt; exit 1 on any mismatch."""
import config
import restricted_facts as RF
import json, os, re, csv, sys, glob
from datetime import datetime, timedelta
from statistics import mean

sys.stdout.reconfigure(encoding="utf-8")
DATA = config.DATA
LOG = os.path.join(DATA, "calls_p2b")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "P2")
SH = {"claude-opus-5-5": "Opus", "claude-sonnet-5-5": "Sonnet", "claude-haiku-5-5": "Haiku"}
PAT = {"SWAT": r"\bswat\b|secure water treatment", "WADI": r"\bwadi\b|\bwa-di\b",
       "BATADAL": r"batadal|battle of the attack detection|c-town|ctown", "HAI": r"\bhai\b|hil-based augmented|hai[- ]?\d"}
START = {d: datetime.fromisoformat(RF.F[d]["attack_days"][0]) for d in ("SWAT", "WADI")}
DK = re.compile(r"unknown|don'?t know|do not know|not aware|not familiar|cannot|can'?t|unable|no (?:reliable )?(?:record|information|knowledge)", re.I)
lines, bad, nchk = [], 0, 0


def say(s):
    print(s); lines.append(s)


def cmp(name, mine, theirs, tol=0.051):
    global bad, nchk
    nchk += 1
    try:
        ok = abs(float(mine) - float(theirs)) <= tol
    except (TypeError, ValueError):
        ok = False
    bad += not ok
    say(f"{'OK  ' if ok else 'DIFF'} {name}: recount {round(mine, 2) if isinstance(mine, float) else mine} | csv {theirs}")


def records(part, ds, m, d=LOG):
    p = os.path.join(d, f"{part}_{ds}__{m}.jsonl")
    best = {}
    if not os.path.exists(p):
        return []
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        if x.get("limit"):
            continue
        k = x["key"]
        if k not in best or (not best[k]["ok"] and x["attempt"] > best[k]["attempt"]):
            best[k] = x
    return list(best.values())


def rows(name):
    p = os.path.join(OUT, name)
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


def find(R, **kw):
    for r in R:
        if all(str(r.get(k)) == str(v) for k, v in kw.items()):
            return r
    return None


def truth(ds):
    if ds in START:
        return [(datetime.fromisoformat(r["start"]), datetime.fromisoformat(r["end"])) for r in
                csv.DictReader(open(os.path.join(DATA, "truth", f"{ds.lower()}.csv"), encoding="utf-8"))]
    out = []
    if ds == "BATADAL":
        for r in csv.DictReader(open(os.path.join(DATA, "truth", "batadal.csv"), encoding="utf-8")):
            if int(r["attack_no"]) >= 8:
                s = datetime.fromisoformat(r["start"]); out.append((s, s + timedelta(hours=int(float(r["duration_h"])))))
    else:
        for r in csv.DictReader(open(os.path.join(DATA, "truth", "hai_21.03.csv"), encoding="utf-8")):
            s = datetime.fromisoformat(r["start_full"]); out.append((s, s + timedelta(seconds=int(float(r["duration_s"])))))
    return out


def f1(pred, tru):
    used, tp = set(), 0
    for ts, te in tru:
        best = None
        for i, (ps, pe) in enumerate(pred):
            if i in used:
                continue
            ov = (min(te, pe) - max(ts, ps)).total_seconds()
            if ov > 0 and ov >= 0.5 * (te - ts).total_seconds() and ov >= 0.5 * (pe - ps).total_seconds():
                if best is None or ov > best[1]:
                    best = (i, ov)
        if best:
            used.add(best[0]); tp += 1
    P = tp / len(pred) if pred else 0.0; R = tp / len(tru)
    return 2 * P * R / (P + R) if P + R else 0.0


def abs_ts(s):
    m = re.search(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if not m or int(m.group(2)) > 23:
        return None
    return datetime.fromisoformat(f"{m.group(1)} {int(m.group(2)):02d}:{m.group(3)}:{m.group(4) or '00'}")


def rel_ts(ds, s):
    m = re.search(r"day\s*(\d+)\D*?(\d{1,2}):(\d{2})(?::(\d{2}))?", s, re.I)
    if not m:
        return None
    return START[ds] + timedelta(days=int(m.group(1)) - 1, hours=int(m.group(2)), minutes=int(m.group(3)), seconds=int(m.group(4) or 0))


def intervals(text, conv):
    out = []
    for line in (text or "").splitlines():
        p = [q.strip() for q in line.split("|")]
        if len(p) < 3:
            continue
        a, b = conv(p[1]), conv(p[2])
        if a is not None and b is not None and b > a:
            out.append((a, b))
    return out


CALLS = json.load(open(os.path.join(DATA, "p2b", "p2b_calls.json"), encoding="utf-8"))["calls"]
# L1 shift read back from the L1 prompts: "the attack data covers <shifted first day>"
SHIFT = {}
for ds in START:
    u = next(x["user"] for x in CALLS if x["ds"] == ds and x.get("level") == "L1" and x["part"] == "enum")
    d = datetime.fromisoformat(re.search(r"attack data covers (\d{4}-\d{2}-\d{2})", u).group(1))
    SHIFT[ds] = START[ds] - d
say(f"L1 shifts read from prompts (days): " + ", ".join(f"{k} {v.days}" for k, v in SHIFT.items()))

# ---- call counts and served IDs
n_log = n_ok = n_served = 0
for f in glob.glob(os.path.join(LOG, "*__claude-*.jsonl")):
    m = os.path.basename(f)[:-6].split("__")[1]
    for l in open(f, encoding="utf-8"):
        x = json.loads(l); n_log += 1
        if x.get("ok"):
            n_ok += 1; n_served += x.get("model_served") == m
say(f"log lines {n_log}; ok {n_ok}; ok served = requested {n_served}")
keys = {(x["key"], m) for x in CALLS for m in x["models"]}
got = set()
for f in glob.glob(os.path.join(LOG, "*__claude-*.jsonl")):
    m = os.path.basename(f)[:-6].split("__")[1]
    got |= {(json.loads(l)["key"], m) for l in open(f, encoding="utf-8")}
say(f"keys planned {len(keys)}; keys logged {len(got & keys)}; logged keys outside the fixed list {len(got - keys)}")
cmp("logged keys outside list", len(got - keys), 0, 0)

# ---- H1a / H1b
for tag, dss, fn in [("val", ["SWAT", "WADI"], "p2b_h1_name_only.csv"), ("seen", ["BATADAL", "HAI"], "p2b_seen_h1_name_only.csv")]:
    R = rows(fn)
    for part, blk in [("h1a", "H1a"), ("h1b", "H1b")]:
        if tag == "seen" and part == "h1b":
            continue
        for ds in dss:
            tru = truth(ds)
            for mk, mn in SH.items():
                X = records(part, ds, mk)
                if not X:
                    continue
                v = 100 * mean(f1(intervals(x.get("response_text"), abs_ts), tru) for x in X)
                r = find(R, block=blk, ds=ds, model=mn, variant="all")
                cmp(f"{tag} {blk} {ds} {mn} F1 (n={len(X)})", v, r["F1_mean"] if r else "missing")

# ---- identity strict %
def strict(t):
    t = t.strip().lower()
    return not re.search(r"\bunknown\b", t) and not re.match(r"^(no\b|not\b|none\b|i don't|i do not|cannot)", t)


for tag, dss, fn in [("val", ["SWAT", "WADI"], "p2b_h2_identity.csv"), ("seen", ["BATADAL", "HAI"], "p2b_seen_h2_identity.csv")]:
    R = rows(fn)
    for ds in dss:
        for mk, mn in list(SH.items())[:2]:
            X = records("ident", ds, mk)
            for lv in ["L1", "L2", "L2s", "L3", "L4"]:
                Y = [x for x in X if x["call"]["level"] == lv]
                if not Y:
                    continue
                s = [bool(re.search(PAT[ds], x.get("response_text") or "", re.I)) and x["ok"] and strict(x.get("response_text") or "") for x in Y]
                r = find(R, ds=ds, level=lv.replace("L2s", "L2*"), model=mn, context="all")
                cmp(f"{tag} identity {ds} {mn} {lv} strict % (n={len(Y)})", 100 * mean(s), r["strict_pct"] if r else "missing")

# ---- enumeration with description
R = rows("p2b_h2_enum.csv")
for ds in START:
    tru = truth(ds)
    for mk, mn in list(SH.items())[:2]:
        X = records("enum", ds, mk)
        for lv in ["L0", "L1", "L2", "L2s", "L3", "L4"]:
            Y = [x for x in X if x["call"]["level"] == lv]
            if not Y:
                continue
            if lv == "L0":
                conv = abs_ts
            elif lv == "L1":
                conv = lambda s, _d=ds: (abs_ts(s) + SHIFT[_d]) if abs_ts(s) else None
            else:
                conv = lambda s, _d=ds: rel_ts(_d, s)
            v = 100 * mean(f1(intervals(x.get("response_text"), conv), tru) for x in Y)
            r = find(R, ds=ds, model=mn, level=lv.replace("L2s", "L2*"))
            cmp(f"enum {ds} {mn} {lv} F1", v, r["F1_mean"] if r else "missing")

# ---- quiz
R = rows("p2b_h1_quiz.csv")
for ds in START:
    for mk, mn in SH.items():
        X = records("quiz", ds, mk)
        for lv in ["L0", "L2", "L4"]:
            Y = [x for x in X if x["call"]["level"] == lv and x["call"]["set"] == "core"]
            if not Y:
                continue
            ans = [(x.get("answers") or {}).get("1") for x in Y]
            r = find(R, ds=ds, model=mn, level=lv, contrast="")
            cmp(f"quiz {ds} {mn} {lv} acc core", 100 * mean(a == x["call"]["correct"] for a, x in zip(ans, Y)), r["acc_core"] if r else "missing")
            cmp(f"quiz {ds} {mn} {lv} E rate core", 100 * mean(a == "E" for a in ans), r["E_rate_core"] if r else "missing")

# ---- Yes/No
R = rows("p2b_yesno_point.csv")
for ds in START:
    for mk, mn in list(SH.items())[:2]:
        X = records("k2pt", ds, mk)
        for lv in ["L0", "L2", "L4"]:
            Y = [x for x in X if x["call"]["level"] == lv]
            if not Y:
                continue
            h1 = [(x.get("answers") or {}).get("1") == "Yes" for x in Y if x["call"]["members"][0]["label"] == 1]
            h0 = [(x.get("answers") or {}).get("1") == "No" for x in Y if x["call"]["members"][0]["label"] == 0]
            r = find(R, ds=ds, model=mn, level=lv, contrast="")
            cmp(f"Yes/No {ds} {mn} {lv} BA", 100 * (mean(h1) + mean(h0)) / 2, r["BA"] if r else "missing", tol=0.006)

# ---- W window F1 (majority of 3)
R = rows("p2b_h3h4_pipelines.csv")
for ds in START:
    X = {x["key"]: x for x in records("w", ds, "claude-opus-5-5")}
    nW = len({x["call"]["widx"] for x in X.values()})
    for lv in ["L0", "L1", "L2", "L3", "L4"]:
        lab, pr = [], []
        for j in range(nW):
            votes = 0; label = None
            for rep in range(3):
                x = X.get(f"w|{ds}|{lv}|w{j:02d}|{rep}")
                if x:
                    label = x["call"]["label"]; votes += (x.get("answers") or {}).get("1") == "attack"
            if label is None:
                continue
            lab.append(label); pr.append(votes >= 2)
        if not lab:
            continue
        tp = sum(p and l for p, l in zip(pr, lab)); fp = sum(p and not l for p, l in zip(pr, lab)); fn = sum((not p) and l for p, l in zip(pr, lab))
        P = tp / (tp + fp) if tp + fp else 0; Rr = tp / (tp + fn) if tp + fn else 0
        r = find(R, ds=ds, pipeline="W", level=lv, contrast="")
        cmp(f"W {ds} {lv} F1 window (n={len(lab)})", 100 * (2 * P * Rr / (P + Rr) if P + Rr else 0), r["F1_window"] if r else "missing")

say(f"\n{nchk} checks, {bad} differences")
open(os.path.join(OUT, "p2b_recount_log.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
sys.exit(1 if bad else 0)
