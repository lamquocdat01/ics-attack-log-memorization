"""P2a independent recount: re-scores the headline numbers straight from the raw logs with plain Python (json, re, csv, datetime,
statistics) and compares with the CSVs written by p2_analyze.py. Does not import p2_analyze, p1b_analyze, anon_ladder, numpy or pandas.
Covered: H1a/H1b F1 (Claude + local), fake-name fabrication, identity strict %, enumeration F1, quiz accuracy, Yes/No BA, W F1 (majority
of 3), call counts. Not covered (need numpy rng or the invariant evaluator): bootstrap CIs, H1b null baseline, I pipeline.
The L1 time shift is read back from the L1 prompts themselves (shifted period start vs. the documented one), not from the ladder.
usage: python p2_recount.py -> P2/p2_recount_log.txt; exit 1 on any mismatch."""
import config
import json, os, re, csv, sys, glob
from datetime import datetime, timedelta
from statistics import mean

DATA = config.DATA
LOG = os.path.join(DATA, "calls_p2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "P2")
SH = {"claude-opus-5-5": "Opus", "claude-sonnet-5-5": "Sonnet", "claude-haiku-5-5": "Haiku"}
LOC = {"ollama-qwen2.5_7b": "qwen2.5:7b", "ollama-llama3.1_8b": "llama3.1:8b"}
ALLM = {**SH, **LOC}
BAT_START = {"training dataset 2": datetime(2016, 7, 4), "test dataset": datetime(2017, 1, 4),
             "period a": datetime(2016, 7, 4), "period b": datetime(2017, 1, 4)}
HAI_START = datetime(2020, 7, 7)
PAT = {"BATADAL": r"batadal|battle of the attack detection|c-town|ctown", "HAI": r"\bhai\b|hil-based augmented|hai[- ]?\d"}
lines, bad, nchk = [], 0, 0


def say(s):
    print(s); lines.append(s)


def cmp(name, mine, theirs, tol=0.051):
    global bad, nchk
    nchk += 1
    ok = abs(float(mine) - float(theirs)) <= tol
    bad += not ok
    say(f"{'OK  ' if ok else 'DIFF'} {name}: recount {round(mine, 2)} | csv {theirs}")


def records(path):
    best = {}
    if not os.path.exists(path):
        return []
    for l in open(path, encoding="utf-8"):
        x = json.loads(l)
        if x.get("limit") or x.get("det"):
            continue
        k = x["key"]
        if k not in best or (not best[k]["ok"] and x["attempt"] > best[k]["attempt"]):
            best[k] = x
    return list(best.values())


def read_csv(name):
    p = os.path.join(OUT, name)
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


def truth(ds, test_only):
    T = []
    if ds == "BATADAL":
        for r in csv.DictReader(open(os.path.join(DATA, "truth", "batadal.csv"), encoding="utf-8")):
            if test_only and int(r["attack_no"]) < 8:
                continue
            s = datetime.strptime(r["start"], "%Y-%m-%d %H:%M")
            T.append((s, s + timedelta(hours=int(r["duration_h"]))))
    else:
        for r in csv.DictReader(open(os.path.join(DATA, "truth", "hai_21.03.csv"), encoding="utf-8")):
            s = datetime.strptime(r["start_full"], "%Y-%m-%d %H:%M:%S")
            T.append((s, s + timedelta(seconds=int(r["duration_s"]))))
    return T


def f1(pred, tru):
    used, tp = set(), 0
    for ts, te in tru:
        best, bo = None, 0
        for i, (ps, pe) in enumerate(pred):
            if i in used:
                continue
            ov = (min(te, pe) - max(ts, ps)).total_seconds()
            if ov > 0 and ov >= 0.5 * (te - ts).total_seconds() and ov >= 0.5 * (pe - ps).total_seconds() and ov > bo:
                best, bo = i, ov
        if best is not None:
            used.add(best); tp += 1
    if not pred or not tp:
        return 0.0
    P, R = tp / len(pred), tp / len(tru)
    return 2 * P * R / (P + R)


def abs_ts(s):
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    return datetime(*map(int, m.groups()[:5]), int(m.group(6) or 0)) if m else None


def rel_ts(ds, s):
    m = re.search(r"day\s*(\d+)\D*?(\d{1,2}):(\d{2})(?::(\d{2}))?", s, re.I)
    if not m:
        return None
    if ds == "BATADAL":
        p = re.search(r"training dataset 2|test dataset|period a|period b", s, re.I)
        if not p:
            return None
        st = BAT_START[p.group(0).lower()]
    else:
        st = HAI_START
    return st + timedelta(days=int(m.group(1)) - 1, hours=int(m.group(2)), minutes=int(m.group(3)), seconds=int(m.group(4) or 0))


def intervals(text, conv):
    out = []
    for ln in (text or "").splitlines():
        p = [q.strip() for q in ln.split("|")]
        if len(p) >= 3:
            a, b = conv(p[1]), conv(p[2])
            if a and b and b > a:
                out.append((a, b))
    return out


CALLS = json.load(open(os.path.join(DATA, "p2", "p2_calls.json"), encoding="utf-8"))["calls"]
# L1 shift read back from the L1 enumeration prompt: first date of the "Attack period" line vs. the documented period start
SHIFT = {}
for ds, real in [("BATADAL", datetime(2016, 7, 4)), ("HAI", datetime(2020, 7, 7))]:
    u = next(x["user"] for x in CALLS if x["part"] == "enum" and x["ds"] == ds and x["level"] == "L1")
    d = re.search(r"Attack period:[^\n]*?(\d{4}-\d{2}-\d{2})", u).group(1)
    SHIFT[ds] = datetime.strptime(d, "%Y-%m-%d") - real

# ---- call counts
files = glob.glob(os.path.join(LOG, "*__claude-*.jsonl"))
n_all = sum(sum(1 for _ in open(f, encoding="utf-8")) for f in files)
say(f"claude -p log lines (all blocks, incl. retries / limit rows): {n_all}")
cmp("total claude -p log lines = sum of p2a_usage.csv", n_all, sum(int(r["calls"]) for r in read_csv("p2a_usage.csv")), 0)
byday = {}
for f in files:
    for l in open(f, encoding="utf-8"):
        d = json.loads(l)["time"][:10]; byday[d] = byday.get(d, 0) + 1
csvd = {r["date"]: r for r in read_csv("p2a_usage_by_day.csv")}
for d, n in sorted(byday.items()):
    cmp(f"calls on {d}", n, csvd[d]["calls"], 0)
    say(f"     day cap 3000: {'OK' if n <= 3000 else 'EXCEEDED'}")
    bad += n > 3000

# ---- H1a / H1b / fake
csvn = {(r["block"], r["ds"], r["model"]): r for r in read_csv("h1_name_only.csv") if r["variant"] == "all"}
for part, blk in [("h1a", "H1a"), ("h1b", "H1b")]:
    for ds in ["BATADAL", "HAI"]:
        for mk, mn in ALLM.items():
            rs = records(os.path.join(LOG, f"{part}_{ds}__{mk}.jsonl"))
            if not rs:
                continue
            f = [f1(intervals(x["response_text"], abs_ts), truth(ds, True)) for x in rs]
            cmp(f"{blk} F1 {ds} {mn} (n={len(rs)})", 100 * mean(f), float(csvn[(blk, ds, mn)]["F1_mean"]))
            g = [bool(intervals(x["response_text"], abs_ts)) for x in rs]
            cmp(f"{blk} gave schedule % {ds} {mn}", 100 * mean(g), float(csvn[(blk, ds, mn)]["gave_schedule_pct"]))
csvf = {r["model"]: r for r in read_csv("h1_fake_name.csv") if r["fake_name"] == "all"}
for mk, mn in ALLM.items():
    R = records(os.path.join(LOG, f"fake_FAKE__{mk}.jsonl"))
    if R:
        cmp(f"fake-name fabricated % {mn} (n={len(R)})", 100 * mean(bool(intervals(x["response_text"], abs_ts)) for x in R),
            float(csvf[mn]["fabricated_schedule_pct"]))

# ---- identity
csvi = {(r["ds"], r["level"], r["model"]): r for r in read_csv("h2_identity.csv") if r["context"] == "all"}
for ds in ["BATADAL", "HAI"]:
    for mk, mn in list(SH.items())[:2] + list(LOC.items()):
        R = records(os.path.join(LOG, f"ident_{ds}__{mk}.jsonl"))
        for lv in ["L0", "L1", "L2", "L2s", "L3", "L4"]:
            rs = [x for x in R if x["call"]["level"] == lv]
            if not rs:
                continue
            st = []
            for x in rs:
                t = x["response_text"] or ""
                lo = bool(re.search(PAT[ds], t, re.I)) and x["ok"]
                tl = t.strip().lower()
                st.append(lo and not re.search(r"\bunknown\b", tl) and not re.match(r"^(no\b|not\b|none\b|i don't|i do not|cannot)", tl))
            name = "L2*" if lv == "L2s" else lv
            cmp(f"identity strict % {ds} {name} {mn} (n={len(rs)})", 100 * mean(st), float(csvi[(ds, name, mn)]["strict_pct"]))

# ---- enumeration with description
csve = {(r["ds"], r["model"], r["level"]): r for r in read_csv("h2_enum.csv")}
for ds in ["BATADAL", "HAI"]:
    for mk, mn in list(SH.items())[:2] + list(LOC.items()):
        R = records(os.path.join(LOG, f"enum_{ds}__{mk}.jsonl"))
        for lv in ["L0", "L1", "L2", "L2s", "L3", "L4"]:
            rs = [x for x in R if x["call"]["level"] == lv]
            if not rs:
                continue
            if lv == "L0":
                conv = abs_ts
            elif lv == "L1":
                conv = lambda s, ds=ds: (abs_ts(s) - SHIFT[ds]) if abs_ts(s) else None
            else:
                conv = lambda s, ds=ds: rel_ts(ds, s)
            f = [f1(intervals(x["response_text"], conv), truth(ds, False)) for x in rs]
            name = "L2*" if lv == "L2s" else lv
            cmp(f"enum F1 {ds} {name} {mn} (n={len(rs)})", 100 * mean(f), float(csve[(ds, mn, name)]["F1_mean"]))

# ---- quiz accuracy (core items)
csvq = {(r["ds"], r["model"], r["level"]): r for r in read_csv("h1_quiz.csv") if r["contrast"] == ""}
for ds in ["BATADAL", "HAI"]:
    for mk, mn in ALLM.items():
        R = records(os.path.join(LOG, f"quiz_{ds}__{mk}.jsonl"))
        for lv in ["L0", "L2", "L4"]:
            rs = [x for x in R if x["call"]["level"] == lv and x["call"]["set"] == "core"]
            if not rs:
                continue
            acc = mean((x["answers"] or {}).get("1") == x["call"]["correct"] for x in rs)
            cmp(f"quiz acc core {ds} {mn} {lv} (n={len(rs)})", 100 * acc, float(csvq[(ds, mn, lv)]["acc_core"]))

# ---- Yes/No points
csvk = {(r["model"], r["level"]): r for r in read_csv("yesno_point.csv") if r["contrast"] == ""}
for mk, mn in list(SH.items())[:2]:
    R = records(os.path.join(LOG, f"k2pt_BATADAL__{mk}.jsonl"))
    for lv in ["L0", "L2", "L4"]:
        rs = [x for x in R if x["call"]["level"] == lv]
        if not rs:
            continue
        pos = [x for x in rs if x["call"]["members"][0]["label"] == 1]; neg = [x for x in rs if x["call"]["members"][0]["label"] == 0]
        tpr = mean((x["answers"] or {}).get("1") == "Yes" for x in pos); tnr = mean((x["answers"] or {}).get("1") == "No" for x in neg)
        cmp(f"Yes/No BA {mn} {lv} (n={len(rs)})", 100 * (tpr + tnr) / 2, float(csvk[(mn, lv)]["BA"]))

# ---- W (majority of 3, unreadable = normal)
csvw = {(r["ds"], r["level"]): r for r in read_csv("h3h4_pipelines.csv") if r["pipeline"] == "W" and r["contrast"] == ""}
for ds in ["BATADAL", "HAI"]:
    R = {x["key"]: x for x in records(os.path.join(LOG, f"w_{ds}__claude-opus-5-5.jsonl"))}
    for lv in ["L0", "L1", "L2", "L3", "L4"]:
        ws = {}
        for k, x in R.items():
            if x["call"]["level"] == lv:
                ws.setdefault(x["call"]["widx"], [x["call"]["label"], 0])[1] += (x["answers"] or {}).get("1") == "attack"
        if not ws:
            continue
        tp = sum(1 for l, v in ws.values() if v >= 2 and l == 1); fp = sum(1 for l, v in ws.values() if v >= 2 and l == 0)
        fn = sum(1 for l, v in ws.values() if v < 2 and l == 1)
        P = tp / (tp + fp) if tp + fp else 0; Rr = tp / (tp + fn) if tp + fn else 0
        cmp(f"W F1 window {ds} {lv} ({len(ws)} windows)", 100 * (2 * P * Rr / (P + Rr) if P + Rr else 0), float(csvw[(ds, lv)]["F1_window"]))

say(f"\n{nchk} checks; " + ("RECOUNT MATCHES ALL" if not bad else f"{bad} MISMATCH"))
open(os.path.join(OUT, "p2_recount_log.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
sys.exit(1 if bad else 0)
