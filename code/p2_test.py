"""P2a tests: (1) H1b null baseline on made-up data; (2) every prompt of the fixed P2 call list: no leak at anonymised levels,
no confirmation-set name, no other HAI version; (3) prompts reused from P1/P1b equal a rebuild with the current code; (4) counts.
The ladder tests (test_anon_ladder.py, p1b_test_ladder.py) are run separately and must pass too.
usage: python p2_test.py   (PASS/FAIL per check; exit 1 on any FAIL)"""
import json, re, sys, os
import numpy as np, pandas as pd
import anon_ladder as A
import p1_run as P1
import p1b_run as P1B
import p2_run as R
import p2_analyze as Z
import p1b_analyze as PB

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if not ok and info != "" else ""))
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- (1) null baseline, made-up truth
T0 = pd.Timestamp("2001-01-01 00:00")
fake_tru = [(T0 + pd.Timedelta(hours=h), T0 + pd.Timedelta(hours=h + d), ["X"]) for h, d in [(10, 5), (50, 24), (100, 2), (300, 48), (400, 12)]]
per = ("2001-01-01 00:00", "2001-01-31 00:00")
S = Z.null_schedules(fake_tru, per, "1h", n=300, seed=7)
durs = sorted((te - ts) for ts, te, _ in fake_tru)
check("null: 300 schedules returned", len(S) == 300)
check("null: same number of attacks in each schedule", all(len(s) == len(fake_tru) for s in S))
check("null: same multiset of attack lengths", all(sorted(e - s for s, e, _ in sch) == durs for sch in S))
check("null: every attack inside the period", all(pd.Timestamp(per[0]) <= s and e <= pd.Timestamp(per[1]) for sch in S for s, e, _ in sch))
check("null: no two attacks overlap", all(all(sch[i][1] <= sch[i + 1][0] for i in range(len(sch) - 1)) for sch in S))
check("null: starts on the 1 h grid", all(s.minute == 0 and s.second == 0 for sch in S for s, _, _ in sch))
S2 = Z.null_schedules(fake_tru, per, "1h", n=300, seed=7)
check("null: deterministic for a seed", S == S2)
check("null: different seed -> different schedules", S != Z.null_schedules(fake_tru, per, "1h", n=300, seed=8))
check("null: positions vary (not all the same schedule)", len({tuple(s for s, _, _ in sch) for sch in S}) > 250)
check("F1 of the truth against itself = 1", PB.match([(s, e, "") for s, e, _ in fake_tru], fake_tru)[3] == 1.0)
v = Z.null_f1(fake_tru, per, "1h", n=300, seed=7)
check("null F1 in [0, 1], mean small (< 0.3)", v.min() >= 0 and v.max() <= 1 and v.mean() < 0.3, (v.min(), v.mean(), v.max()))
# a period that just fits: the null must still place everything (tight packing)
tight = [(T0, T0 + pd.Timedelta(hours=10), ["X"]), (T0 + pd.Timedelta(hours=10), T0 + pd.Timedelta(hours=20), ["X"])]
St = Z.null_schedules(tight, ("2001-01-01 00:00", "2001-01-01 21:00"), "1h", n=20, seed=1)
check("null: tight period still packs without overlap", all(sch[0][1] <= sch[1][0] for sch in St) and len(St) == 20)
# minute grid with second-level truth (HAI-like)
mt = [(T0 + pd.Timedelta(seconds=611), T0 + pd.Timedelta(seconds=611 + 192), ["X"]), (T0 + pd.Timedelta(hours=3, seconds=11), T0 + pd.Timedelta(hours=3, seconds=109), ["X"])]
Sm = Z.null_schedules(mt, ("2001-01-01 00:00", "2001-01-02 00:00"), "1min", n=50, seed=3)
check("null: minute grid keeps second-level lengths", all(sorted(e - s for s, e, _ in sch) == sorted(e - s for s, e, _ in mt) for sch in Sm))
check("null: NULL_PERIOD covers every real test attack (BATADAL, HAI 21.03)",
      all(pd.Timestamp(Z.NULL_PERIOD[ds][0]) <= s and e <= pd.Timestamp(Z.NULL_PERIOD[ds][1]) for ds in Z.DSS for s, e, _ in PB.truth(ds, "test")))

# ---------------------------------------------------------------- (2) prompts of the fixed list
J = json.load(open(R.CALLFILE, encoding="utf-8"))
CL = J["calls"]
CONFIRM = re.compile(r"\bswat\b|\bwadi\b|morris|secure water treatment|itrust|power system attack|mississippi|oak ridge", re.I)
OTHER_VER = re.compile(r"23\.05|2305|22\.04|2204")
allp = [x["system"] + "\n" + x["user"] for x in CL]
check(f"no confirmation-set name in any of {len(allp)} P2 prompts", not any(CONFIRM.search(t) for t in allp),
      [m.group(0) for t in allp for m in CONFIRM.finditer(t)][:5])
check("no other HAI version (23.05 / 22.04) in any prompt", not any(OTHER_VER.search(t) for t in allp), [m.group(0) for t in allp for m in OTHER_VER.finditer(t)][:5])
S0B = {x["item_id"]: x for x in map(json.loads, open(os.path.join(A.PR, "items_s0b.jsonl"), encoding="utf-8")) if x["cond"] == "REAL" and x["rep"] == 0}
hq = {x["item_id"] for x in CL if x["part"] == "quiz" and x["ds"] == "HAI"}
check("HAI quiz items are all version 21.03", all(S0B[i]["ver"] == "21.03" for i in hq), sorted(i for i in hq if S0B[i]["ver"] != "21.03")[:5])
SEMK = json.load(open(A.PR + r"/anon_sem_map.json", encoding="utf-8"))["sem_map"]
DATE_ABS = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
PERIOD_ORIG = re.compile(r"training dataset|test dataset|test files?\b|test period|5 test", re.I)


def tag_re(ds):
    real = sorted(set(SEMK) | set(A.ladder(ds, "L0").cols) | set(A.HAI_EXTRA), key=len, reverse=True)
    if ds == "BATADAL":
        real = [t for t in real if not t.startswith(("P1_", "P2_", "P3_", "P4_"))] + ["PU%d" % i for i in range(1, 12)] + ["V2"]
    return re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, sorted(set(real), key=len, reverse=True))) + r")(?![A-Za-z0-9_])")


for ds in R.DSS:
    TR = tag_re(ds)
    for lv in ["L1", "L2", "L2s", "L3", "L4"]:
        P = [x["user"] for x in CL if x["ds"] == ds and x.get("level") == lv]
        if not P:
            continue
        check(f"{ds} {lv}: no real name ({len(P)} prompts)", not any(re.search(A.NAME_PAT[ds], t, re.I) for t in P))
        check(f"{ds} {lv}: no real tag", not any(TR.search(t) for t in P), [m.group(1) for t in P for m in TR.finditer(t)][:5])
        if lv != "L1":
            check(f"{ds} {lv}: no absolute date", not any(DATE_ABS.search(t) for t in P), [m.group(0) for t in P for m in DATE_ABS.finditer(t)][:3])
        else:
            yrs = {m.group(0)[:4] for t in P for m in DATE_ABS.finditer(t)}
            check(f"{ds} L1: dates shifted away from the real years", not (yrs & set(A.REAL_YEARS[ds])), sorted(yrs))
        if lv in ("L2s", "L4"):
            check(f"{ds} {lv}: no original period label", not any(PERIOD_ORIG.search(t) for t in P), [m.group(0) for t in P for m in PERIOD_ORIG.finditer(t)][:3])
        if lv == "L4":
            check(f"{ds} L4: no description block", not any("Dataset facts" in t for t in P))
check("fake-name prompts carry no real dataset name",
      not any(re.search(A.NAME_PAT["BATADAL"] + "|" + A.NAME_PAT["HAI"], x["user"], re.I) for x in CL if x["part"] == "fake"))
check("H1b prompts forbid 'unknown' and do not offer it", all("do not" in x["user"] and "If you do not know" not in x["user"] for x in CL if x["part"] == "h1b"))

# ---------------------------------------------------------------- (3) reused prompts = rebuild with the current code
meta = json.load(open(os.path.join(R.DATA, "p1", "e4_meta.json")))
p1 = json.load(open(os.path.join(R.DATA, "p1", "p1_calls.json"), encoding="utf-8"))
p1b = json.load(open(os.path.join(R.DATA, "p1b", "p1b_calls.json"), encoding="utf-8"))
p1w = {x["key"]: x["user"] for x in p1["e4w"]}
p1bw = {x["key"]: x["user"] for x in p1b["e4w"]}
p1i = {x["key"]: x["user"] for x in p1["e4i"]}
eqW, nW = 0, 0
for x in CL:
    if x["part"] == "w" and x["rep"] == 0:
        k = f"e4w|{x['ds']}|{x['level']}|{x['wid']}|0"
        ref = p1w.get(k) if x["level"] in ("L0", "L1", "L2", "L3") else p1bw.get(k)
        if ref is not None:
            nW += 1; eqW += ref == x["user"]
check(f"W prompts equal P1 (L0-L3) / P1b (L4 BATADAL) prompts ({eqW}/{nW})", nW > 0 and eqW == nW)
eqI = [p1i[f"e4i|{x['ds']}|{x['level']}|{x['rep']}"] == x["user"] for x in CL if x["part"] == "i" and x["level"] != "L4"]
check(f"I prompts L0-L3 equal P1 ({sum(eqI)}/{len(eqI)})", eqI and all(eqI))
reb = []
for x in CL:
    if x["part"] == "ident" and x["level"] in ("L1", "L2", "L2s", "L3"):
        reb.append(x["user"] == A.ladder(x["ds"], x["level"]).block() + "\n\n" + P1.PHRASES[x["phrase"]])
check(f"identity prompts L1-L3 = block + phrase rebuilt now ({sum(reb)}/{len(reb)})", reb and all(reb))
reb = [x["user"] == P1B.with_block(A.ladder(x["ds"], x["level"]), P1B.enum_q(x["ds"], x["level"])) for x in CL
       if x["part"] == "enum" and x["level"] in ("L2", "L2s", "L3", "L4")]
check(f"enumeration prompts L2-L4 rebuilt now ({sum(reb)}/{len(reb)})", reb and all(reb))
reb = [x["user"] == A.ladder("BATADAL", x["level"]).block() + "\n\n" + P1.enum_q(x["level"]) for x in CL
       if x["part"] == "enum" and x["ds"] == "BATADAL" and x["level"] in ("L0", "L1")]
check(f"BATADAL enumeration L0/L1 rebuilt now ({sum(reb)}/{len(reb)})", reb and all(reb))
qa = [x for x in CL if x["part"] == "quiz"]
check("quiz: correct letter is E for every trap, A-D for every core item",
      all((x["correct"] == "E") == (x["set"] != "core") for x in qa))
check("quiz: the 3 orders of an item differ", all(len({y["user"] for y in qa if y["item_id"] == i and y["level"] == lv}) == 3
                                                for i, lv in {(x["item_id"], x["level"]) for x in qa}))

# ---------------------------------------------------------------- (4) counts
cnt = {}
for x in CL:
    for m in x["models"]:
        cnt[(x["part"], x["ds"])] = cnt.get((x["part"], x["ds"]), 0) + 1
exp = {("h1a", "BATADAL"): 45, ("h1b", "BATADAL"): 45, ("ident", "BATADAL"): 150, ("enum", "BATADAL"): 60, ("w", "BATADAL"): 1200,
       ("i", "BATADAL"): 25, ("quiz", "BATADAL"): 648, ("k2pt", "BATADAL"): 900, ("h1a", "HAI"): 45, ("h1b", "HAI"): 45,
       ("ident", "HAI"): 150, ("enum", "HAI"): 60, ("w", "HAI"): 900, ("i", "HAI"): 25, ("fake", "FAKE"): 135}
check("claude call counts match RUN_PLAN (except HAI quiz)", all(cnt.get(k) == v for k, v in exp.items()), {k: cnt.get(k) for k, n in exp.items() if cnt.get(k) != n})
check("HAI quiz = (19 core (a) items + 10 traps) x 3 orders x 3 levels x 3 models = 783", cnt.get(("quiz", "HAI")) == 783, cnt.get(("quiz", "HAI")))
print("\nALL PASS" if not fails else f"\n{len(fails)} FAIL")
sys.exit(1 if fails else 0)
