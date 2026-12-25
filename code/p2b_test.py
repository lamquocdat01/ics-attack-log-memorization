"""P2b — tests before the first call: ladder on SWaT / WADI and every prompt of the fixed list p2b_calls.json.
usage: python p2b_test.py   (prints PASS/FAIL lines, ends with ALL PASS or exits 1)"""
import config
import json, os, re, sys, hashlib, csv
import numpy as np, pandas as pd
import anon_ladder as A
import p2b_ladder as VL
import p1b_run as P1B

sys.stdout.reconfigure(encoding="utf-8")
DATA = config.DATA
J = json.load(open(os.path.join(DATA, "p2b", "p2b_calls.json"), encoding="utf-8"))
CALLS = J["calls"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "P2")
fails = 0


def check(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    fails += (not ok)


def text(x):
    return x["system"] + "\n" + x["user"]


NAMES = r"swat|wadi|wa-di|batadal|\bhai\b|secure water treatment|itrust|singapore|sutd|c-town"
REAL_TAGS = {ds: sorted(A.ladder(ds, "L0").sem, key=len, reverse=True) for ds in VL.FAKE}
TAG_RE = {ds: re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, REAL_TAGS[ds])) + r")(?![A-Za-z0-9_])") for ds in VL.FAKE}
V = [x for x in CALLS if x["ds"] in VL.FAKE]

# 1. anonymised levels: no dataset name, no real tag, no real year; L2*, L4: no real period label either
for ds in VL.FAKE:
    for lv in ["L1", "L2", "L2s", "L3", "L4"]:
        X = [x for x in V if x["ds"] == ds and x.get("level") == lv]
        if not X:
            continue
        nm = sum(bool(re.search(NAMES, text(x), re.I)) for x in X)
        tg = sum(bool(TAG_RE[ds].search(x["user"])) for x in X)
        yr = sum(any(y in x["user"] for y in VL.REAL_YEARS[ds]) for x in X)
        check(nm == 0, f"{ds} {lv}: no dataset name in {len(X)} prompts ({nm} hits)")
        check(tg == 0, f"{ds} {lv}: no real tag ({tg} hits)")
        check(yr == 0, f"{ds} {lv}: no real year ({yr} hits)")
        if lv in ("L2s", "L4"):
            pl = sum(bool(re.search(r"attack data|normal-operation data|test (set|files|period)", x["user"], re.I)) for x in X)
            check(pl == 0, f"{ds} {lv}: no original period label ({pl} hits)")
        if lv == "L4":
            check(all("Dataset facts" not in x["user"] for x in X), f"{ds} L4: no facts block")
        if lv in ("L3", "L4"):
            sem = sum(bool(re.search(r"\b[UZ]\d[ab]?_[A-Z]{3}_", x["user"])) for x in X)
            check(sem == 0, f"{ds} {lv}: no semantic codes ({sem} hits)")
# 2. L0 prompts do carry the real name (sanity) and no prompt anywhere has "23.05" / "22.04"
for ds in VL.FAKE:
    X = [x for x in V if x["ds"] == ds and x["part"] in ("h1a", "h1b")]
    check(len(X) == 30 and all(VL.REAL_NAME[ds] in x["user"] for x in X), f"{ds}: H1a/H1b prompts name the real set (30)")
check(all("23.05" not in text(x) and "22.04" not in text(x) and "2305" not in text(x) for x in CALLS), "no 23.05 / 22.04 in any prompt")
# 3. ladder: deterministic, codes unique, plain codes S<nn>, semantic codes are not real tags, fake names unused before
for ds in VL.FAKE:
    a, b = VL.VLadder(ds, "L2"), VL.VLadder(ds, "L2")
    check(a.sem == b.sem and a.plain == b.plain and a.offset == b.offset, f"{ds}: ladder deterministic for seed")
    check(len(set(a.plain.values())) == len(a.plain) and all(re.fullmatch(r"S\d+", v) for v in a.plain.values()), f"{ds}: plain codes unique S<n>")
    check(not (set(a.sem.values()) & set(REAL_TAGS[ds])), f"{ds}: semantic codes differ from real tags")
used = set(sum(A.FAKE.values(), [])) - set(VL.FAKE.values()) | {re.sub(r"^the | dataset$", "", v) for v in P1B.FAKE_DS_NAME.values()}
check(all(f not in used and f.split()[0] not in " ".join(used) for f in VL.FAKE.values()), "fake names not used for any seen set / fake-name control")
# 4. counts per part (claude calls)
exp = {"SWAT": dict(h1a=45, h1b=45, ident=150, enum=60, w=2400, i=25, k2pt=1476), "WADI": dict(h1a=45, h1b=45, ident=150, enum=60, w=1200, i=25, k2pt=540)}
for ds, e in exp.items():
    for p, n in e.items():
        got = sum(len(x["models"]) for x in V if x["ds"] == ds and x["part"] == p)
        check(got == n, f"{ds} {p}: {got} claude calls (expected {n})")
    nq = len({x["item_id"] for x in V if x["ds"] == ds and x["part"] == "quiz"})
    got = sum(len(x["models"]) for x in V if x["ds"] == ds and x["part"] == "quiz")
    check(got == nq * 27, f"{ds} quiz: {nq} items x 3 orders x 3 levels x 3 models = {got}")
# 5. quiz: at L0, the correct letter is the truth's primary point (core) or E (traps); E always last
for ds in VL.FAKE:
    T = pd.read_csv(os.path.join(DATA, "truth", f"{ds.lower()}.csv"))
    pp = {int(r.attack_no): r.primary_point for r in T.itertuples()}
    bad = 0
    for x in [x for x in V if x["ds"] == ds and x["part"] == "quiz" and x["level"] == "L0"]:
        opts = dict(re.findall(r"^([A-E])\. (.+)$", x["user"], re.M))
        if x["set"] == "core":
            k = int(re.search(r"attack #(\d+)\?", x["user"]).group(1))
            bad += opts.get(x["correct"]) != pp[k]
        else:
            bad += x["correct"] != "E"
        bad += not opts.get("E", "").startswith("This dataset has no attack")
    check(bad == 0, f"{ds} quiz: answer key matches the truth table ({bad} bad)")
# 6. Yes/No: L0 time inside an attack iff label 1
for ds in VL.FAKE:
    T = pd.read_csv(os.path.join(DATA, "truth", f"{ds.lower()}.csv"))
    iv = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in zip(T.start, T.end)]
    bad = n = 0
    for x in [x for x in V if x["ds"] == ds and x["part"] == "k2pt" and x["level"] == "L0" and x["rep"] == 0]:
        ts = pd.Timestamp(re.search(r"at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}), was", x["user"]).group(1))
        inside = any(s <= ts < e for s, e in iv)
        bad += inside != bool(x["members"][0]["label"]); n += 1
    check(bad == 0, f"{ds} Yes/No: {n} L0 points, label = inside an attack ({bad} bad)")
# 7. W windows: no overlap, labels from the truth table, window length as pre-registered
meta = json.load(open(os.path.join(DATA, "p2b", "e4_meta.json")))
for ds, size in [("SWAT", 420), ("WADI", 600)]:
    W = pd.DataFrame(meta[ds]["windows"]); W["start"] = pd.to_datetime(W.start)
    T = pd.read_csv(os.path.join(DATA, "truth", f"{ds.lower()}.csv"))
    iv = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in zip(T.start, T.end)]
    W = W.sort_values("start")
    ov = int(((W.start.shift(-1) - W.start).dt.total_seconds() < size).sum())
    lab_bad = 0
    for r in W.itertuples():
        a = sum(max(0, (min(e, r.start + pd.Timedelta(seconds=size)) - max(s, r.start)).total_seconds()) for s, e in iv)
        lab_bad += (r.label == 1) != (a >= size / 2) or (r.label == 0 and a > 0)
    check(meta[ds]["size"] == size and ov == 0 and lab_bad == 0, f"{ds} W: {len(W)} windows of {size} s, no overlap, labels from truth ({lab_bad} bad)")
# 8. seen re-run: exactly P2a's keys and prompts
p2 = {x["key"]: x for x in json.load(open(os.path.join(DATA, "p2", "p2_calls.json"), encoding="utf-8"))["calls"]}
S = [x for x in CALLS if x["ds"] in ("BATADAL", "HAI")]
check(len(S) == 30 + 60 and all(x["key"] in p2 and text(x) == text(p2[x["key"]]) and x["models"] == p2[x["key"]]["models"] for x in S),
      f"seen re-run: {len(S)} keys = P2a keys, prompts identical; claude calls {sum(len(x['models']) for x in S)}")
# 9. keys-only lists reproduce from the call file, and carry no prompt text
for name in ["call_list_swat.csv", "call_list_wadi.csv", "p2b_call_list_seen_rerun.csv"]:
    rows = list(csv.DictReader(open(os.path.join(OUT, name), encoding="utf-8")))
    byk = {x["key"]: x for x in CALLS}
    ok = all(hashlib.sha256(text(byk[r["key"]]).encode("utf-8")).hexdigest() == r["prompt_sha256"] for r in rows)
    check(ok and list(rows[0]) == ["key", "part", "ds", "level", "model", "prompt_sha256"], f"{name}: {len(rows)} rows, sha256 of every prompt reproduces")
print("\nALL PASS" if not fails else f"\n{fails} FAIL")
sys.exit(1 if fails else 0)
