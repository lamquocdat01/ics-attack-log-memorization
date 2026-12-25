"""Tests for anon_ladder (P1 Task 1). Run: python test_anon_ladder.py  (prints PASS/FAIL per check; exit 1 on any FAIL).
Corpus: all S0b REAL items (core + traps) of BATADAL 2017 and HAI 21.03 + each level's block."""
import json, re, sys
import anon_ladder as A

S0B = [json.loads(l) for l in open(rf"{A.PR}/items_s0b.jsonl", encoding="utf-8")]
REAL = {"BATADAL": [x for x in S0B if x["ds"] == "BATADAL" and x["cond"] == "REAL"],
        "HAI": [x for x in S0B if x["ds"] == "HAI" and x["ver"] == "21.03" and x["cond"] == "REAL"]}
DATE_ABS = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{2}/\d{2}/\d{2,4}\b")
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if not ok and info else ""))
    if not ok:
        fails.append(name)


for ds, items in REAL.items():
    L0 = A.ladder(ds, "L0")
    # independent list of real tags: S0b map keys + data columns + HAI extras + every token that looks like a real tag in the items
    SEMK = json.load(open(A.PR + r"/anon_sem_map.json", encoding="utf-8"))["sem_map"]
    seen = {m for x in items for m in re.findall(r"\b(?:P[1-4]_[A-Za-z0-9_]+|L_T\d+|PU\d+|V2|[FS]_PU\d+|[FS]_V2|P_J\d+)\b", x["user"])}
    real_tags = sorted(set(SEMK) | set(L0.cols) | set(A.HAI_EXTRA) | seen, key=len, reverse=True)
    if ds == "BATADAL":
        real_tags = [t for t in real_tags if not t.startswith(("P1_", "P2_", "P3_", "P4_"))]
    tag_re = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, real_tags)) + r")(?![A-Za-z0-9_])")
    # (iv) L0 reproduces the old items verbatim
    check(f"{ds} (iv) L0 == S0b REAL item, {len(items)} items", all(A.item(ds, x, "L0") == x["user"] for x in items))
    check(f"{ds} (iv) L0 block == S0b REAL block", all(x["user"].split("\n\n")[0] == L0.block() for x in items),
          L0.block())
    for lv in ["L1", "L1rel", "L2", "L3"]:
        L = A.ladder(ds, lv)
        texts = [A.item(ds, x, lv) for x in items] + [L.block()]
        # (i) no real dataset name, real tag, real year
        bad_name = [t for t in texts if re.search(A.NAME_PAT[ds], t, re.I)]
        bad_tag = [m.group(1) for t in texts for m in tag_re.finditer(t)]
        bad_year = [y for t in texts for y in A.REAL_YEARS[ds] if y in t]
        check(f"{ds} {lv} (i) no real name", not bad_name, bad_name[:1])
        check(f"{ds} {lv} (i) no real tag", not bad_tag, bad_tag[:5])
        check(f"{ds} {lv} (i) no real year/version", not bad_year, bad_year[:5])
        # (ii) no absolute date at L1rel, L2, L3
        if lv != "L1":
            bad = [m.group(0) for t in texts for m in DATE_ABS.finditer(t)]
            check(f"{ds} {lv} (ii) no absolute date", not bad, bad[:3])
        else:
            # L1 keeps hour and weekday of every shifted timestamp
            import pandas as pd
            ok = all((pd.Timestamp(x) + L.offset).hour == pd.Timestamp(x).hour and (pd.Timestamp(x) + L.offset).weekday() == pd.Timestamp(x).weekday()
                     for it in items for x in re.findall(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", it["user"]))
            check(f"{ds} L1 shift keeps hour + weekday (offset {L.offset.days} d)", ok)
        # (iii) device type (+ process for HAI) preserved 100 % at L1, L2; mapping is one-to-one
        mp = L.sem if lv != "L3" else L.plain
        mp1 = {k: v for k, v in mp.items() if k not in A.ALIASES}
        check(f"{ds} {lv} map one-to-one ({len(mp1)} tags, aliases excluded)", len(set(mp1.values())) == len(mp1))
        if lv in ("L1", "L1rel", "L2"):
            bad = []
            for t, a in L.sem.items():
                p, typ = L.cls[t]
                toks = a.split("_")
                if (p and toks[0] != p) or typ.split("_")[0] not in toks:
                    bad.append((t, a, p, typ))
            check(f"{ds} {lv} (iii) device type + process kept, {len(L.sem)} tags", not bad, bad[:5])
        if lv == "L3":
            check(f"{ds} L3 codes carry no type token", all(re.fullmatch(r"S\d+", v) for v in L.plain.values()))
        # consistency: same ladder object -> same map; new object with same seed -> same map
        L2b = A.Ladder(ds, lv)
        check(f"{ds} {lv} deterministic for seed", L2b.tagmap == L.tagmap and L2b.offset == L.offset and L2b.fake == L.fake)

print("\nALL PASS" if not fails else f"\n{len(fails)} FAIL")
sys.exit(1 if fails else 0)
