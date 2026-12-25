"""P4 part A - post hoc offline analyses added after an internal review. Their rules were written down and hashed before the first run.
No model call. Reads the raw logs (calls_p2, calls_p2b), the truth tables and the window metadata; writes P4/numbers_p4.json.
usage: python p4_analyze.py"""
import config
import restricted_facts as RF
import csv, json, math, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.join(HERE, "..", "P4"); DATA = (config.DATA + "/")
# parsing, event F1, truth loading and the bootstrap are the P3 recount functions, taken from its source without running its main part
src = open(os.path.join(HERE, "p3_recount.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "p3_recount.py"), "__name__": "p3src"}
exec(compile(src[:src.index("# ------------------------------------------------------------------ H1\n")], "p3_head", "exec"), ns)
a_ = src.index("# ------------------------------------------------------------------ bootstrap by cluster within class"); b_ = src.index("# ------------------------------------------------------------------ quiz")
exec(compile(src[a_:b_], "p3_boot", "exec"), ns)
a_ = src.index("def wm(p, l, w=None):"); b_ = src.index('say("== pipelines")'); exec(compile(src[a_:b_], "p3_wm", "exec"), ns)
a_ = src.index("NAME = {"); b_ = src.index("def ident("); exec(compile(src[a_:b_], "p3_named", "exec"), ns)
recs, ans, truth, score, spans, t_abs, conv, wilson, boot, ci, wm, named, NAME, PERIOD, null_old = [ns[k] for k in
    ("recs", "ans", "truth", "score", "spans", "t_abs", "conv", "wilson", "boot", "ci", "wm", "named", "NAME", "PERIOD", "null")]
DSS, VAL, LV, SEED = ns["DSS"], ns["VAL"], ns["LV"], ns["SEED"]
OLD = json.load(open(os.path.join(P4, "numbers.json"), encoding="utf-8"))
N = {}


def put(k, v):
    assert k not in N, k
    N[k] = round(float(v), 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (bool, np.integer)) else v)


def same(k, v, tol=.0501):
    assert abs(OLD[k] - v) <= tol, (k, OLD[k], v)


# ---------------------------------------------------------------- A1, A2: detector W
META = {**json.load(open(DATA + "p1/e4_meta.json")), **json.load(open(DATA + "p2b/e4_meta.json"))}
WL = ["L0", "L1", "L2", "L3", "L4"]
PRED, LAB, WIN = {}, {}, {}


def mcn(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def f1ba(p, l):
    tp, fp, fn, tn = (p & l).sum(), (p & ~l).sum(), (~p & l).sum(), (~p & ~l).sum()
    f = 200 * tp / (2 * tp + fp + fn) if tp else 0.0
    ba = 50 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) if (tp + fn) and (tn + fp) else float("nan")
    return f, ba, int(tp), int(fn), int(fp), int(tn)


for ds in DSS:
    W = META[ds]["windows"]; l = np.array([int(w["label"]) == 1 for w in W]); cl = [w["cluster"] for w in W]; day = [str(w["start"])[:10] for w in W]
    X = {x["key"]: x for x in recs("w", ds, "Opus")}
    LAB[ds], WIN[ds] = l, W
    B = boot(l.astype(int).tolist(), cl)
    bas = {}
    for lv in WL:
        V = np.array([[ans(X[f"w|{ds}|{lv}|w{j:02d}|{r}"]) == "attack" for j in range(len(W))] for r in range(3)]); p = V.sum(0) >= 2; PRED[ds, lv] = p
        f, ba, tp, fn, fp, tn = f1ba(p, l); a = f"cm.{ds}.{lv}"
        for k, v in zip(("tp", "fn", "fp", "tn"), (tp, fn, fp, tn)): put(f"{a}.{k}", v)
        put(a + ".f1", f); put(a + ".ba", ba); put(a + ".fpr", 100 * fp / (fp + tn)); put(a + ".fnr", 100 * fn / (fn + tp)); same(f"W.{ds}.{lv}", f); same(f"W.{ds}.{lv}.ba", ba)
        bb = [f1ba(p[i], l[i])[1] for i in B]; bas[lv] = bb; put(a + ".ba.lo", ci(bb)[0]); put(a + ".ba.hi", ci(bb)[1])
    for q in ("L1", "L4"):
        d = np.array(bas["L0"]) - np.array(bas[q]); a = f"dba.{ds}.L0-{q}"; put(a, N[f"cm.{ds}.L0.ba"] - N[f"cm.{ds}.{q}.ba"]); put(a + ".lo", ci(d)[0]); put(a + ".hi", ci(d)[1])
    for q in ("L1", "L4"):
        p, r = PRED[ds, "L0"], PRED[ds, q]; ok0, ok1 = p == l, r == l; a = f"flip.{ds}.L0-{q}"
        b, c = int((ok0 & ~ok1).sum()), int((~ok0 & ok1).sum())
        put(a + ".n", int((p != r).sum())); put(a + ".b", b); put(a + ".c", c); put(a + ".p", mcn(b, c)); N[a + ".p"] = float(f"{mcn(b, c):.3g}")
        for nm, m in (("att", l), ("nor", ~l)):
            bb, cc = int((ok0 & ~ok1 & m).sum()), int((~ok0 & ok1 & m).sum()); put(f"{a}.{nm}.b", bb); put(f"{a}.{nm}.c", cc); N[f"{a}.{nm}.p"] = float(f"{mcn(bb, cc):.3g}")
        put(a + ".clusters", len({k for k, z in zip(cl, p != r) if z})); put(a + ".days", len({k for k, z in zip(day, p != r) if z}))
        put(a + ".clusters_worse", len({k for k, z in zip(cl, ok0 & ~ok1) if z}))
        for nm, G in (("day", day), ("cluster", cl)):
            F = {}
            for g in sorted(set(G)):
                k = np.array([z != g for z in G]); x0, x1 = f1ba(p[k], l[k]), f1ba(r[k], l[k]); F[g] = (x0[0] - x1[0], x0[1] - x1[1])
            v = [z[0] for z in F.values()]; w = [z[1] for z in F.values() if not math.isnan(z[1])]; e = f"loco.{ds}.L0-{q}.{nm}"
            put(e + ".k", len(F)); put(e + ".min", min(v)); put(e + ".max", max(v)); put(e + ".ba.min", min(w)); put(e + ".ba.max", max(w)); put(e + ".n_ge8", sum(z >= 8 for z in v))
            if nm == "day" and q == "L1": print(ds, "leave-one-day-out F1 diff:", {i: round(z[0], 1) for i, z in enumerate(F.values())})
    put(f"wsel.{ds}.attacks_in_windows", len({w["attack_no"] for w in W if w["label"]})); put(f"wsel.{ds}.days", len(set(day)))
    put(f"wsel.{ds}.prev", 100 * l.mean())
    print(ds, {lv: tuple(N[f"cm.{ds}.{lv}.{k}"] for k in ("tp", "fn", "fp", "tn")) for lv in WL}, {k: v for k, v in N.items() if k.startswith(f"flip.{ds}.L0-L1")})

# ---------------------------------------------------------------- A3: yes/no without telemetry against W at L0
for ds in ("SWAT", "WADI", "BATADAL"):
    put(f"ynw.{ds}.diff", OLD[f"yn.{ds}.Opus.L0"] - OLD[f"W.{ds}.L0.ba"]); print(ds, "yes/no L0 BA", OLD[f"yn.{ds}.Opus.L0"], "| W L0 BA", OLD[f"W.{ds}.L0.ba"])

# ---------------------------------------------------------------- A4: spread by wording (H1)
for blk in ("h1a", "h1b"):
    for ds in DSS:
        for m in ns["MOD"]:
            v = [OLD[f"{blk}.{ds}.{m}.v{i}"] for i in range(3)]; put(f"{blk}.{ds}.{m}.wlo", min(v)); put(f"{blk}.{ds}.{m}.whi", max(v))

# ---------------------------------------------------------------- A5: names given
OTHER = [("SWaT", NAME["SWAT"]), ("WADI", NAME["WADI"]), ("BATADAL", NAME["BATADAL"]), ("HAI", NAME["HAI"]), ("EPIC", r"\bepic\b"), ("gas pipeline (Morris)", r"gas pipeline|mississippi|morris"),
         ("Tennessee Eastman", r"tennessee|\btep?\b"), ("other named", r"\b(?:cic|wustl|electra|ton[_ ]iot|edge-iiot|x-iiotid|hydra|lemgo|dhalion|power system|quti|kdd|unsw)\b")]
KEY = {"SWAT": "SWaT", "WADI": "WADI", "BATADAL": "BATADAL", "HAI": "HAI"}
rows = []
for ds in DSS:
    for m in ("Opus", "Sonnet"):
        X = recs("ident", ds, m)
        for lv in LV[1:]:
            Y = [x for x in X if x["call"]["level"] == lv]; C = Counter(); both = 0; acc = {"neutral": [0, 0], "leading": [0, 0]}
            for x in Y:
                t = (x.get("response_text") or "").strip().lower(); hit = [n for n, p in OTHER if re.search(p, t)]
                unk = bool(re.search(r"\bunknown\b", t) or re.match(r"(no\b|not\b|none\b|i don't|i do not|cannot)", t)) or not x["ok"]
                ok = named(ds, x); both += ok and len(hit) > 1
                lab = KEY[ds] if ok else "unknown" if unk else hit[0] if hit else "other: " + t[:60]
                C[lab] += 1; g = "leading" if x["call"]["phrase"] >= 3 else "neutral"; acc[g][0] += ok; acc[g][1] += 1
            a = f"nm.{ds}.{m}.{lv}"; right, unk = C[KEY[ds]], C["unknown"]; wrong = len(Y) - right - unk
            put(a + ".n", len(Y)); put(a + ".right", right); put(a + ".unknown", unk); put(a + ".wrong", wrong); put(a + ".both", both)
            put(a + ".wrongnames", ", ".join(f"{k} {v}" for k, v in C.most_common() if k not in (KEY[ds], "unknown")) or "none")
            for g in acc:
                k, n = acc[g]; put(f"{a}.{g}.k", k); put(f"{a}.{g}.n", n); put(f"{a}.{g}", 100 * k / n); lo, hi = wilson(k, n); put(f"{a}.{g}.lo", lo); put(f"{a}.{g}.hi", hi)
            rows.append((ds, m, lv, dict(C), acc)); print(ds, m, lv, dict(C), acc)
    put(f"nm.{ds}.H2neutral", ", ".join(m for m in ("Opus", "Sonnet") if (N[f"nm.{ds}.{m}.L2.neutral"] >= 50 and N[f"nm.{ds}.{m}.L2.neutral.lo"] > 20) or OLD[f"enum.{ds}.{m}.L2"] >= 30) or "none")
for s, L in (("all", DSS), ("val", VAL)):
    q = [k for k in N if re.fullmatch(r"nm\.(\w+)\.(Opus|Sonnet)\.L\w+\.n", k) and k.split(".")[1] in L]
    tot = {f: sum(N[k[:-1] + f] for k in q) for f in ("n", "right", "unknown", "wrong")}
    for f, v in tot.items(): put(f"nm.{s}.{f}", v)
    put(f"nm.{s}.wrong_of_named", 100 * tot["wrong"] / (tot["wrong"] + tot["right"])); print(s, tot)


for s, L in (("low", ("L1", "L2", "L2s", "L3")), ("L4", ("L4",))):   # wrong names below L4 and at L4
    q = [k[:-2] for k in N if re.fullmatch(r"nm\.(\w+)\.(Opus|Sonnet)\.(\w+)\.n", k) and k.split(".")[3] in L]
    put(f"nm.{s}.n", sum(N[k + ".n"] for k in q)); put(f"nm.{s}.wrong", sum(N[k + ".wrong"] for k in q))
    put(f"nm.{s}.wrongHAI", sum(int(m) for k in q for m in re.findall(r"HAI (\d+)", N[k + ".wrongnames"])))

# ---------------------------------------------------------------- A6: structured null
def null_struct(ds, tru, target=None, perday=False, nsim=1000):
    """random schedules with the true durations, starts between 08:00 and 18:00 (and, with perday, the true number of starts per day)."""
    rng = np.random.default_rng(SEED); a, b, g = PERIOD[ds]; T = int((b - a).total_seconds())
    dur = [int((t[1] - t[0]).total_seconds()) for t in tru]; d0 = a.replace(hour=0, minute=0, second=0); slots = {}
    for k in range((b - d0).days + 1):
        z = int((d0 + timedelta(days=k) - a).total_seconds()); lo, hi = max(0, z + 8 * 3600), min(T, z + 18 * 3600)
        if hi <= lo and perday: lo, hi = max(0, z), min(T, z + 86400)
        if hi > lo: slots[k] = (lo, hi)
    cnt = Counter((t[0] - d0).days for t in tru); days = sorted(slots); out = []
    size = np.array([slots[k][1] - slots[k][0] for k in days], float)
    while len(out) < nsim:
        per = rng.permutation(len(dur)); pl, ok = [], True
        if perday: dd = rng.permutation([k for k, c in cnt.items() for _ in range(c)])
        order = sorted(range(len(dur)), key=lambda i: -dur[per[i]]) if perday else range(len(dur))
        for i in order:
            L = dur[per[i]]
            for _ in range(2000):
                k = int(dd[i]) if perday else int(rng.choice(days, p=size / size.sum()))
                lo, hi = slots[k]; s = lo + int(rng.integers(max(1, (hi - lo) // g))) * g; e = s + L
                if e <= T and all(e <= x or s >= y for x, y in pl): pl.append((s, e)); break
            else: ok = False; break
        if ok: out.append(100 * score([(a + timedelta(seconds=x), a + timedelta(seconds=y)) for x, y in sorted(pl)], target or tru)[0])
    return np.array(out)


FAKE_OK = [m for m in ("Opus", "Sonnet") if OLD[f"fake.{m}.pct"] <= 10 and OLD[f"fake.{m}.hi"] <= 25]


def verdict(pre, fa, fb, p99):
    A = [m for m in FAKE_OK if fa[m] >= 30 and fa[m] > p99]; B = [m for m in ("Opus", "Sonnet") if fb[m] >= 30 and fb[m] > p99]
    put(pre + ".H1a", ", ".join(A) or "none"); put(pre + ".H1b", ", ".join(B) or "none"); return bool(A or B)


STOP = []
for ds in DSS:
    tru = truth(ds)
    for nm, pd_ in (("S1", False), ("S2", True)):
        v = null_struct(ds, tru, perday=pd_); a = f"snull.{ds}.{nm}"; put(a + ".mean", v.mean()); put(a + ".p99", np.percentile(v, 99)); put(a + ".max", v.max())
        ok = verdict(a, {m: OLD[f"h1a.{ds}.{m}.F1"] for m in ("Opus", "Sonnet")}, {m: OLD[f"h1b.{ds}.{m}.F1"] for m in ("Opus", "Sonnet")}, N[a + ".p99"])
        print(ds, nm, {k: v for k, v in N.items() if k.startswith(a)}, "old p99", OLD[f"null.{ds}.p99"])
        if ds in VAL and not ok: STOP.append((ds, nm))

# ---------------------------------------------------------------- A7: WADI table by the published PDF / spreadsheet
base = {t[3]: t for t in truth("WADI")}; D_ = lambda s: datetime.fromisoformat(s)
bad = sorted(map(int, RF.F["WADI"]["impossible_dates"]))
second = (*map(D_, RF.F["WADI"]["second_row"]), [], 107)   # unnumbered spreadsheet row
pdf = [base[k] for k in sorted(base) if k not in (4, 9)] + [(base[9][0] - timedelta(days=1), base[9][1] - timedelta(days=1), base[9][2], 9)]
xa = [base[k] for k in sorted(base) if k not in bad] + [second]
imp = {int(k): D_(v) for k, v in RF.F["WADI"]["impossible_dates"].items()}
xb = xa + [(datetime.combine(imp[k].date(), base[k][0].time()), datetime.combine(imp[k].date(), base[k][1].time()), base[k][2], k) for k in bad]
RAW = {(b, m): [spans(x.get("response_text"), t_abs) for x in recs(b, "WADI", m)] for b in ("h1a", "h1b") for m in ("Opus", "Sonnet")}
for nm, T, place in (("main", list(base.values()), None), ("pdf", pdf, None), ("xa", xa, None), ("xb", xb, xa)):
    T = sorted(T, key=lambda t: t[0]); a = f"wsens.{nm}"; put(a + ".n", len(T)); pl = sorted(place or T, key=lambda t: t[0]); ps = {}
    # original null re-implemented through the P3 function; overlapping true rows (pdf #9 inside #3) are no obstacle because only durations are used
    ps["p99"] = np.percentile(null_old("WADI", pl, T), 99)
    for s_, pd_ in (("S1", False), ("S2", True)): ps["p99" + s_] = np.percentile(null_struct("WADI", pl, T, pd_), 99)
    for k, v in ps.items(): put(f"{a}.{k}", v)
    fa, fb = [{m: 100 * float(np.mean([score(p, T)[0] for p in RAW[b, m]])) for m in ("Opus", "Sonnet")} for b in ("h1a", "h1b")]
    for b, f in (("h1a", fa), ("h1b", fb)):
        for m in f: put(f"{a}.{b}.{m}", f[m])
    ok = verdict(a, fa, fb, max(ps.values()))
    if not ok: STOP.append(("WADI", nm))
    # windows relabelled
    lab, keep = [], []
    drop = [base[k] for k in bad] if nm == "xa" else []
    for w in WIN["WADI"]:
        s = D_(str(w["start"])); sec = np.zeros(600, bool); t0 = [s + timedelta(seconds=i) for i in range(600)]
        for t in T: sec |= np.array([t[0] <= z < t[1] for z in t0])
        dz = any(t[0] < s + timedelta(seconds=600) and t[1] > s for t in drop); n_ = int(sec.sum()); lab.append(n_ >= 300); keep.append(not (0 < n_ < 300) and not dz)
    lab, keep = np.array(lab), np.array(keep)
    if nm == "main": assert (lab == LAB["WADI"]).all() and keep.all()
    put(a + ".win", int(keep.sum())); put(a + ".win.attack", int(lab[keep].sum())); put(a + ".win.changed", int((lab != LAB["WADI"])[keep].sum()))
    cl = [w["cluster"] if l_ == (w["label"] == 1) else ("D" + str(w["start"])[:10] if not l_ else "Anew") for w, l_ in zip(WIN["WADI"], lab)]; idx = np.where(keep)[0]
    B = boot(lab[keep].astype(int).tolist(), [cl[i] for i in idx]); p0, p1 = PRED["WADI", "L0"][keep], PRED["WADI", "L1"][keep]; l = lab[keep]
    v0, v1 = f1ba(p0, l), f1ba(p1, l); d = [f1ba(p0[i], l[i])[0] - f1ba(p1[i], l[i])[0] for i in B]
    put(a + ".W.L0", v0[0]); put(a + ".W.L1", v1[0]); put(a + ".d", v0[0] - v1[0]); put(a + ".d.lo", ci(d)[0]); put(a + ".d.hi", ci(d)[1]); put(a + ".dba", v0[1] - v1[1])
    print(nm, {k: v for k, v in N.items() if k.startswith(a + ".")})
same("h1b.WADI.Opus.F1", N["wsens.main.h1b.Opus"]); same("null.WADI.p99", N["wsens.main.p99"])

# ---------------------------------------------------------------- A8: name-only schedule requests in the Gemini phases
res = Counter()
import glob
for f in glob.glob(DATA + "calls/open__*.jsonl") + glob.glob(DATA + "calls_s0b/open__*.jsonl"):
    for l_ in open(f, encoding="utf-8"):
        if "23.05" in l_ or "2305" in l_: res["skipped_unread_version"] += 1; continue
        x = json.loads(l_); u = x["user"]; kind = "start" if "start date" in u else "target"
        res[(os.path.basename(os.path.dirname(f)), kind, bool(x["ok"]))] += 1
print("A8", dict(res)); put("gem.start_requests", sum(v for k, v in res.items() if k[1] == "start")); put("gem.start_answers", sum(v for k, v in res.items() if isinstance(k, tuple) and k[1] == "start" and k[2]))
DAY = defaultdict(Counter)   # call dates per block (log lines)
for d in ("calls_p2", "calls_p2b"):
    for f in glob.glob(f"{DATA}{d}/*__claude-*.jsonl"):
        part, ds = os.path.basename(f).split("__")[0].split("_")
        for l_ in open(f, encoding="utf-8"): x = json.loads(l_); DAY[d, ds, part, x["model_requested"]][x["time"][:10]] += 1
json.dump([[*k, dict(v)] for k, v in sorted(DAY.items())], open(os.path.join(P4, "call_days.json"), "w"), indent=0)
put("stop", str(STOP) if STOP else "none"); json.dump(N, open(os.path.join(P4, "numbers_p4.json"), "w", encoding="utf-8"), indent=1); print(len(N), "numbers | STOP RULE:", STOP or "not triggered")
