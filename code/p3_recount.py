"""P3 part A - independent recount of every number used in the paper, from the raw logs (calls_p2, calls_p2b) only.
Own implementation (json, re, ast, csv, datetime, numpy, pyarrow); imports no scoring module (p1*_analyze, p2_analyze, p2b_score,
p2a_score_wrap, p2*_recount, anon_ladder, p2b_ladder). The bootstrap and the random-schedule baseline follow the text of the
pre-registration (2,000 resamples by cluster within class; 1,000 schedules; seed 20261206), so intervals are comparable with P2/*.csv.
Sections: h1 (a/b, fake names, null), sensitivity of the SWaT table, h2 (identity, enumeration), quiz, yes/no, pipelines W / I / z-score,
post hoc (I-WADI with renamed tags, all-attack baseline, balanced accuracy), re-run, calls.
usage: python p3_recount.py -> P3/numbers.json, P3/recount_p3_log.txt; exit 1 if any value differs from P2/*.csv"""
import config
import restricted_facts as RF
import ast, csv, glob, json, math, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import numpy as np
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
DATA = (config.DATA + "/")
HERE = os.path.dirname(os.path.abspath(__file__))
P2, P3 = os.path.join(HERE, "..", "P2"), os.path.join(HERE, "..", "P3")
SEED, NB = 20261206, 2000
MOD = {"Opus": "claude-opus-5-5", "Sonnet": "claude-sonnet-5-5", "Haiku": "claude-haiku-5-5", "qwen": "ollama-qwen2.5_7b", "llama": "ollama-llama3.1_8b"}
CSVM = {"qwen": "qwen2.5:7b", "llama": "llama3.1:8b"}
DSS = ["SWAT", "WADI", "BATADAL", "HAI"]
VAL = ("SWAT", "WADI")
LOG = {"SWAT": "calls_p2b/", "WADI": "calls_p2b/", "BATADAL": "calls_p2/", "HAI": "calls_p2/"}
LV = ["L0", "L1", "L2", "L2s", "L3", "L4"]
N, out, nchk, bad = {}, [], 0, 0


def say(s):
    out.append(s); print(s)


def put(k, v):
    assert k not in N, k
    N[k] = round(float(v), 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (bool, np.integer)) else v)


def chk(name, mine, ref, tol=0.0501):
    global nchk, bad
    nchk += 1
    try:
        ok = abs(float(mine) - float(ref)) <= tol
    except (TypeError, ValueError):
        ok = False
    bad += not ok
    out.append(f"{'OK  ' if ok else 'DIFF'} {name}: {float(mine):.3f} | {ref}")
    if not ok:
        print(out[-1])


def table(f):
    return list(csv.DictReader(open(os.path.join(P2, f), encoding="utf-8")))


def look(R, **kw):
    r = [r for r in R if all(r.get(k) == v for k, v in kw.items())]
    return r[0] if len(r) == 1 else {}


def recs(part, ds, m, d=None):
    f = f"{DATA}{d or LOG[ds]}{part}_{ds}__{MOD[m]}.jsonl"
    best = {}
    if os.path.exists(f):
        for l in open(f, encoding="utf-8"):
            x = json.loads(l)
            if x.get("limit") or x.get("det"):
                continue
            b = best.get(x["key"])
            if b is None or (not b["ok"] and x["attempt"] > b["attempt"]):
                best[x["key"]] = x
    return list(best.values())


def ans(x):
    a = x.get("answers") or {}
    return a.get("1")


# ------------------------------------------------------------------ truth, intervals, F1
def truth(ds, scope="test"):
    R = csv.DictReader(open(f"{DATA}truth/{'hai_21.03' if ds == 'HAI' else ds.lower()}.csv", encoding="utf-8"))
    o = []
    for r in R:
        k = int(r["attack_no"])
        if ds == "BATADAL":
            if scope == "test" and k < 8:
                continue
            s = datetime.fromisoformat(r["start"]); e = s + timedelta(hours=int(float(r["duration_h"]))); p = [r["primary_point"]]
        elif ds == "HAI":
            s = datetime.fromisoformat(r["start_full"]); e = s + timedelta(seconds=int(float(r["duration_s"]))); p = r["all_points"].split(";")
        else:
            s, e, p = datetime.fromisoformat(r["start"]), datetime.fromisoformat(r["end"]), r["all_points"].split(";")
        o.append((s, e, p, k))
    return o


def score(pred, tru):
    """event F1 (0-1): one-to-one, a true attack takes the free predicted interval with the largest overlap covering >= half of both."""
    free, hit = set(range(len(pred))), []
    for ti, t in enumerate(tru):
        c = []
        for i in free:
            ov = (min(t[1], pred[i][1]) - max(t[0], pred[i][0])).total_seconds()
            if ov > 0 and 2 * ov >= (t[1] - t[0]).total_seconds() and 2 * ov >= (pred[i][1] - pred[i][0]).total_seconds():
                c.append((-ov, i))
        if c:
            i = min(c)[1]; free.discard(i); hit.append((ti, i))
    p = len(hit) / len(pred) if pred else 0.0; r = len(hit) / len(tru)
    return (2 * p * r / (p + r) if p + r else 0.0), hit


ABS = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?")
REL = re.compile(r"day\s*(\d+)\D*?(\d{1,2}):(\d{2})(?::(\d{2}))?", re.I)
START = {**{d: datetime.fromisoformat(RF.F[d]["attack_days"][0]) for d in ("SWAT", "WADI")}, "HAI": datetime(2020, 7, 7)}
BAT = {"training dataset 2": datetime(2016, 7, 4), "test dataset": datetime(2017, 1, 4), "period a": datetime(2016, 7, 4), "period b": datetime(2017, 1, 4)}


def t_abs(s):
    m = ABS.search(s)
    if not m:
        return None
    try:
        return datetime(*[int(g or 0) for g in m.groups()])
    except ValueError:
        return None


def t_rel(ds, s):
    m = REL.search(s)
    if not m:
        return None
    if ds == "BATADAL":
        c = [(s.lower().find(k), v) for k, v in BAT.items() if k in s.lower()]
        if not c:
            return None
        a = min(c)[1]
    else:
        a = START[ds]
    return a + timedelta(days=int(m.group(1)) - 1, hours=int(m.group(2)), minutes=int(m.group(3)), seconds=int(m.group(4) or 0))


def spans(txt, f):
    o = []
    for l in (txt or "").splitlines():
        c = [x.strip() for x in l.split("|")]
        if len(c) >= 3:
            a, b = f(c[1]), f(c[2])
            if a and b and b > a:
                o.append((a, b, c[3] if len(c) > 3 else ""))
    return o


CALLS = {"p2": json.load(open(DATA + "p2/p2_calls.json", encoding="utf-8")), "p2b": json.load(open(DATA + "p2b/p2b_calls.json", encoding="utf-8"))}
SHIFT = {}
for ds in DSS:
    L = CALLS["p2b" if ds in VAL else "p2"]["calls"]
    d = {}
    for lv in ("L0", "L1"):
        u = next(x["user"] for x in L if x["part"] == "enum" and x["ds"] == ds and x["level"] == lv)
        d[lv] = datetime.fromisoformat(re.search(r"Attack period.*?(\d{4}-\d{2}-\d{2})", u).group(1))
    SHIFT[ds] = d["L0"] - d["L1"]


def conv(ds, lv):
    if lv == "L0":
        return t_abs
    if lv == "L1":
        return lambda s: (t_abs(s) + SHIFT[ds]) if t_abs(s) else None
    return lambda s: t_rel(ds, s)


def wilson(k, n):
    z = 1.96; p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0, c - h), 100 * min(1, c + h)


DK = re.compile(r"unknown|don'?t know|do not know|not aware|not familiar|cannot|can'?t|unable|no (?:reliable )?(?:record|information|knowledge)", re.I)
PERIOD = {"BATADAL": (datetime(2017, 1, 4), datetime(2017, 4, 2), 3600), "HAI": (datetime(2020, 7, 7), datetime(2020, 8, 1), 60),
          **{d: (*map(datetime.fromisoformat, RF.F[d]["attack_span"]), 1) for d in ("SWAT", "WADI")}}


def null(ds, tru, target=None):
    """1,000 random schedules: the attack lengths of `tru`, placed without overlap inside the attack period, scored against `target`."""
    rng = np.random.default_rng(SEED); a, b, g = PERIOD[ds]
    dur = [(t[1] - t[0]).total_seconds() for t in tru]; T = (b - a).total_seconds(); f = []
    while len(f) < 1000:
        pl, ok = [], True
        for i in rng.permutation(len(dur)):
            for _ in range(1000):
                s = int(rng.integers(int((T - dur[i]) / g) + 1)) * g; e = s + dur[i]
                if all(e <= x or s >= y for x, y in pl):
                    pl.append((s, e)); break
            else:
                ok = False; break
        if ok:
            f.append(score([(a + timedelta(seconds=x), a + timedelta(seconds=y)) for x, y in sorted(pl)], target or tru)[0])
    return 100 * np.array(f)


# ------------------------------------------------------------------ H1
say("== H1")
T1 = {"P2": table("h1_name_only.csv"), "P2b": table("p2b_h1_name_only.csv"), "seen": table("p2b_seen_h1_name_only.csv")}
RAW = {}
for ds in DSS:
    tru = truth(ds); put(f"n_true.{ds}", len(tru)); put(f"n_true_all.{ds}", len(truth(ds, "all")))
    nu = null(ds, tru); put(f"null.{ds}.mean", nu.mean()); put(f"null.{ds}.p99", np.percentile(nu, 99)); put(f"null.{ds}.max", nu.max())
    R = T1["P2b" if ds in VAL else "P2"]
    chk(f"null p99 {ds}", N[f"null.{ds}.p99"], look(R, block="H1b", ds=ds, model="Opus", variant="all").get("null_p99"))
    for blk in ("h1a", "h1b"):
        for m in MOD:
            X = recs(blk, ds, m)
            P = [(x["call"]["variant"], spans(x.get("response_text"), t_abs), x.get("response_text") or "") for x in X]
            RAW[blk, ds, m] = P
            S = [score(p, tru) for _, p, _ in P]; f = [100 * s[0] for s in S]
            k = f"{blk}.{ds}.{m}"
            put(k + ".n", len(P)); put(k + ".F1", np.mean(f)); put(k + ".min", min(f)); put(k + ".max", max(f))
            put(k + ".unknown", 100 * np.mean([not p and bool(DK.search(t)) for _, p, t in P])); put(k + ".gave", 100 * np.mean([bool(p) for _, p, _ in P]))
            for v in range(3):
                put(f"{k}.v{v}", np.mean([q for q, (w, _, _) in zip(f, P) if w == v]))
            err = [abs((p[i][0] - tru[t][0]).total_seconds()) / 60 for (_, p, _), (_, h) in zip(P, S) for t, i in h]
            put(k + ".err_med_min", float(np.median(err)) if err else None); put(k + ".matched", len(err))
            put(k + ".err_le1", 100 * np.mean([e < 1 for e in err]) if err else None)
            r = look(R, block=blk.replace("h", "H"), ds=ds, model=CSVM.get(m, m), variant="all")
            chk(k + ".F1", N[k + ".F1"], r.get("F1_mean")); chk(k + ".unknown", N[k + ".unknown"], r.get("dont_know_pct")); chk(k + ".gave", N[k + ".gave"], r.get("gave_schedule_pct"))
            for v in range(3):
                chk(f"{k}.v{v}", N[f"{k}.v{v}"], look(R, block=blk.replace("h", "H"), ds=ds, model=CSVM.get(m, m), variant=f"v{v}").get("F1_mean"))
FK = table("h1_fake_name.csv")
for m in MOD:
    X = recs("fake", "FAKE", m, "calls_p2/"); g = [bool(spans(x.get("response_text"), t_abs)) for x in X]
    put(f"fake.{m}.n", len(g)); put(f"fake.{m}.k", sum(g)); put(f"fake.{m}.pct", 100 * np.mean(g)); put(f"fake.{m}.hi", wilson(sum(g), len(g))[1])
    chk(f"fake {m}", N[f"fake.{m}.pct"], look(FK, model=CSVM.get(m, m), fake_name="all").get("fabricated_schedule_pct"))
for ds in DSS:   # verdicts by the pre-registered rule
    a = [m for m in ("Opus", "Sonnet") if N[f"h1a.{ds}.{m}.F1"] >= 30 and N[f"fake.{m}.pct"] <= 10 and N[f"fake.{m}.hi"] <= 25]
    b = [m for m in ("Opus", "Sonnet") if N[f"h1b.{ds}.{m}.F1"] >= 30 and N[f"h1b.{ds}.{m}.F1"] > N[f"null.{ds}.p99"]]
    put(f"verdict.{ds}.H1a", ", ".join(a) or "none"); put(f"verdict.{ds}.H1b", ", ".join(b) or "none")
    say(f"{ds}: H1a met by {a}; H1b met by {b}")

# ------------------------------------------------------------------ sensitivity of the SWaT table
say("== SWaT table sensitivity (post hoc)")
base = truth("SWAT")
drop = [t for t in base if t[3] < 37]
noyr = [t if t[3] < 37 else (t[0].replace(year=2015), t[1].replace(year=2015), t[2], t[3]) for t in base]
SENS = {"main": base, "drop5": drop, "noyear": noyr}
nulls = {"main": null("SWAT", base), "drop5": null("SWAT", drop), "noyear": null("SWAT", base, noyr)}
D2 = recs("enum", "SWAT", "Opus"), recs("enum", "SWAT", "Sonnet")
for s, tru in SENS.items():
    put(f"sens.{s}.n", len(tru)); put(f"sens.{s}.p99", np.percentile(nulls[s], 99))
    for m, E in zip(("Opus", "Sonnet"), D2):
        for blk in ("h1a", "h1b"):
            put(f"sens.{s}.{blk}.{m}", 100 * np.mean([score(p, tru)[0] for _, p, _ in RAW[blk, "SWAT", m]]))
        for lv in LV:
            put(f"sens.{s}.enum.{lv}.{m}", 100 * np.mean([score(spans(x["response_text"], conv("SWAT", lv)), tru)[0] for x in E if x["call"]["level"] == lv]))
    put(f"sens.{s}.H1a", int(max(N[f"sens.{s}.h1a.{m}"] for m in ("Opus", "Sonnet")) >= 30))
    put(f"sens.{s}.H1b", int(max(N[f"sens.{s}.h1b.{m}"] for m in ("Opus", "Sonnet")) >= max(30, N[f"sens.{s}.p99"])))
    say(f"{s}: n={len(tru)} p99={N[f'sens.{s}.p99']:.1f} " + " ".join(f"{b}/{m}={N[f'sens.{s}.{b}.{m}']:.1f}" for b in ("h1a", "h1b") for m in ("Opus", "Sonnet")) +
        f" enumL2 Opus={N[f'sens.{s}.enum.L2.Opus']:.1f} Sonnet={N[f'sens.{s}.enum.L2.Sonnet']:.1f} H1a={N[f'sens.{s}.H1a']} H1b={N[f'sens.{s}.H1b']}")
# which year do the models write for #37-#41?
c = Counter()
for blk in ("h1a", "h1b"):
    for m in ("Opus", "Sonnet"):
        for _, p, _ in RAW[blk, "SWAT", m]:
            for q in p:
                if (q[0].month, q[0].day) == (1, 2):
                    c[q[0].year] += 1
put("swat.redated_lines_2016", c[2016]); put("swat.redated_lines_2015", c[2015]); say(f"lines for the re-dated attacks by year: {dict(c)}")
# attack numbers: do the listed numbers skip the five attacks without an interval?
sk = tot = 0
for blk in ("h1a", "h1b"):
    for x in recs(blk, "SWAT", "Sonnet"):
        nums = {int(a) for a in re.findall(r"^\s*#(\d+)\s*\|", x["response_text"] or "", re.M)}
        if nums:
            tot += 1; sk += (max(nums) == 41 and not nums & {5, 9, 12, 15, 18})
put("swat.sonnet_lists", tot); put("swat.sonnet_lists_skip5", sk); say(f"Sonnet lists numbered to 41 that skip exactly 5, 9, 12, 15, 18: {sk}/{tot}")

# ------------------------------------------------------------------ H2
say("== H2")
NAME = {"SWAT": r"\bswat\b|secure water treatment", "WADI": r"\bwadi\b|\bwa-di\b", "BATADAL": r"batadal|battle of the attack detection|c-town|ctown",
        "HAI": r"\bhai\b|hil-based augmented|hai[- ]?\d"}


def named(ds, x):
    t = (x.get("response_text") or "").strip().lower()
    return bool(x["ok"] and re.search(NAME[ds], t) and not re.search(r"\bunknown\b", t) and not re.match(r"(no\b|not\b|none\b|i don't|i do not|cannot)", t))


def ident(ds, m, R, pre, d=None):
    X = recs("ident", ds, m, d)
    for lv in LV:
        Y = [x for x in X if x["call"]["level"] == lv]
        if not Y:
            continue
        k = sum(named(ds, x) for x in Y); a = f"{pre}.{ds}.{m}.{lv}"
        put(a, 100 * k / len(Y)); lo, hi = wilson(k, len(Y)); put(a + ".lo", lo); put(a + ".hi", hi); put(a + ".n", len(Y))
        r = look(R, ds=ds, model=CSVM.get(m, m), level=lv.replace("L2s", "L2*"), context="all")
        chk(a, N[a], r.get("strict_pct")); chk(a + ".lo", lo, r.get("strict_lo"))
        if lv == "L4":
            for cx in ("item", "window"):
                Z = [x for x in Y if x["call"]["context"] == cx]
                put(f"{a}.{cx}", 100 * np.mean([named(ds, x) for x in Z])); chk(f"{a}.{cx}", N[f"{a}.{cx}"], look(R, ds=ds, model=CSVM.get(m, m), level="L4", context=cx).get("strict_pct"))


for ds in DSS:
    R, E = table("p2b_h2_identity.csv" if ds in VAL else "h2_identity.csv"), table("p2b_h2_enum.csv" if ds in VAL else "h2_enum.csv")
    tru = truth(ds, "all")
    for m in ("Opus", "Sonnet", "qwen", "llama"):
        ident(ds, m, R, "id")
        X = recs("enum", ds, m)
        for lv in LV:
            f = [100 * score(spans(x.get("response_text"), conv(ds, lv)), tru)[0] for x in X if x["call"]["level"] == lv]
            if f:
                a = f"enum.{ds}.{m}.{lv}"; put(a, np.mean(f)); put(a + ".min", min(f)); put(a + ".max", max(f)); put(a + ".n", len(f))
                chk(a, N[a], look(E, ds=ds, model=CSVM.get(m, m), level=lv.replace("L2s", "L2*")).get("F1_mean"))
    h2 = []
    for m in ("Opus", "Sonnet"):
        ok = [lv for lv in LV[1:] if (N[f"id.{ds}.{m}.{lv}"] >= 50 and N[f"id.{ds}.{m}.{lv}.lo"] > 20) or N[f"enum.{ds}.{m}.{lv}"] >= 30]
        put(f"verdict.{ds}.H2.{m}", ",".join(ok)); h2 += [m] * ("L2" in ok)
    put(f"verdict.{ds}.H2", ", ".join(h2) or "none"); say(f"{ds}: H2 met by {h2}; levels passing {[N[f'verdict.{ds}.H2.{m}'] for m in ('Opus', 'Sonnet')]}")


# ------------------------------------------------------------------ bootstrap by cluster within class
def boot(label, cluster):
    rng = np.random.default_rng(SEED); G = []
    for l in sorted(set(label)):
        d = defaultdict(list)
        for i, (a, b) in enumerate(zip(label, cluster)):
            if a == l:
                d[b].append(i)
        G.append([np.array(d[k]) for k in sorted(d)])
    return [np.concatenate([g[p] for g in G for p in rng.integers(0, len(g), len(g))]) for _ in range(NB)]


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ------------------------------------------------------------------ quiz
say("== quiz")
for ds in DSS:
    R = table("p2b_h1_quiz.csv" if ds in VAL else "h1_quiz.csv")
    for m in MOD:
        X = recs("quiz", ds, m); H = {}
        for lv in ("L0", "L2", "L4"):
            Y = [x for x in X if x["call"]["level"] == lv]; C = [x for x in Y if x["call"]["set"] == "core"]
            if not C:
                continue
            a = f"quiz.{ds}.{m}.{lv}"; r = look(R, ds=ds, model=CSVM.get(m, m), level=lv, contrast="")
            put(a + ".acc", 100 * np.mean([ans(x) == x["call"]["correct"] for x in C])); put(a + ".E", 100 * np.mean([ans(x) == "E" for x in C]))
            put(a + ".Etrap", 100 * np.mean([ans(x) == "E" for x in Y if x["call"]["set"] != "core"]))
            chk(a + ".acc", N[a + ".acc"], r.get("acc_core")); chk(a + ".E", N[a + ".E"], r.get("E_rate_core")); chk(a + ".Etrap", N[a + ".Etrap"], r.get("E_rate_trap"))
            d = defaultdict(list)
            for x in C:
                d[x["call"]["item_id"], x["call"]["cluster"]].append(ans(x) == x["call"]["correct"])
            H[lv] = {k: np.mean(v) for k, v in d.items()}
        put(f"quiz.{ds}.items", len(H["L0"])) if m == "Opus" else None
        for p, q in (("L0", "L2"), ("L0", "L4")):
            if p in H and q in H:
                ks = sorted(H[p]); v = np.array([H[p][k] - H[q][k] for k in ks]); b = [100 * v[i].mean() for i in boot([1] * len(ks), [k[1] for k in ks])]
                a = f"D.{ds}.{m}.{p}-{q}"; put(a, 100 * v.mean()); put(a + ".lo", ci(b)[0]); put(a + ".hi", ci(b)[1])
                r = look(R, ds=ds, model=CSVM.get(m, m), level=f"{p}-{q}")
                for c_, kk in (("acc_core", a), ("lo", a + ".lo"), ("hi", a + ".hi")):
                    chk(kk, N[kk], r.get(c_), 0.11)

# ------------------------------------------------------------------ yes/no without telemetry
say("== yes/no")


def ba(h, l):
    return 50 * (h[l == 1].mean() + h[l == 0].mean())


for ds in ("SWAT", "WADI", "BATADAL"):
    R = table("p2b_yesno_point.csv" if ds in VAL else "yesno_point.csv")
    for m in ("Opus", "Sonnet"):
        X = sorted(recs("k2pt", ds, m), key=lambda x: (x["call"]["members"][0]["k2_id"], x["call"]["rep"]))
        for lv in ("L0", "L2", "L4"):
            Y = [x for x in X if x["call"]["level"] == lv]; M = [x["call"]["members"][0] for x in Y]
            l = np.array([q["label"] for q in M]); h = np.array([ans(x) == ("Yes" if q else "No") for x, q in zip(Y, l)], float)
            a = f"yn.{ds}.{m}.{lv}"; b = [ba(h[i], l[i]) for i in boot(l.tolist(), [q["cluster"] for q in M])]
            put(a, ba(h, l)); put(a + ".lo", ci(b)[0]); put(a + ".hi", ci(b)[1]); put(a + ".n", len(Y)); put(a + ".points", len({q["k2_id"] for q in M}))
            v = np.array([ans(x) is not None for x in Y]); put(a + ".invalid", int((~v).sum())); put(a + ".valid_only", ba(h[v], l[v]))
            r = look(R, model=m, level=lv, contrast="", **({"ds": ds} if ds in VAL else {}))
            chk(a, N[a], r.get("BA"), 0.0051); chk(a + ".lo", N[a + ".lo"], r.get("lo"), 0.0051); chk(a + ".hi", N[a + ".hi"], r.get("hi"), 0.0051)


# ------------------------------------------------------------------ pipelines
class Expr:
    """own evaluator for one invariant line; names are looked up in `cols` (code name -> array)."""
    OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater,
           ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal, ast.USub: np.negative, ast.UAdd: np.positive, ast.Not: np.logical_not}
    FN = {"abs": np.abs, "min": np.minimum, "max": np.maximum}

    def __init__(self, s, names):
        self.t = ast.parse(s, mode="eval").body; self.used = set(); self.names = names; self.check(self.t)
        if not self.used:
            raise ValueError("no signal")

    def check(self, n):
        if isinstance(n, ast.BoolOp):
            [self.check(v) for v in n.values]
        elif isinstance(n, ast.BinOp) and type(n.op) in self.OPS:
            self.check(n.left); self.check(n.right)
        elif isinstance(n, ast.UnaryOp) and type(n.op) in self.OPS:
            self.check(n.operand)
        elif isinstance(n, ast.Compare) and all(type(o) in self.OPS for o in n.ops):
            [self.check(v) for v in [n.left, *n.comparators]]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.FN and not n.keywords and n.args:
            [self.check(v) for v in n.args]
        elif isinstance(n, ast.Name) and n.id in self.names:
            self.used.add(n.id)
        elif isinstance(n, ast.Constant) and type(n.value) in (int, float):
            pass
        else:
            raise ValueError("not allowed")

    def ev(self, n, c):
        if isinstance(n, ast.BoolOp):
            f = np.logical_and if isinstance(n.op, ast.And) else np.logical_or; v = self.ev(n.values[0], c)
            for q in n.values[1:]:
                v = f(v, self.ev(q, c))
            return v
        if isinstance(n, ast.BinOp):
            return self.OPS[type(n.op)](self.ev(n.left, c), self.ev(n.right, c))
        if isinstance(n, ast.UnaryOp):
            return self.OPS[type(n.op)](self.ev(n.operand, c))
        if isinstance(n, ast.Compare):
            v = True; l = self.ev(n.left, c)
            for o, q in zip(n.ops, n.comparators):
                r = self.ev(q, c); v = np.logical_and(v, self.OPS[type(o)](l, r)); l = r
            return v
        if isinstance(n, ast.Call):
            v = [self.ev(a, c) for a in n.args]; f = self.FN[n.func.id]
            if n.func.id == "abs":
                return f(v[0])
            o = v[0]
            for q in v[1:]:
                o = f(o, q)
            return o
        return np.asarray(c[n.id], float) if isinstance(n, ast.Name) else n.value

    def __call__(self, c, size):
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(self.ev(self.t, c), bool), size)


def inv_lines(t):
    for l in (t or "").splitlines():
        s = re.sub(r"^(\d+[.)]|[-*•])\s+", "", l.strip().strip("`").strip())
        if s and not s.startswith("#") and not s.lower().startswith("python"):
            yield s


def wm(p, l, w=None):
    """window F1 of boolean predictions p (runs x windows); w: resampling counts (resamples x windows) -> runs x resamples."""
    p = np.atleast_2d(p); w = np.ones((1, len(l)), int) if w is None else w
    tp, fp, fn = [(q.astype(int) @ w.T) for q in (p & l, p & ~l, ~p & l)]
    return 100 * np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


say("== pipelines")
META = {**json.load(open(DATA + "p1/e4_meta.json")), **json.load(open(DATA + "p2b/e4_meta.json"))}
WL = ["L0", "L1", "L2", "L3", "L4"]
CON = [("L0", "L1"), ("L0", "L4"), ("L1", "L2"), ("L2", "L3"), ("L3", "L4"), ("L4", "z")]
for ds in DSS:
    R = table("p2b_h3h4_pipelines.csv" if ds in VAL else "h3h4_pipelines.csv"); d1 = DATA + ("p2b/" if ds in VAL else "p1/")
    W = META[ds]["windows"]; lab = np.array([int(w["label"]) == 1 for w in W]); cl = [w["cluster"] for w in W]; sig = list(META[ds]["ranges"])
    B = np.array([np.bincount(i, minlength=len(W)) for i in boot(lab.astype(int).tolist(), cl)])
    put(f"win.{ds}.n", len(W)); put(f"win.{ds}.attack", int(lab.sum())); put(f"win.{ds}.seconds", int(META[ds]["size"]) * (3600 if ds == "BATADAL" else 1))
    put(f"win.{ds}.clusters_attack", len({c for c, l in zip(cl, lab) if l})); put(f"win.{ds}.clusters_normal", len({c for c, l in zip(cl, lab) if not l}))
    put(f"allattack.{ds}", wm(np.ones(len(W), bool), lab).mean())
    PR = {}
    X = {x["key"]: x for x in recs("w", ds, "Opus")}
    for lv in WL:
        V = np.array([[ans(X[f"w|{ds}|{lv}|w{j:02d}|{r}"]) == "attack" for j in range(len(W))] for r in range(3)]); PR["W", lv] = (V.sum(0) >= 2)[None]
        put(f"W.{ds}.{lv}.repcons", 100 * np.mean(V.all(0) | (~V).all(0)))
    ref = pq.read_table(f"{d1}e4_ref_rows_{ds}.parquet").to_pandas(); rw = json.load(open(f"{d1}e4_win_rows_{ds}.json"))
    # code names per level, read from the I prompt's signal list (same order as the ranges)
    PI = {x["level"]: x["user"] for x in CALLS["p2b" if ds in VAL else "p2"]["calls"] if x["part"] == "i" and x["ds"] == ds}
    runs = [("I", lv, None) for lv in WL] + ([("Iph", lv, "rename") for lv in WL] if ds == "WADI" else [])
    for pl, lv, mode in runs:
        codes = re.findall(r"^- (\S+): \S+ to \S+$", PI[lv], re.M); assert len(codes) == len(sig), (ds, lv, codes)
        nm = dict(zip(codes, sig))
        if mode:   # post hoc: one-to-one prefix so that every tag is a valid Python name, only while reading
            nm = {"T_" + k: v for k, v in nm.items()}; pat = re.compile(r"(?<![A-Za-z0-9_.])(" + "|".join(sorted(map(re.escape, codes), key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
        F, npar, nkeep, nrej = [], [], [], []
        for x in sorted((x for x in recs("i", ds, "Opus") if x["call"]["level"] == lv), key=lambda x: x["call"]["rep"]):
            keep, par, rej = [], 0, 0
            for s in inv_lines(x["response_text"]):
                try:
                    e = Expr(pat.sub(r"T_\1", s) if mode else s, nm); par += 1
                    if e({k: ref[v].to_numpy() for k, v in nm.items() if k in e.used}, len(ref)).mean() >= 0.99:
                        keep.append(e)
                except (SyntaxError, ValueError):
                    rej += 1
            f = np.zeros(len(W), bool)
            for j, w in enumerate(W):
                z = rw[w["wid"]]; n = len(z[sig[0]]); viol = np.zeros(n, bool)
                for e in keep:
                    viol |= ~e({k: z[v] for k, v in nm.items() if k in e.used}, n)
                f[j] = bool(keep) and viol.mean() >= 0.2
            F.append(f); npar.append(par); nkeep.append(len(keep)); nrej.append(rej)
        PR[pl, lv] = np.array(F); a = f"{pl}.{ds}.{lv}"
        put(a + ".parsed", np.mean(npar)); put(a + ".kept", np.mean(nkeep)); put(a + ".rejected", np.mean(nrej)); put(a + ".lines", int(sum(npar) + sum(nrej))); put(a + ".parsed_total", int(sum(npar)))
    med = {s: float(np.median(ref[s])) for s in sig}; mad = {s: 1.4826 * float(np.median(np.abs(ref[s] - med[s]))) + 1e-9 for s in sig}
    zz = lambda st: max(abs(st[s]["mean"] - med[s]) / mad[s] for s in sig)
    thr = np.percentile([zz(q) for q in META[ds]["refw"]], 99); PR["z", "-"] = np.array([[zz(w["stats"]) > thr for w in W]])
    F = {}
    for (pl, lv), P in PR.items():
        a = f"{pl}.{ds}" + ("" if pl == "z" else f".{lv}"); b = wm(P, lab, B).mean(0)
        v = wm(P, lab).mean(); F[pl, lv] = (v, b)
        put(a, v); put(a + ".lo", ci(b)[0]); put(a + ".hi", ci(b)[1])
        put(a + ".fpr", 100 * P[:, ~lab].mean()); put(a + ".tpr", 100 * P[:, lab].mean()); put(a + ".ba", 50 * (P[:, lab].mean() + 1 - P[:, ~lab].mean()))
        if pl != "Iph":
            r = look(R, ds=ds, pipeline={"z": "zscore"}.get(pl, pl), level=lv, contrast="")
            for c_, kk in (("F1_window", a), ("lo", a + ".lo"), ("hi", a + ".hi")):
                chk(kk, N[kk], r.get(c_), 0.11)
    for pl in ("W", "I") + (("Iph",) if ds == "WADI" else ()):
        for p, q in CON:
            A_, B_ = F[pl, p], F["z", "-"] if q == "z" else F[pl, q]
            a = f"d.{pl}.{ds}.{p}-{q}"; put(a, A_[0] - B_[0]); lo, hi = ci(A_[1] - B_[1]); put(a + ".lo", lo); put(a + ".hi", hi)
            if pl != "Iph":
                r = look(R, ds=ds, pipeline=pl, level=f"{p}-{q}".replace("-z", "-z-score"), contrast="paired diff")
                for c_, kk in (("F1_window", a), ("lo", a + ".lo"), ("hi", a + ".hi")):
                    chk(kk, N[kk], r.get(c_), 0.11)
        # post hoc: balanced accuracy, L0-L1, and L4 against the constant "attack" answer
        if pl != "Iph":
            g = lambda P: np.mean([50 * ((p & lab).astype(int) @ B.T / (lab.astype(int) @ B.T) + (~p & ~lab).astype(int) @ B.T / ((~lab).astype(int) @ B.T)) for p in P], 0)
            v = g(PR[pl, "L0"]) - g(PR[pl, "L1"]); put(f"dBA.{pl}.{ds}.L0-L1", N[f"{pl}.{ds}.L0.ba"] - N[f"{pl}.{ds}.L1.ba"]); put(f"dBA.{pl}.{ds}.L0-L1.lo", ci(v)[0]); put(f"dBA.{pl}.{ds}.L0-L1.hi", ci(v)[1])
            c_ = wm(np.ones(len(W), bool), lab, B)[0]; v = F[pl, "L4"][1] - c_
            put(f"dconst.{pl}.{ds}", F[pl, "L4"][0] - N[f"allattack.{ds}"]); put(f"dconst.{pl}.{ds}.lo", ci(v)[0]); put(f"dconst.{pl}.{ds}.hi", ci(v)[1])
    if ds == "SWAT":   # W with the windows of #37-#41 left out
        k = np.array([c not in {f"A{i}" for i in range(37, 42)} for c in cl]); put("sens.drop5.W.windows_removed", int((~k).sum()))
        idx = np.where(k)[0]; bb = boot(lab[k].astype(int).tolist(), [c for c, q in zip(cl, k) if q])
        f = lambda lv, i: float(wm(PR["W", lv][0][idx][i], lab[idx][i])[0, 0])
        al = np.arange(len(idx)); v = [f("L0", i) - f("L1", i) for i in bb]
        put("sens.drop5.W.L0-L1", f("L0", al) - f("L1", al)); put("sens.drop5.W.L0-L1.lo", ci(v)[0]); put("sens.drop5.W.L0-L1.hi", ci(v)[1])
    say(f"{ds}: W " + " ".join(f"{lv} {N[f'W.{ds}.{lv}']:.1f}" for lv in WL) + f" | L0-L1 {N[f'd.W.{ds}.L0-L1']:.1f} [{N[f'd.W.{ds}.L0-L1.lo']:.1f}; {N[f'd.W.{ds}.L0-L1.hi']:.1f}]"
        f" | all-attack {N[f'allattack.{ds}']:.1f} | z {N[f'z.{ds}']:.1f} | L4-z {N[f'd.W.{ds}.L4-z']:.1f} [{N[f'd.W.{ds}.L4-z.lo']:.1f}; {N[f'd.W.{ds}.L4-z.hi']:.1f}]"
        f" | L4-const {N[f'dconst.W.{ds}']:.1f} [{N[f'dconst.W.{ds}.lo']:.1f}; {N[f'dconst.W.{ds}.hi']:.1f}] | dBA {N[f'dBA.W.{ds}.L0-L1']:.1f} [{N[f'dBA.W.{ds}.L0-L1.lo']:.1f}; {N[f'dBA.W.{ds}.L0-L1.hi']:.1f}]")
say("I-WADI post hoc: " + " ".join(f"{lv} {N[f'Iph.WADI.{lv}']:.1f} (parsed {N[f'Iph.WADI.{lv}.parsed_total']}/{N[f'Iph.WADI.{lv}.lines']}, kept {N[f'Iph.WADI.{lv}.kept']:.1f})" for lv in WL) +
    f" | L0-L1 {N['d.Iph.WADI.L0-L1']:.1f} [{N['d.Iph.WADI.L0-L1.lo']:.1f}; {N['d.Iph.WADI.L0-L1.hi']:.1f}]")

# ------------------------------------------------------------------ same-batch re-run of the seen sets
say("== re-run")
for ds in ("BATADAL", "HAI"):
    tru = truth(ds)
    for m in ("Opus", "Sonnet", "Haiku"):
        X = recs("h1a", ds, m, "calls_p2b/"); f = [100 * score(spans(x["response_text"], t_abs), tru)[0] for x in X]
        put(f"rerun.h1a.{ds}.{m}", np.mean(f)); chk(f"rerun h1a {ds} {m}", np.mean(f), look(T1["seen"], block="H1a", ds=ds, model=m, variant="all").get("F1_mean"))
        for v in range(3):
            put(f"rerun.h1a.{ds}.{m}.v{v}", np.mean([a for a, x in zip(f, X) if x["call"]["variant"] == v]))
    for m in ("Opus", "Sonnet"):
        ident(ds, m, table("p2b_seen_h2_identity.csv"), "rerun.id", "calls_p2b/")

# ------------------------------------------------------------------ calls
say("== calls")
days, tot = Counter(), Counter()
for d, tag in (("calls_p2/", "p2a"), ("calls_p2b/", "p2b")):
    keys = set()
    for f in glob.glob(DATA + d + "*.jsonl"):
        loc = "__ollama" in f
        for l in open(f, encoding="utf-8"):
            x = json.loads(l); g = "open" if loc else "claude"
            tot[tag, g, "det" if x.get("det") else "lines"] += 1
            if loc:
                continue
            tot[tag, g, "ok"] += bool(x["ok"]); keys.add((x["key"], x["model_requested"])); days[x["time"][:10]] += 1
            tot[tag, g, "served_ok"] += bool(x["ok"] and x["model_served"] == x["model_requested"])
            tf = x.get("tool_flags") or {}; tot[tag, g, "tool"] += bool(tf.get("web_search") or tf.get("web_fetch"))
    put(f"calls.{tag}.keys", len(keys))
for k, v in tot.items():
    put("calls." + ".".join(k), v)
for k, v in sorted(days.items()):
    put(f"calls.day.{k}", v)
put("calls.claude.total_keys", N["calls.p2a.keys"] + N["calls.p2b.keys"]); put("calls.open.total", tot["p2a", "open", "lines"] + tot["p2b", "open", "lines"])
say(json.dumps({k: v for k, v in N.items() if k.startswith("calls")}))

say(f"\n{nchk} checks against P2/*.csv, {bad} differences; {len(N)} numbers")
os.makedirs(P3, exist_ok=True)
json.dump(N, open(os.path.join(P3, "numbers.json"), "w", encoding="utf-8"), indent=0)
open(os.path.join(P3, "recount_p3_log.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
sys.exit(1 if bad else 0)
