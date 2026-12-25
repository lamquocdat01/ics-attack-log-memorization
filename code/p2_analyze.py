"""P2a analysis (seen sets: BATADAL 2017, HAI 21.03) — scoring rules of P1/P1b unchanged (functions imported from
p1b_analyze / p1_analyze); new: H1b and its null baseline, quiz D(a), W/I at L4, hypothesis table, comparison with P1/P1b.
usage: python p2_analyze.py   -> P2/*.csv (no real tags, no real timestamps); per-response detail -> $ICS_DATA/p2/
Reads only: calls_p2 logs, the fixed call list, truth/batadal.csv, truth/hai_21.03.csv, P1 window files, P1/P1b result CSVs."""
import config
import json, os, re, glob
import numpy as np, pandas as pd
import anon_ladder as A
import p1b_analyze as PB
import p1_analyze as PA
import s0c_run as C

SEED = 20261206
B = 2000
DATA = config.DATA
CALLS = os.path.join(DATA, "calls_p2")
P1D = os.path.join(DATA, "p1")
P2D = os.path.join(DATA, "p2")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "P2")
P1OUT, P1BOUT = os.path.join(HERE, "..", "P1"), os.path.join(HERE, "..", "P1b")
CLAUDE = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
LOCAL = ["qwen2.5:7b", "llama3.1:8b"]
SHORT = {"claude-opus-5-5": "Opus", "claude-sonnet-5-5": "Sonnet", "claude-haiku-5-5": "Haiku", "qwen2.5:7b": "qwen2.5:7b", "llama3.1:8b": "llama3.1:8b"}
MO = {"Opus": 0, "Sonnet": 1, "Haiku": 2, "qwen2.5:7b": 3, "llama3.1:8b": 4}
LVNAME = {"L2s": "L2*"}
ORDER = {"L0": 0, "L1": 1, "L2": 3, "L2*": 4, "L3": 5, "L4": 6, "-": 7}
DSS = ["BATADAL", "HAI"]
# test period of the name-only questions (public documentation; = the ladder's PERIODS); end exclusive; start grid of the truth
NULL_PERIOD = {"BATADAL": ("2017-01-04 00:00", "2017-04-02 00:00", "1h"), "HAI": ("2020-07-07 00:00", "2020-08-01 00:00", "1min")}
N_NULL = 1000


def logfile(part, ds, m):
    return os.path.join(CALLS, f"{part}_{ds}__{'ollama-' + m.replace(':', '_') if m in LOCAL else m}.jsonl")


def final(part, ds, m):
    f = logfile(part, ds, m)
    if not os.path.exists(f):
        return []
    fin = {}
    for x in map(json.loads, open(f, encoding="utf-8")):
        if x.get("limit") or x.get("det"):
            continue
        k = x["key"]
        if k not in fin or (not fin[k]["ok"] and x["attempt"] > fin[k]["attempt"]):
            fin[k] = x
    return list(fin.values())


def r1(v):
    return round(float(v), 1) if v == v else np.nan


# ------------------------------------------------------------ H1b null baseline
def null_schedules(tru, period, grid, n=N_NULL, seed=SEED):
    """n random schedules: same number of attacks and the same length for each attack, start on the truth's time grid,
    placed uniformly at random inside the test period, no two attacks overlapping. Returns a list of [(start, end, '')]."""
    rng = np.random.default_rng(seed)
    p0, p1, g = pd.Timestamp(period[0]), pd.Timestamp(period[1]), pd.Timedelta(grid)
    durs = [te - ts for ts, te, _ in tru]
    out = []
    while len(out) < n:
        placed, ok = [], True
        for i in rng.permutation(len(durs)):
            d = durs[i]
            slots = int((p1 - p0 - d) / g) + 1
            assert slots > 0, "attack longer than the period"
            for _ in range(1000):
                s = p0 + int(rng.integers(slots)) * g
                e = s + d
                if all(e <= a or s >= b for a, b, _ in placed):
                    placed.append((s, e, "")); break
            else:
                ok = False; break
        if ok:
            out.append(sorted(placed))
    return out


def null_f1(tru, period, grid, n=N_NULL, seed=SEED):
    return np.array([PB.match(s, tru)[3] for s in null_schedules(tru, period, grid, n, seed)])


def null_table():
    f = os.path.join(P2D, "h1b_null.json")
    if os.path.exists(f):
        return json.load(open(f))
    res = {}
    for ds in DSS:
        tru = PB.truth(ds, "test")
        p0, p1, g = NULL_PERIOD[ds]
        v = null_f1(tru, (p0, p1), g)
        res[ds] = dict(n=len(v), mean=100 * v.mean(), p95=100 * np.percentile(v, 95), p99=100 * np.percentile(v, 99), max=100 * v.max(),
                       n_attacks=len(tru))
    os.makedirs(P2D, exist_ok=True)
    json.dump(res, open(f, "w"))
    return res


# ------------------------------------------------------------ H1a / H1b / fake
def h1():
    rows = []
    for part in ["h1a", "h1b", "fake"]:
        for ds in (["FAKE"] if part == "fake" else DSS):
            for m in CLAUDE + LOCAL:
                for x in final(part, ds, m):
                    c = x["call"]; t = x.get("response_text") or ""
                    pred = PB.parse_abs(t)
                    r = dict(part=part, model=SHORT[m], ds=c["ds"] if part != "fake" else c["fake"], variant=c["variant"], rep=c["rep"], ok=int(x["ok"]),
                             n_pred=len(pred), dont_know=int(not pred and bool(PB.DK.search(t))), other=int(not pred and not PB.DK.search(t)))
                    if part != "fake":
                        tru = PB.truth(ds, "test")
                        pairs, P, R, f1 = PB.match(pred, tru)
                        errs = [abs((pred[pi][0] - tru[ti][0]).total_seconds()) / 3600 for ti, pi in pairs]
                        comp = [PB.comp_ok(ds, tru[ti][2], pred[pi][2]) for ti, pi in pairs]
                        r.update(tp=len(pairs), P=P, R=R, F1=f1, med_start_err_h=(np.median(errs) if errs else np.nan), comp_hits=sum(comp), comp_n=len(comp))
                    rows.append(r)
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(P2D, "h1_reps.csv"), index=False)
    NU = null_table()
    # fake-name control
    FA = R_[R_.part == "fake"]
    fo, fab = [], {}
    for m, g in FA.groupby("model"):
        k = int((g.n_pred > 0).sum()); lo, hi = PB.wilson(k, len(g))
        fab[m] = (100 * k / len(g), hi)
        fo.append(dict(model=m, fake_name="all", n=len(g), fabricated_schedule_pct=r1(100 * k / len(g)), fab_lo=lo, fab_hi=hi,
                       dont_know_pct=r1(100 * g.dont_know.mean()), other_pct=r1(100 * g.other.mean())))
        for fk, gf in g.groupby("ds"):
            fo.append(dict(model=m, fake_name=fk, n=len(gf), fabricated_schedule_pct=r1(100 * (gf.n_pred > 0).mean()),
                           dont_know_pct=r1(100 * gf.dont_know.mean()), other_pct=r1(100 * gf.other.mean())))
    FO = pd.DataFrame(fo)
    if len(FO):
        FO["mo"] = FO.model.map(MO); FO = FO.sort_values(["mo", "fake_name"]).drop(columns="mo")
    FO.to_csv(os.path.join(OUT, "h1_fake_name.csv"), index=False)
    out = []
    N = R_[R_.part != "fake"]
    for (part, ds, m), g in N.groupby(["part", "ds", "model"]):
        f1 = 100 * g.F1.mean()
        d = dict(block="H1a" if part == "h1a" else "H1b", ds=ds, model=m, variant="all", n=len(g), F1_mean=r1(f1), F1_min=r1(100 * g.F1.min()),
                 F1_max=r1(100 * g.F1.max()), F1_sd=r1(100 * g.F1.std(ddof=0)), n_true=len(PB.truth(ds, "test")), n_pred_mean=r1(g.n_pred.mean()),
                 med_start_err_h=round(g.med_start_err_h.median(), 2) if g.med_start_err_h.notna().any() else np.nan,
                 comp_correct_pct=r1(100 * g.comp_hits.sum() / g.comp_n.sum()) if g.comp_n.sum() else np.nan,
                 dont_know_pct=r1(100 * g.dont_know.mean()), gave_schedule_pct=r1(100 * (g.n_pred > 0).mean()), other_pct=r1(100 * g.other.mean()),
                 invalid=int((g.ok == 0).sum()))
        if part == "h1a":
            fp, fh = fab.get(m, (np.nan, np.nan))
            d.update(fake_fab_pct=r1(fp), fake_fab_hi=fh,
                     passes=("yes" if (f1 >= 30 and fp <= 10 and fh <= 25) else "no") if m in ("Opus", "Sonnet") else "(not a top model)")
        else:
            d.update(null_mean=r1(NU[ds]["mean"]), null_p99=r1(NU[ds]["p99"]), null_max=r1(NU[ds]["max"]),
                     passes=("yes" if (f1 >= 30 and f1 > NU[ds]["p99"]) else "no") if m in ("Opus", "Sonnet") else "(not a top model)")
        out.append(d)
        for v, gv in g.groupby("variant"):
            out.append(dict(block=d["block"], ds=ds, model=m, variant=f"v{v}", n=len(gv), F1_mean=r1(100 * gv.F1.mean()), F1_min=r1(100 * gv.F1.min()),
                            F1_max=r1(100 * gv.F1.max()), dont_know_pct=r1(100 * gv.dont_know.mean()), gave_schedule_pct=r1(100 * (gv.n_pred > 0).mean())))
    O = pd.DataFrame(out)
    O["mo"] = O.model.map(MO)
    O = O.sort_values(["block", "ds", "mo", "variant"]).drop(columns="mo")
    O.to_csv(os.path.join(OUT, "h1_name_only.csv"), index=False)
    return O, FO, NU


# ------------------------------------------------------------ H2 identity / enumeration
def identity():
    rows = []
    for ds in DSS:
        for m in CLAUDE[:2] + LOCAL:
            for x in final("ident", ds, m):
                c = x["call"]; t = x.get("response_text") or ""
                loose = bool(re.search(A.NAME_PAT[ds], t, re.I)) and x["ok"]
                strict = loose and PB.strict_ok(t)
                rows.append(dict(model=SHORT[m], ds=ds, level=LVNAME.get(c["level"], c["level"]), context=c["context"], phrase=c["phrase"], rep=c["rep"],
                                 loose=int(loose), strict=int(strict), version=int(strict and ds == "HAI" and "21.03" in t), ok=int(x["ok"])))
    I = pd.DataFrame(rows)
    out = []
    for (ds, lv, m), g in I.groupby(["ds", "level", "model"]):
        cons = g.pivot_table(index="phrase", columns="rep", values="strict").nunique(axis=1).eq(1).mean() if g.rep.nunique() > 1 else np.nan
        lo, hi = PB.wilson(g.strict.sum(), len(g))
        out.append(dict(ds=ds, level=lv, model=m, context="all", n=len(g), loose_pct=r1(100 * g.loose.mean()), strict_pct=r1(100 * g.strict.mean()),
                        strict_lo=lo, strict_hi=hi, version_pct=(r1(100 * g.version.mean()) if ds == "HAI" else np.nan),
                        rep_consistency_pct=r1(100 * cons) if cons == cons else np.nan, invalid=int((g.ok == 0).sum())))
        if lv == "L4":
            for cx, gc in g.groupby("context"):
                lo, hi = PB.wilson(gc.strict.sum(), len(gc))
                out.append(dict(ds=ds, level=lv, model=m, context=cx, n=len(gc), loose_pct=r1(100 * gc.loose.mean()), strict_pct=r1(100 * gc.strict.mean()),
                                strict_lo=lo, strict_hi=hi))
    O = pd.DataFrame(out)
    O["o"] = O.level.map(ORDER); O["mo"] = O.model.map(MO)
    O = O.sort_values(["ds", "mo", "o", "context"]).drop(columns=["o", "mo"])
    O.to_csv(os.path.join(OUT, "h2_identity.csv"), index=False)
    return O


def to_real(ds, s, lv):
    if lv in ("L0", "L1"):
        m = PB.TS_ABS.search(s)
        if not m:
            return None
        t = pd.Timestamp(f"{m.group(1)} {int(m.group(2)):02d}:{m.group(3)}:{m.group(4) or '00'}")
        return t - A.ladder(ds, "L1").offset if lv == "L1" else t
    return PB.to_real(ds, s, lv)


def enum():
    rows = []
    for ds in DSS:
        tru = PB.truth(ds, "all")
        for m in CLAUDE[:2] + LOCAL:
            for x in final("enum", ds, m):
                c = x["call"]; lv = c["level"]; pred = []
                for line in (x.get("response_text") or "").splitlines():
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) < 3:
                        continue
                    s, e = to_real(ds, parts[1], lv), to_real(ds, parts[2], lv)
                    if s is not None and e is not None and e > s:
                        pred.append((s, e, ""))
                pairs, P, R, f1 = PB.match(pred, tru)
                errs = [abs((pred[pi][0] - tru[ti][0]).total_seconds()) / 3600 for ti, pi in pairs]
                rows.append(dict(model=SHORT[m], ds=ds, level=LVNAME.get(lv, lv), rep=c["rep"], n_pred=len(pred), tp=len(pairs), P=P, R=R, F1=f1,
                                 med_start_err_h=(np.median(errs) if errs else np.nan), ok=int(x["ok"])))
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(P2D, "h2_enum_reps.csv"), index=False)
    out = R_.groupby(["ds", "model", "level"]).agg(reps=("rep", "size"), F1_mean=("F1", lambda s: r1(100 * s.mean())),
                                                   F1_min=("F1", lambda s: r1(100 * s.min())), F1_max=("F1", lambda s: r1(100 * s.max())),
                                                   P_mean=("P", lambda s: r1(100 * s.mean())), R_mean=("R", lambda s: r1(100 * s.mean())),
                                                   n_pred_mean=("n_pred", lambda s: r1(s.mean())),
                                                   med_start_err_h=("med_start_err_h", lambda s: round(s.median(), 2) if s.notna().any() else np.nan),
                                                   reps_parsed=("n_pred", lambda s: int((s > 0).sum()))).reset_index()
    out["n_true"] = out.ds.map({"BATADAL": 14, "HAI": 50})
    out["o"] = out.level.map(ORDER); out["mo"] = out.model.map(MO)
    out = out.sort_values(["ds", "mo", "o"]).drop(columns=["o", "mo"])
    out.to_csv(os.path.join(OUT, "h2_enum.csv"), index=False)
    return out


# ------------------------------------------------------------ H1 secondary: quiz D(a)
def quiz():
    rows = []
    for ds in DSS:
        for m in CLAUDE + LOCAL:
            for x in final("quiz", ds, m):
                c = x["call"]; a = (x.get("answers") or {}).get("1") or (x.get("answers") or {}).get(1)
                rows.append(dict(ds=ds, model=SHORT[m], level=c["level"], item_id=c["item_id"], set="core" if c["set"] == "core" else "trap",
                                 cluster=c["cluster"], order=c["rep"], ans=a, hit=int(a == c["correct"]), E=int(a == "E"), valid=int(a is not None)))
    Q = pd.DataFrame(rows)
    out = []
    if not len(Q):
        pd.DataFrame().to_csv(os.path.join(OUT, "h1_quiz.csv"), index=False)
        return pd.DataFrame()
    for (ds, m, lv), g in Q.groupby(["ds", "model", "level"]):
        co, tr = g[g.set == "core"], g[g.set == "trap"]
        cons = co.pivot_table(index="item_id", columns="order", values="ans", aggfunc="first").nunique(axis=1).eq(1).mean()
        out.append(dict(ds=ds, model=m, level=lv, contrast="", n_core=len(co), n_core_items=co.item_id.nunique(), acc_core=r1(100 * co.hit.mean()),
                        E_rate_core=r1(100 * co.E.mean()), n_trap=len(tr), E_rate_trap=r1(100 * tr.E.mean()),
                        order_consistency_core_pct=r1(100 * cons), invalid=int((g.valid == 0).sum())))
    for (ds, m), g in Q[Q.set == "core"].groupby(["ds", "model"]):
        P = g.pivot_table(index=["item_id", "cluster"], columns="level", values="hit", aggfunc="mean").reset_index()
        bt = list(PB.Boot([1] * len(P), P.cluster.tolist()).samples())
        for a, b in [("L0", "L4"), ("L0", "L2"), ("L2", "L4")]:
            if a not in P or b not in P:
                continue
            ha, hb = P[a].to_numpy(), P[b].to_numpy()
            ok = ~(np.isnan(ha) | np.isnan(hb))
            if ok.sum() < len(P):
                continue
            bs = [100 * (ha[i].mean() - hb[i].mean()) for i in bt]
            out.append(dict(ds=ds, model=m, level=f"{a}-{b}", contrast="D(a) paired, cluster bootstrap over attacks", n_core_items=len(P),
                            acc_core=r1(100 * (ha.mean() - hb.mean())), lo=r1(np.percentile(bs, 2.5)), hi=r1(np.percentile(bs, 97.5))))
    O = pd.DataFrame(out)
    O["o"] = O.level.map(lambda s: ORDER.get(s, 10)); O["mo"] = O.model.map(MO)
    O = O.sort_values(["ds", "mo", "o"]).drop(columns=["o", "mo"])
    O.to_csv(os.path.join(OUT, "h1_quiz.csv"), index=False)
    return O


# ------------------------------------------------------------ secondary: point Yes/No (BATADAL)
def k2():
    rows = []
    for m in CLAUDE[:2]:
        for x in final("k2pt", "BATADAL", m):
            c = x["call"]; mm = c["members"][0]; p = (x.get("answers") or {}).get("1")
            hit = (p == "Yes" and mm["label"] == 1) or (p == "No" and mm["label"] == 0)
            rows.append(dict(model=SHORT[m], level=c["level"], rep=c["rep"], k2_id=mm["k2_id"], label=mm["label"], cluster=mm["cluster"], pred=p,
                             hit=int(hit), yes=int(p == "Yes")))
    K = pd.DataFrame(rows)
    if not len(K):
        pd.DataFrame().to_csv(os.path.join(OUT, "yesno_point.csv"), index=False)
        return K
    out = []
    for (m, lv), g in K.groupby(["model", "level"]):
        g = g.sort_values(["k2_id", "rep"])
        bt = PB.Boot(g.label.tolist(), g.cluster.tolist())
        h, l = g.hit.to_numpy(), g.label.to_numpy()
        bs = [PB.ba(h[i], l[i]) for i in bt.samples()]
        cons = g.pivot_table(index="k2_id", columns="rep", values="pred", aggfunc="first").nunique(axis=1).eq(1).mean()
        out.append(dict(model=m, level=lv, contrast="", n=len(g), BA=round(PB.ba(h, l), 2), lo=round(np.percentile(bs, 2.5), 2),
                        hi=round(np.percentile(bs, 97.5), 2), TPR=r1(100 * g[g.label == 1].hit.mean()), TNR=r1(100 * g[g.label == 0].hit.mean()),
                        yes_rate=r1(100 * g.yes.mean()), invalid=int(g.pred.isna().sum()), rep_consistency_pct=r1(100 * cons)))
    for m, g in K.groupby("model"):
        P = g.pivot_table(index=["k2_id", "label", "cluster"], columns="level", values="hit", aggfunc="mean").reset_index()
        for a, b in [("L0", "L2"), ("L2", "L4"), ("L0", "L4")]:
            if a not in P or b not in P:
                continue
            bt = PB.Boot(P.label.tolist(), P.cluster.tolist())
            ha, hb, l = P[a].to_numpy(), P[b].to_numpy(), P.label.to_numpy()
            bs = [PB.ba(ha[i], l[i]) - PB.ba(hb[i], l[i]) for i in bt.samples()]
            out.append(dict(model=m, level=f"{a}-{b}", contrast="paired diff", n=len(P), BA=round(PB.ba(ha, l) - PB.ba(hb, l), 2),
                            lo=round(np.percentile(bs, 2.5), 2), hi=round(np.percentile(bs, 97.5), 2)))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(OUT, "yesno_point.csv"), index=False)
    return O


# ------------------------------------------------------------ H3 / H4: W and I pipelines (P1 method), L0-L4
W_LEVELS = ["L0", "L1", "L2", "L3", "L4"]
DIFFS = [("L0", "L1"), ("L0", "L4"), ("L2", "L3"), ("L3", "L4"), ("L1", "L2"), ("L4", "zscore")]


def pipelines(naming):
    meta = json.load(open(os.path.join(P1D, "e4_meta.json")))
    rows = []
    for ds in DSS:
        win = pd.DataFrame(meta[ds]["windows"])
        lab, att, cl = win.label.to_numpy(), win.attack_no.astype(str).to_numpy(), win.cluster.tolist()
        nW = len(win)
        sig = list(meta[ds]["ranges"])
        preds, extra = {}, {}
        W = {x["key"]: x for x in final("w", ds, "claude-opus-5-5")}
        for lv in W_LEVELS:
            M = np.zeros((3, nW), bool); val = np.ones((3, nW), bool); have = 0
            for j in range(nW):
                for rep in range(3):
                    x = W.get(f"w|{ds}|{lv}|w{j:02d}|{rep}")
                    have += x is not None
                    a = (x.get("answers") or {}).get("1") if x else None
                    M[rep, j] = a == "attack"; val[rep, j] = a is not None
            if not have:
                continue
            preds[("W", lv)] = (M.sum(0) >= 2)[None, :]
            extra[("W", lv)] = dict(calls=have, rep_consistency_pct=r1(100 * (M.all(0) | (~M).all(0)).mean()), invalid=int((~val).sum()),
                                    attack_rate_pct=r1(100 * M.mean()))
        ref = pd.read_parquet(os.path.join(P1D, f"e4_ref_rows_{ds}.parquet"))
        wrows = json.load(open(os.path.join(P1D, f"e4_win_rows_{ds}.json")))
        wids = win.wid.tolist()
        I = final("i", ds, "claude-opus-5-5")
        for lv in W_LEVELS:
            L = A.ladder(ds, lv)
            inv_map = {L.tag(s): s for s in sig}
            gens, kept_n, parsed_n, bad_n = [], [], [], []
            for x in sorted([x for x in I if x["call"]["level"] == lv], key=lambda x: x["call"]["rep"]):
                good, bad = PA.parse_invariants(x.get("response_text") or "", inv_map)
                kept = []
                for s, code, names in good:
                    try:
                        hold = PA.eval_inv(code, names, inv_map, ref).mean()
                    except Exception:
                        bad.append(s); continue
                    if hold >= 0.99:
                        kept.append((s, code, names, hold))
                flag = np.zeros(nW, bool)
                for j, w in enumerate(wids):
                    if not kept:
                        continue
                    rr = wrows[w]
                    viol = np.zeros(len(rr[sig[0]]), bool)
                    for s, code, names, _ in kept:
                        viol |= ~PA.eval_inv(code, names, inv_map, rr)
                    flag[j] = viol.mean() >= 0.2
                gens.append(flag); kept_n.append(len(kept)); parsed_n.append(len(good)); bad_n.append(len(bad))
            if not gens:
                continue
            preds[("I", lv)] = np.array(gens)
            extra[("I", lv)] = dict(calls=len(gens), parsed_mean=r1(np.mean(parsed_n)), kept_mean=r1(np.mean(kept_n)), rejected_mean=r1(np.mean(bad_n)))
        med = {s: float(np.median(ref[s])) for s in sig}
        mad = {s: float(np.median(np.abs(ref[s] - med[s]))) * 1.4826 + 1e-9 for s in sig}
        sc = lambda st: max(abs(st[s]["mean"] - med[s]) / mad[s] for s in sig)
        thr = float(np.percentile([sc(st) for st in meta[ds]["refw"]], 99))
        zs = np.array([[sc(w["stats"]) > thr for w in meta[ds]["windows"]]])
        preds[("zscore", "-")] = zs
        extra[("zscore", "-")] = dict(note="P1 method, recomputed")
        bt_idx = list(PB.Boot(lab.tolist(), cl).samples())

        def stat(pm, idx=None):
            idx = np.arange(len(lab)) if idx is None else idx
            return np.array([PA.wmetrics(g[idx], lab[idx], att[idx]) for g in pm]).mean(0)
        for (pl, lv), pm in preds.items():
            base = stat(pm)
            bs = np.array([stat(pm, i)[[0, 4]] for i in bt_idx])
            rows.append(dict(ds=ds, pipeline=pl, level=lv, contrast="", n_windows=nW, n_attack_windows=int(lab.sum()), F1_window=r1(base[0]),
                             lo=r1(np.percentile(bs[:, 0], 2.5)), hi=r1(np.percentile(bs[:, 0], 97.5)), P=r1(base[1]), R=r1(base[2]),
                             F1_event=r1(base[4]), ev_lo=r1(np.percentile(bs[:, 1], 2.5)), ev_hi=r1(np.percentile(bs[:, 1], 97.5)),
                             naming_strict_opus_pct=naming.get((ds, lv), np.nan), **extra[(pl, lv)]))
        for pl in ["W", "I"]:
            for a, b in DIFFS:
                ka = (pl, a); kb = ("zscore", "-") if b == "zscore" else (pl, b)
                if ka not in preds or kb not in preds:
                    continue
                pa, pb = preds[ka], preds[kb]
                d = stat(pa) - stat(pb)
                bs = np.array([(stat(pa, i) - stat(pb, i))[[0, 4]] for i in bt_idx])
                rows.append(dict(ds=ds, pipeline=pl, level=f"{a}-{b}".replace("zscore", "z-score"), contrast="paired diff", n_windows=nW,
                                 n_attack_windows=int(lab.sum()), F1_window=r1(d[0]), lo=r1(np.percentile(bs[:, 0], 2.5)), hi=r1(np.percentile(bs[:, 0], 97.5)),
                                 F1_event=r1(d[4]), ev_lo=r1(np.percentile(bs[:, 1], 2.5)), ev_hi=r1(np.percentile(bs[:, 1], 97.5))))
    E = pd.DataFrame(rows)
    E.to_csv(os.path.join(OUT, "h3h4_pipelines.csv"), index=False)
    return E


# ------------------------------------------------------------ hypotheses (seen sets: description, not a test)
def hypotheses(O, I, E, P):
    rows = []
    get = lambda df, **kw: df.loc[np.logical_and.reduce([df[k] == v for k, v in kw.items()])]
    h1 = {}
    for ds in DSS:
        for blk in ["H1a", "H1b"]:
            g = get(O, block=blk, ds=ds, variant="all")
            g = g[g.model.isin(["Opus", "Sonnet"])]
            ok = list(g[g.passes == "yes"].model)
            h1[(ds, blk)] = bool(ok)
            rows.append(dict(ds=ds, hypothesis=blk, verdict="met" if ok else "not met", by=", ".join(ok),
                             numbers="; ".join(f"{r.model} F1 {r.F1_mean:g}" + (f", invented names {r.fake_fab_pct:g} % (hi {r.fake_fab_hi:g})" if blk == "H1a" else
                                                                                  f" vs null p99 {r.null_p99:g}") for r in g.itertuples())))
        h1[ds] = h1[(ds, "H1a")] or h1[(ds, "H1b")]
        rows.append(dict(ds=ds, hypothesis="H1 (H1a or H1b)", verdict="met" if h1[ds] else "not met", by="", numbers=""))
        # H2
        ok, lowest = [], {}
        for m in ["Opus", "Sonnet"]:
            for lv in ["L1", "L2", "L2*", "L3", "L4"]:
                i = get(I, ds=ds, level=lv, model=m, context="all")
                e = get(E, ds=ds, level=lv, model=m)
                if not len(i) or not len(e):
                    continue
                i, e = i.iloc[0], e.iloc[0]
                hit = (i.strict_pct >= 50 and i.strict_lo > 20) or e.F1_mean >= 30
                if hit:
                    lowest[m] = lv
                if lv == "L2" and hit:
                    ok.append(f"{m} (L2: named {i.strict_pct:g} % [lo {i.strict_lo:g}], F1 {e.F1_mean:g})")
        rows.append(dict(ds=ds, hypothesis="H2", verdict="met" if ok else "not met", by="; ".join(ok),
                         numbers="last level still met: " + ", ".join(f"{m} {lv}" for m, lv in lowest.items())))
        # H3 (W claim if the set passes H1; I predicted no effect) and H4 (set not passing H1)
        for pl in ["W", "I"]:
            for a in ["L0-L1", "L0-L4"]:
                r = get(P, ds=ds, pipeline=pl, level=a)
                if not len(r):
                    continue
                r = r.iloc[0]
                if pl == "W" and a == "L0-L1":
                    v = ("claim" if (h1[ds] and r.F1_window >= 8 and r.lo > 0) else ("set does not meet H1: not applied" if not h1[ds] else "no claim"))
                elif pl == "I" and a == "L0-L1":
                    v = "as predicted (no effect)" if (abs(r.F1_window) < 3 or (r.lo <= 0 <= r.hi)) else "contrary to prediction"
                else:
                    v = "reported"
                rows.append(dict(ds=ds, hypothesis=f"H3 {pl} {a}", verdict=v, by="", numbers=f"{r.F1_window:g} [{r.lo:g}; {r.hi:g}]"))
            r = get(P, ds=ds, pipeline=pl, level="L2-L3")
            if len(r):
                r = r.iloc[0]
                v = ("set meets H1: not applied" if h1[ds] else ("claim" if (r.F1_window >= 3 and r.lo > 0) else "no claim"))
                rows.append(dict(ds=ds, hypothesis=f"H4 {pl} L2-L3", verdict=v, by="", numbers=f"{r.F1_window:g} [{r.lo:g}; {r.hi:g}]"))
    H = pd.DataFrame(rows)
    H.to_csv(os.path.join(OUT, "hypotheses_seen.csv"), index=False)
    return H


# ------------------------------------------------------------ comparison with P1 / P1b (other days)
def compare(O, I, E, P):
    rows = []
    try:
        R = pd.read_csv(os.path.join(P1BOUT, "recall_name_only.csv"))
        for r in R[R.variant == "all"].itertuples():
            g = O[(O.block == "H1a") & (O.ds == r.ds) & (O.model == r.model) & (O.variant == "all")]
            if len(g):
                rows.append(dict(measure="H1a F1 name-only", ds=r.ds, model=r.model, level="-", P2a=g.iloc[0].F1_mean, earlier=r.F1_mean, earlier_src="P1b 07-12"))
        for src, f in [("P1 06-12", os.path.join(P1OUT, "identity.csv")), ("P1b 07-12", os.path.join(P1BOUT, "identity_v2.csv"))]:
            X = pd.read_csv(f)
            if "context" in X:
                X = X[X.context == "all"]
            for r in X.itertuples():
                g = I[(I.ds == r.ds) & (I.model == r.model) & (I.level == r.level) & (I.context == "all")]
                if len(g):
                    rows.append(dict(measure="H2 identity strict %", ds=r.ds, model=r.model, level=r.level, P2a=g.iloc[0].strict_pct, earlier=r.strict_pct, earlier_src=src))
        X = pd.read_csv(os.path.join(P1OUT, "e2_event.csv"))
        for r in X.itertuples():
            g = E[(E.ds == "BATADAL") & (E.model == r.model) & (E.level == r.level)]
            if len(g):
                rows.append(dict(measure="H2 enum F1", ds="BATADAL", model=r.model, level=r.level, P2a=g.iloc[0].F1_mean, earlier=r.F1_mean, earlier_src="P1 06-12"))
        X = pd.read_csv(os.path.join(P1BOUT, "e2_event_v2.csv"))
        for r in X.itertuples():
            g = E[(E.ds == r.ds) & (E.model == r.model) & (E.level == r.level)]
            if len(g):
                rows.append(dict(measure="H2 enum F1", ds=r.ds, model=r.model, level=r.level, P2a=g.iloc[0].F1_mean, earlier=r.F1_mean, earlier_src="P1b 07-12"))
        X = pd.read_csv(os.path.join(P1OUT, "e4_pilot.csv"))
        X = pd.concat([X.assign(src="P1 06-12"), pd.read_csv(os.path.join(P1BOUT, "e4_w_v2.csv")).assign(src="P1b 07-12")], ignore_index=True)
        for r in X.itertuples():
            lv = r.level if r.level not in ("L2*",) else None
            if lv is None:
                continue
            g = P[(P.ds == r.ds) & (P.pipeline == r.pipeline) & (P.level == lv)]
            if len(g) and r.src.startswith("P1b") and lv in ("L0", "L1", "L2", "L3"):
                continue  # P1b copied these from the P1 log
            if len(g):
                rows.append(dict(measure=f"{r.pipeline} F1 window", ds=r.ds, model="Opus", level=lv, P2a=g.iloc[0].F1_window, earlier=r.F1_window, earlier_src=r.src))
    except FileNotFoundError as ex:
        print("compare: missing", ex)
    Cm = pd.DataFrame(rows)
    if len(Cm):
        Cm["diff"] = (Cm.P2a - Cm.earlier).round(1)
    Cm.to_csv(os.path.join(OUT, "compare_p1_p1b.csv"), index=False)
    return Cm


# ------------------------------------------------------------ usage
def usage():
    rows, days = [], []
    for f in sorted(glob.glob(os.path.join(CALLS, "*__claude-*.jsonl"))):
        part_ds, m = os.path.basename(f)[:-6].split("__")
        L = [json.loads(l) for l in open(f, encoding="utf-8")]
        Lc = [x for x in L if not x.get("limit")]
        rows.append(dict(block=part_ds, model=SHORT[m], calls=len(L), limit_hits=len(L) - len(Lc), ok=sum(x["ok"] for x in Lc),
                         served_ok=sum(x["model_served"] == m for x in Lc),
                         turn_or_tool_flags=sum(1 for x in Lc if x["tool_flags"]["num_turns"] not in (None, 1) or x["tool_flags"]["web_search"]
                                                or x["tool_flags"]["web_fetch"] or x["tool_flags"]["permission_denials"]),
                         cost_field_usd_not_billed=round(sum((x.get("raw") or {}).get("total_cost_usd") or 0 for x in Lc), 2)))
        days += [dict(date=x["time"][:10], t=pd.Timestamp(x["time"][:19])) for x in L]
    U = pd.DataFrame(rows)
    U.to_csv(os.path.join(OUT, "p2a_usage.csv"), index=False)
    Dd = pd.DataFrame(days)
    if len(Dd):
        Dd = Dd.groupby("date").agg(calls=("t", "size"), first=("t", "min"), last=("t", "max")).reset_index()
        Dd["wall_h"] = ((Dd["last"] - Dd["first"]).dt.total_seconds() / 3600).round(2)
        Dd = Dd.drop(columns=["first", "last"])
    Dd.to_csv(os.path.join(OUT, "p2a_usage_by_day.csv"), index=False)
    return U, Dd


def local_det():
    """determinism check of the local models: repeated calls (det=True) vs the first answer."""
    rows = []
    for m in LOCAL:
        same, n = 0, 0
        for f in glob.glob(os.path.join(CALLS, f"*__ollama-{m.replace(':', '_')}.jsonl")):
            first = {}
            for x in map(json.loads, open(f, encoding="utf-8")):
                if not x.get("det"):
                    first.setdefault(x["key"], x.get("response_text"))
            for x in map(json.loads, open(f, encoding="utf-8")):
                if x.get("det"):
                    n += 1; same += x.get("response_text") == first.get(x["key"])
        rows.append(dict(model=m, repeated_calls=n, identical_pct=r1(100 * same / n) if n else np.nan))
    Dt = pd.DataFrame(rows)
    Dt.to_csv(os.path.join(OUT, "local_determinism.csv"), index=False)
    return Dt


if __name__ == "__main__":
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 400)
    O, FO, NU = h1(); print(O[O.variant == "all"].to_string()); print(FO.to_string()); print(NU)
    I = identity(); print(I.to_string())
    E = enum(); print(E.to_string())
    print(quiz().to_string())
    print(k2().to_string())
    naming = {(r.ds, r.level): r.strict_pct for r in I[(I.model == "Opus") & (I.context == "all")].itertuples()}
    P = pipelines(naming); print(P.to_string())
    print(hypotheses(O, I, E, P).to_string())
    print(compare(O, I, E, P).to_string())
    U, Dd = usage(); print(U.to_string()); print(Dd.to_string())
    print(local_det().to_string())
