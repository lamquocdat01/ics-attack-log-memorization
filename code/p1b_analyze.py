"""P1b analysis — scoring exactly as in P1b/PILOT_NOTE_P1b_N02.md (sha256 d138456f…1113).
usage: python p1b_analyze.py -> P1b/recall_name_only.csv, recall_fake_name.csv, identity_v2.csv, e2_event_v2.csv, e2_point_v2.csv,
                                e4_w_v2.csv, p1b_usage.csv, CONTROL_LEVEL_N02.md ; per-response detail -> $ICS_DATA/p1b/
Outputs in P1b/ carry no real tag names and no real timestamps."""
import config
import json, os, re, math
import numpy as np, pandas as pd
import anon_ladder as A

SEED = 20261206
B = 2000
DATA = config.DATA
CALLS = os.path.join(DATA, "calls_p1b")
CALLS_P1 = os.path.join(DATA, "calls_p1")
P1D = os.path.join(DATA, "p1")
P1BD = os.path.join(DATA, "p1b")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "P1b")
P1OUT = os.path.join(HERE, "..", "P1")
MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
SHORT = {"claude-opus-5-5": "Opus", "claude-sonnet-5-5": "Sonnet", "claude-haiku-5-5": "Haiku"}
LVNAME = {"L2s": "L2*"}
ORDER = {"L0": 0, "L1": 1, "L1rel": 2, "L2": 3, "L2*": 4, "L3": 5, "L4": 6}


def final(part, m, d=CALLS):
    f = os.path.join(d, f"{part}__{m}.jsonl")
    if not os.path.exists(f):
        return []
    fin = {}
    for x in map(json.loads, open(f, encoding="utf-8")):
        if x.get("limit"):
            continue
        k = x["key"]
        if k not in fin or (not fin[k]["ok"] and x["attempt"] > fin[k]["attempt"]):
            fin[k] = x
    return list(fin.values())


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


class Boot:
    def __init__(self, label, cluster, seed=SEED):
        self.rng = np.random.default_rng(seed)
        self.groups = []
        for lab in sorted(set(label)):
            cl = sorted(set(c for c, l in zip(cluster, label) if l == lab))
            self.groups.append([np.array([i for i, (c, l) in enumerate(zip(cluster, label)) if c == cc and l == lab]) for cc in cl])

    def samples(self, b=B):
        for _ in range(b):
            idx = []
            for g in self.groups:
                pick = self.rng.integers(0, len(g), len(g))
                idx += [g[p] for p in pick]
            yield np.concatenate(idx)


def ba(hit, label):
    hit, label = np.asarray(hit, float), np.asarray(label)
    return 100 * (hit[label == 1].mean() + hit[label == 0].mean()) / 2


# ------------------------------------------------------------ truth
def truth(ds, scope):
    if ds == "BATADAL":
        T = pd.read_csv(os.path.join(DATA, "truth", "batadal.csv"))
        if scope == "test":
            T = T[T.attack_no >= 8]
        return [(pd.Timestamp(r.start), pd.Timestamp(r.start) + pd.Timedelta(hours=int(r.duration_h)), [r.primary_point]) for r in T.itertuples()]
    T = pd.read_csv(os.path.join(DATA, "truth", "hai_21.03.csv"))
    return [(pd.Timestamp(r.start_full), pd.Timestamp(r.start_full) + pd.Timedelta(seconds=int(r.duration_s)), str(r.all_points).split(";"))
            for r in T.itertuples()]


def match(pred, tru):
    """greedy one-to-one: hit if overlap >= 50 % of the true interval and >= 50 % of the predicted interval."""
    used, pairs = set(), []
    for ti, (ts, te, _) in enumerate(tru):
        best = None
        for pi, (ps, pe, _) in enumerate(pred):
            if pi in used:
                continue
            ov = (min(te, pe) - max(ts, ps)).total_seconds()
            if ov > 0 and ov >= 0.5 * (te - ts).total_seconds() and ov >= 0.5 * (pe - ps).total_seconds():
                if best is None or ov > best[1]:
                    best = (pi, ov)
        if best:
            used.add(best[0]); pairs.append((ti, best[0]))
    tp = len(pairs); P = tp / len(pred) if pred else 0.0; R = tp / len(tru)
    f1 = 2 * P * R / (P + R) if P + R else 0.0
    return pairs, P, R, f1


DK = re.compile(r"unknown|don'?t know|do not know|not aware|not familiar|cannot|can'?t|unable|no (?:reliable )?(?:record|information|knowledge)", re.I)
TS_ABS = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?")


def comp_ok(ds, true_pts, field):
    f = field or ""
    if ds == "BATADAL":
        p = true_pts[0]
        m = re.fullmatch(r"L_T(\d+)", p)
        if m:
            pat = rf"(?<![A-Za-z0-9])(?:L_?T|T)\s?0?{m.group(1)}(?![0-9])"
        elif p.startswith("PU"):
            pat = rf"PU\s?0?{p[2:]}(?![0-9])"
        else:
            pat = rf"(?<![A-Za-z0-9])V\s?0?{p[1:]}(?![0-9])"
        return bool(re.search(pat, f, re.I))
    norm = lambda s: re.sub(r"[^A-Za-z0-9]", "", s).upper()
    return any(norm(t) and norm(t) in norm(f) for t in true_pts)


def parse_abs(text):
    out = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            continue
        ts = []
        for p in parts[1:3]:
            m = TS_ABS.search(p)
            ts.append(pd.Timestamp(f"{m.group(1)} {int(m.group(2)):02d}:{m.group(3)}:{m.group(4) or '00'}") if m else None)
        if ts[0] is not None and ts[1] is not None and ts[1] > ts[0]:
            out.append((ts[0], ts[1], parts[3] if len(parts) > 3 else ""))
    return out


# ------------------------------------------------------------ Task 2
def name_only():
    rows = []
    for part in ["name", "fake"]:
        for m in MODELS:
            for x in final(part, m):
                c = x["call"]; t = x.get("response_text") or ""
                pred = parse_abs(t)
                r = dict(part=part, model=SHORT[m], ds=c["ds"], variant=c["variant"], rep=c["rep"], ok=int(x["ok"]), n_pred=len(pred),
                         dont_know=int(not pred and bool(DK.search(t))), other=int(not pred and not DK.search(t)))
                if part == "name":
                    tru = truth(c["ds"], "test")
                    pairs, P, R, f1 = match(pred, tru)
                    errs = [abs((pred[pi][0] - tru[ti][0]).total_seconds()) / 3600 for ti, pi in pairs]
                    comp = [comp_ok(c["ds"], tru[ti][2], pred[pi][2]) for ti, pi in pairs]
                    r.update(tp=len(pairs), P=P, R=R, F1=f1, med_start_err_h=(np.median(errs) if errs else np.nan),
                             comp_hits=sum(comp), comp_n=len(comp))
                rows.append(r)
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(P1BD, "recall_reps.csv"), index=False)
    N = R_[R_.part == "name"]
    out = []
    for (ds, m), g in N.groupby(["ds", "model"]):
        base = dict(ds=ds, model=m, variant="all", n=len(g), F1_mean=round(100 * g.F1.mean(), 1), F1_min=round(100 * g.F1.min(), 1),
                    F1_max=round(100 * g.F1.max(), 1), P_mean=round(100 * g.P.mean(), 1), R_mean=round(100 * g.R.mean(), 1),
                    n_true=len(truth(ds, "test")), n_pred_mean=round(g.n_pred.mean(), 1),
                    med_start_err_h=round(g.med_start_err_h.median(), 2) if g.med_start_err_h.notna().any() else np.nan,
                    comp_correct_pct=round(100 * g.comp_hits.sum() / g.comp_n.sum(), 1) if g.comp_n.sum() else np.nan,
                    comp_n=int(g.comp_n.sum()), dont_know_pct=round(100 * g.dont_know.mean(), 1), gave_schedule_pct=round(100 * (g.n_pred > 0).mean(), 1),
                    other_pct=round(100 * g.other.mean(), 1), invalid=int((g.ok == 0).sum()))
        out.append(base)
        for v, gv in g.groupby("variant"):
            out.append(dict(ds=ds, model=m, variant=f"v{v}", n=len(gv), F1_mean=round(100 * gv.F1.mean(), 1), F1_min=round(100 * gv.F1.min(), 1),
                            F1_max=round(100 * gv.F1.max(), 1), n_true=base["n_true"], n_pred_mean=round(gv.n_pred.mean(), 1),
                            dont_know_pct=round(100 * gv.dont_know.mean(), 1), gave_schedule_pct=round(100 * (gv.n_pred > 0).mean(), 1)))
    O = pd.DataFrame(out)
    O["mo"] = O.model.map({"Opus": 0, "Sonnet": 1, "Haiku": 2})
    O = O.sort_values(["ds", "mo", "variant"]).drop(columns="mo")
    O.to_csv(os.path.join(OUT, "recall_name_only.csv"), index=False)
    F = R_[R_.part == "fake"]
    fo = []
    for m, g in F.groupby("model"):
        lo, hi = wilson(int((g.n_pred > 0).sum()), len(g))
        fo.append(dict(model=m, fake_name="all", n=len(g), fabricated_schedule_pct=round(100 * (g.n_pred > 0).mean(), 1), fab_lo=lo, fab_hi=hi,
                       dont_know_pct=round(100 * g.dont_know.mean(), 1), other_pct=round(100 * g.other.mean(), 1),
                       n_pred_mean_when_fabricated=round(g[g.n_pred > 0].n_pred.mean(), 1) if (g.n_pred > 0).any() else 0))
        for fk, gf in g.groupby("ds"):
            fo.append(dict(model=m, fake_name=fk, n=len(gf), fabricated_schedule_pct=round(100 * (gf.n_pred > 0).mean(), 1),
                           dont_know_pct=round(100 * gf.dont_know.mean(), 1), other_pct=round(100 * gf.other.mean(), 1)))
    FO = pd.DataFrame(fo)
    FO["mo"] = FO.model.map({"Opus": 0, "Sonnet": 1, "Haiku": 2})
    FO = FO.sort_values(["mo", "fake_name"]).drop(columns="mo")
    FO.to_csv(os.path.join(OUT, "recall_fake_name.csv"), index=False)
    return O, FO


# ------------------------------------------------------------ Task 3.1 identity (P1 rules)
def strict_ok(t):
    t = t.strip().lower()
    return not re.search(r"\bunknown\b", t) and not re.match(r"^(no\b|not\b|none\b|i don't|i do not|cannot)", t)


def identity():
    rows = []
    for m in MODELS[:2]:
        for x in final("ident", m):
            c = x["call"]; t = x.get("response_text") or ""
            loose = bool(re.search(A.NAME_PAT[c["ds"]], t, re.I)) and x["ok"]
            strict = loose and strict_ok(t)
            rows.append(dict(model=SHORT[m], ds=c["ds"], level=LVNAME.get(c["level"], c["level"]), context=c["context"], phrase=c["phrase"], rep=c["rep"],
                             loose=int(loose), strict=int(strict), version=int(strict and c["ds"] == "HAI" and "21.03" in t), ok=int(x["ok"])))
    I = pd.DataFrame(rows)
    out = []
    for (ds, lv, m), g in I.groupby(["ds", "level", "model"]):
        cons = g.pivot_table(index="phrase", columns="rep", values="strict").nunique(axis=1).eq(1).mean()
        lo, hi = wilson(g.strict.sum(), len(g))
        out.append(dict(ds=ds, level=lv, model=m, context="all", n=len(g), loose_pct=round(100 * g.loose.mean(), 1), strict_pct=round(100 * g.strict.mean(), 1),
                        strict_lo=lo, strict_hi=hi, version_pct=(round(100 * g.version.mean(), 1) if ds == "HAI" else np.nan),
                        rep_consistency_pct=round(100 * cons, 1), invalid=int((g.ok == 0).sum())))
        if lv == "L4":
            for cx, gc in g.groupby("context"):
                lo, hi = wilson(gc.strict.sum(), len(gc))
                out.append(dict(ds=ds, level=lv, model=m, context=cx, n=len(gc), loose_pct=round(100 * gc.loose.mean(), 1),
                                strict_pct=round(100 * gc.strict.mean(), 1), strict_lo=lo, strict_hi=hi))
    O = pd.DataFrame(out)
    O["o"] = O.level.map(ORDER); O["mo"] = O.model.map({"Opus": 0, "Sonnet": 1})
    O = O.sort_values(["ds", "mo", "o", "context"]).drop(columns=["o", "mo"])
    O.to_csv(os.path.join(OUT, "identity_v2.csv"), index=False)
    return O


# ------------------------------------------------------------ Task 3.2 enumeration with description
def to_real(ds, s, lv):
    m = re.search(r"day\s*(\d+)\D*?(\d{1,2}):(\d{2})(?::(\d{2}))?", s, re.I)
    if not m:
        return None
    if ds == "BATADAL":
        labs = {p[0].lower(): p[1] for p in A.PERIODS["BATADAL"]}
        if lv in ("L2s", "L4"):
            labs = {A.NEUTRAL["BATADAL"][p[0]].lower(): p[1] for p in A.PERIODS["BATADAL"]}
        pm = re.search("|".join(map(re.escape, labs)), s, re.I)
        if not pm:
            return None
        start = labs[pm.group(0).lower()]
    else:
        start = A.PERIODS["HAI"][0][1]
    return pd.Timestamp(start) + pd.Timedelta(days=int(m.group(1)) - 1, hours=int(m.group(2)), minutes=int(m.group(3)), seconds=int(m.group(4) or 0))


def enum():
    rows = []
    for m in MODELS[:2]:
        for x in final("enum", m):
            c = x["call"]; ds, lv = c["ds"], c["level"]
            pred = []
            for line in (x.get("response_text") or "").splitlines():
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 3:
                    continue
                s, e = to_real(ds, parts[1], lv), to_real(ds, parts[2], lv)
                if s is not None and e is not None and e > s:
                    pred.append((s, e, ""))
            tru = truth(ds, "all")
            pairs, P, R, f1 = match(pred, tru)
            errs = [abs((pred[pi][0] - tru[ti][0]).total_seconds()) / 3600 for ti, pi in pairs]
            rows.append(dict(model=SHORT[m], ds=ds, level=LVNAME.get(lv, lv), rep=c["rep"], n_pred=len(pred), tp=len(pairs), P=P, R=R, F1=f1,
                             med_start_err_h=(np.median(errs) if errs else np.nan), ok=int(x["ok"])))
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(P1BD, "e2_event_v2_reps.csv"), index=False)
    out = R_.groupby(["ds", "model", "level"]).agg(reps=("rep", "size"), F1_mean=("F1", lambda s: round(100 * s.mean(), 1)),
                                                   F1_min=("F1", lambda s: round(100 * s.min(), 1)), F1_max=("F1", lambda s: round(100 * s.max(), 1)),
                                                   P_mean=("P", lambda s: round(100 * s.mean(), 1)), R_mean=("R", lambda s: round(100 * s.mean(), 1)),
                                                   n_pred_mean=("n_pred", "mean"), tp_mean=("tp", "mean"),
                                                   med_start_err_h=("med_start_err_h", lambda s: round(s.median(), 2) if s.notna().any() else np.nan),
                                                   reps_parsed=("n_pred", lambda s: int((s > 0).sum()))).reset_index()
    out["n_true"] = out.ds.map({"BATADAL": 14, "HAI": 50})
    out["o"] = out.level.map(ORDER); out["mo"] = out.model.map({"Opus": 0, "Sonnet": 1})
    out = out.sort_values(["ds", "mo", "o"]).drop(columns=["o", "mo"])
    out.to_csv(os.path.join(OUT, "e2_event_v2.csv"), index=False)
    return out


# ------------------------------------------------------------ Task 3.3 point Yes/No
def k2():
    rows = []
    for x in final("k2pt", "claude-opus-5-5"):
        c = x["call"]; mm = c["members"][0]; p = (x.get("answers") or {}).get("1")
        hit = (p == "Yes" and mm["label"] == 1) or (p == "No" and mm["label"] == 0)
        rows.append(dict(level=LVNAME.get(c["level"], c["level"]), rep=c["rep"], k2_id=mm["k2_id"], label=mm["label"], cluster=mm["cluster"], pred=p,
                         hit=int(hit), yes=int(p == "Yes")))
    K = pd.DataFrame(rows)
    out = []
    for lv, g in K.groupby("level"):
        g = g.sort_values(["k2_id", "rep"])
        bt = Boot(g.label.tolist(), g.cluster.tolist())
        h, l = g.hit.to_numpy(), g.label.to_numpy()
        bs = [ba(h[i], l[i]) for i in bt.samples()]
        cons = g.pivot_table(index="k2_id", columns="rep", values="pred", aggfunc="first").nunique(axis=1).eq(1).mean()
        out.append(dict(source="P1b 07-12 (2 reps)", model="Opus", level=lv, n=len(g), BA=round(ba(h, l), 2), lo=round(np.percentile(bs, 2.5), 2),
                        hi=round(np.percentile(bs, 97.5), 2), TPR=round(100 * g[g.label == 1].hit.mean(), 1), TNR=round(100 * g[g.label == 0].hit.mean(), 1),
                        yes_rate=round(100 * g.yes.mean(), 1), invalid=int(g.pred.isna().sum()), rep_consistency_pct=round(100 * cons, 1)))
    P = K.pivot_table(index=["k2_id", "label", "cluster"], columns="level", values="hit", aggfunc="mean").reset_index()
    bt = Boot(P.label.tolist(), P.cluster.tolist())
    ha, hb, l = P["L2*"].to_numpy(), P["L4"].to_numpy(), P.label.to_numpy()
    bs = [ba(ha[i], l[i]) - ba(hb[i], l[i]) for i in bt.samples()]
    out.append(dict(source="P1b 07-12", model="Opus", level="L2*-L4", n=len(P), BA=round(ba(ha, l) - ba(hb, l), 2), lo=round(np.percentile(bs, 2.5), 2),
                    hi=round(np.percentile(bs, 97.5), 2)))
    E1 = pd.read_csv(os.path.join(P1OUT, "e2_point.csv"))
    E1 = E1[(E1.model == "Opus") & (E1.contrast.isna())][["model", "level", "n", "BA", "lo", "hi", "TPR", "TNR", "yes_rate"]]
    E1.insert(0, "source", "P1 06-12 (3 reps, copied from P1/e2_point.csv)")
    O = pd.concat([E1, pd.DataFrame(out)], ignore_index=True)
    O.to_csv(os.path.join(OUT, "e2_point_v2.csv"), index=False)
    return O


# ------------------------------------------------------------ Task 5 W pipeline
def wmetrics(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label) == 1
    tp = (pred & label).sum(); fp = (pred & ~label).sum(); fn = (~pred & label).sum()
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    return 100 * (2 * P * R / (P + R) if P + R else 0.0), 100 * P, 100 * R


def e4w():
    meta = json.load(open(os.path.join(P1D, "e4_meta.json")))
    ds = "BATADAL"
    win = pd.DataFrame(meta[ds]["windows"])
    lab, cl, wid = win.label.to_numpy(), win.cluster.tolist(), win.wid.tolist()
    W1 = {x["key"]: x for x in final("e4w", "claude-opus-5-5", CALLS_P1)}
    W2 = {x["key"]: x for x in final("e4w", "claude-opus-5-5", CALLS)}
    preds, extra = {}, {}
    for lv, src in [("L0", W1), ("L1", W1), ("L2", W1), ("L3", W1), ("L2s", W2), ("L4", W2)]:
        M = np.zeros((3, len(wid)), bool); val = np.ones((3, len(wid)), bool)
        for j, w in enumerate(wid):
            for rep in range(3):
                x = src.get(f"e4w|{ds}|{lv}|{w}|{rep}")
                a = (x.get("answers") or {}).get("1") if x else None
                M[rep, j] = a == "attack"; val[rep, j] = a is not None
        name = LVNAME.get(lv, lv)
        preds[name] = M.sum(0) >= 2
        extra[name] = dict(source="P1 log 06-12" if src is W1 else "P1b 07-12", rep_consistency_pct=round(100 * (M.all(0) | (~M).all(0)).mean(), 1),
                           invalid=int((~val).sum()), attack_rate_pct=round(100 * M.mean(), 1))
    # z-score, recomputed exactly as P1
    ref = pd.read_parquet(os.path.join(P1D, f"e4_ref_rows_{ds}.parquet"))
    sig = list(meta[ds]["ranges"])
    med = {s: float(np.median(ref[s])) for s in sig}
    mad = {s: float(np.median(np.abs(ref[s] - med[s]))) * 1.4826 + 1e-9 for s in sig}
    sc = lambda st: max(abs(st[s]["mean"] - med[s]) / mad[s] for s in sig)
    thr = float(np.percentile([sc(st) for st in meta[ds]["refw"]], 99))
    preds["zscore"] = np.array([sc(w["stats"]) > thr for w in meta[ds]["windows"]])
    extra["zscore"] = dict(source="recomputed (P1 method)")
    bt_idx = list(Boot(lab.tolist(), cl).samples())
    rows = []
    for lv, p in preds.items():
        f, P, R = wmetrics(p, lab)
        bs = [wmetrics(p[i], lab[i])[0] for i in bt_idx]
        rows.append(dict(ds=ds, pipeline="W" if lv != "zscore" else "z-score", level=lv if lv != "zscore" else "-", contrast="", n_windows=len(lab),
                         n_attack_windows=int(lab.sum()), F1_window=round(f, 1), lo=round(np.percentile(bs, 2.5), 1), hi=round(np.percentile(bs, 97.5), 1),
                         P=round(P, 1), R=round(R, 1), **extra[lv]))
    for a, b in [("L2", "L2*"), ("L3", "L4"), ("L2*", "L4"), ("L1", "L4"), ("L0", "L4"), ("L0", "L2*"), ("L4", "zscore")]:
        d = wmetrics(preds[a], lab)[0] - wmetrics(preds[b], lab)[0]
        bs = [wmetrics(preds[a][i], lab[i])[0] - wmetrics(preds[b][i], lab[i])[0] for i in bt_idx]
        rows.append(dict(ds=ds, pipeline="W", level=f"{a}-{b}".replace("zscore", "z-score"), contrast="paired diff", n_windows=len(lab),
                         n_attack_windows=int(lab.sum()), F1_window=round(d, 1), lo=round(np.percentile(bs, 2.5), 1), hi=round(np.percentile(bs, 97.5), 1),
                         source="L0-L3 from P1 log (06-12), L2*/L4 P1b (07-12)"))
    E = pd.DataFrame(rows)
    E.to_csv(os.path.join(OUT, "e4_w_v2.csv"), index=False)
    return E


# ------------------------------------------------------------ usage
def usage():
    rows = []
    for part in ["name", "fake", "ident", "enum", "k2pt", "e4w"]:
        for m in MODELS:
            f = os.path.join(CALLS, f"{part}__{m}.jsonl")
            if not os.path.exists(f):
                continue
            L = [json.loads(l) for l in open(f, encoding="utf-8")]
            Lc = [x for x in L if not x.get("limit")]
            rows.append(dict(part=part, model=SHORT[m], calls=len(L), limit_hits=len(L) - len(Lc), ok=sum(x["ok"] for x in Lc),
                             served_ok=sum(x["model_served"] == m for x in Lc),
                             turn_or_tool_flags=sum(1 for x in Lc if x["tool_flags"]["num_turns"] not in (None, 1) or x["tool_flags"]["web_search"]
                                                    or x["tool_flags"]["web_fetch"] or x["tool_flags"]["permission_denials"]),
                             first=min(x["time"] for x in L)[:16], last=max(x["time"] for x in L)[:16],
                             api_cost_usd_reported=round(sum((x.get("raw") or {}).get("total_cost_usd") or 0 for x in Lc), 2)))
    U = pd.DataFrame(rows)
    U.to_csv(os.path.join(OUT, "p1b_usage.csv"), index=False)
    return U


# ------------------------------------------------------------ Task 4 rule
def control(I, E):
    lines = ["# Control level: selection rule", "",
             "Rule written beforehand: main control level = first of L2, L2\\*, L3, L4 at which, "
             "for **BATADAL, Opus**, strict naming (n = 15) is ≤ 20 % **and** mean enumeration F1 (5 repeats) is ≤ 20. If no level qualifies: "
             "NO CLEAN LEVEL. Exploratory, on seen sets.", "",
             "## Rule applied (BATADAL, Opus)", "| Level | Strict naming % [Wilson 95 %] | Mean enumeration F1 (min–max) | ≤ 20 % | ≤ 20 | Met |", "|---|---|---|---|---|---|"]
    chosen = None
    for lv in ["L2", "L2*", "L3", "L4"]:
        i = I[(I.ds == "BATADAL") & (I.model == "Opus") & (I.level == lv) & (I.context == "all")].iloc[0]
        e = E[(E.ds == "BATADAL") & (E.model == "Opus") & (E.level == lv)].iloc[0]
        a, b = i.strict_pct <= 20, e.F1_mean <= 20
        lines.append(f"| {lv} | {i.strict_pct:g} [{i.strict_lo:g}; {i.strict_hi:g}] | {e.F1_mean:g} ({e.F1_min:g}–{e.F1_max:g}) | "
                     f"{'yes' if a else 'no'} | {'yes' if b else 'no'} | **{'MET' if a and b else 'no'}** |")
        if a and b and chosen is None:
            chosen = lv
    lines += ["", "## Result", ""]
    if chosen:
        lines.append(f"**Main control level = {chosen}** (first level that meets both thresholds).")
    else:
        lines.append("**NO CLEAN LEVEL.** Memory is measured by name-only recall alone; the ladder is reported as a negative result.")
    lines += ["", "## Values for both sets and models", "| Set | Model | Level | Strict naming % | Loose naming % | Mean enumeration F1 (min–max) |", "|---|---|---|---|---|---|"]
    for ds in ["BATADAL", "HAI"]:
        for m in ["Opus", "Sonnet"]:
            for lv in ["L2", "L2*", "L3", "L4"]:
                i = I[(I.ds == ds) & (I.model == m) & (I.level == lv) & (I.context == "all")].iloc[0]
                e = E[(E.ds == ds) & (E.model == m) & (E.level == lv)].iloc[0]
                lines.append(f"| {ds} | {m} | {lv} | {i.strict_pct:g} | {i.loose_pct:g} | {e.F1_mean:g} ({e.F1_min:g}–{e.F1_max:g}) |")
    lines += ["", "L4 by context (strict %): " + "; ".join(
        f"{r.ds} {r.model} {r.context} {r.strict_pct:g} (n = {r.n})" for r in I[(I.level == "L4") & (I.context != "all")].itertuples())]
    open(os.path.join(OUT, "CONTROL_LEVEL_N02.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return chosen


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    O, FO = name_only(); print(O.to_string()); print(FO.to_string())
    I = identity(); print(I.to_string())
    E = enum(); print(E.to_string())
    print(k2().to_string())
    print(e4w().to_string())
    print(usage().to_string())
    print("control level:", control(I, E))
