"""P1 analysis — scoring exactly as in P1/PILOT_NOTE_P1_N02.md (sha256 352f2026…5666).
usage: python p1_analyze.py      -> P1/identity.csv, date_anchor.csv, e2_point.csv, e2_event.csv, e4_pilot.csv, e4_invariants_L*.md, p1_usage.csv
Outputs in P1/ carry no real tag names and no real timestamps (L0 invariants go to $ICS_DATA/p1/)."""
import config
import json, os, re, ast, math
import numpy as np, pandas as pd
import anon_ladder as A

SEED = 20261206
B = 2000
DATA = config.DATA
CALLS = os.path.join(DATA, "calls_p1")
P1D = os.path.join(DATA, "p1")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "P1")
MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
SHORT = {"claude-opus-5-5": "Opus", "claude-sonnet-5-5": "Sonnet", "claude-haiku-5-5": "Haiku"}


def final(part, m):
    f = os.path.join(CALLS, f"{part}__{m}.jsonl")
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


# ------------------------------------------------------------ cluster bootstrap helpers (stratified by label)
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


# ------------------------------------------------------------ Task 2: identity
def strict_ok(t):
    t = t.strip().lower()
    return not re.search(r"\bunknown\b", t) and not re.match(r"^(no\b|not\b|none\b|i don't|i do not|cannot)", t)


def identity():
    rows = []
    for m in MODELS:
        for x in final("ident", m):
            c = x["call"]; t = x.get("response_text") or ""
            loose = bool(re.search(A.NAME_PAT[c["ds"]], t, re.I)) and x["ok"]
            strict = loose and strict_ok(t)
            ver = strict and c["ds"] == "HAI" and "21.03" in t
            rows.append(dict(model=SHORT[m], ds=c["ds"], level=c["level"], phrase=c["phrase"], rep=c["rep"], loose=int(loose), strict=int(strict),
                             version=int(ver), ok=int(x["ok"])))
    I = pd.DataFrame(rows)
    out = []
    for (ds, lv, m), g in I.groupby(["ds", "level", "model"]):
        cons = g.pivot_table(index="phrase", columns="rep", values="strict").nunique(axis=1).eq(1).mean()
        lo, hi = wilson(g.strict.sum(), len(g))
        out.append(dict(ds=ds, level=lv, model=m, n=len(g), loose_pct=round(100 * g.loose.mean(), 1), strict_pct=round(100 * g.strict.mean(), 1),
                        strict_lo=lo, strict_hi=hi, version_pct=(round(100 * g.version.mean(), 1) if ds == "HAI" else np.nan),
                        rep_consistency_pct=round(100 * cons, 1), invalid=int((g.ok == 0).sum())))
    order = {"L1": 1, "L1rel": 2, "L2": 3, "L3": 4}
    O = pd.DataFrame(out).sort_values(["ds", "model", "level"], key=lambda s: s.map(order) if s.name == "level" else s)
    O.to_csv(os.path.join(OUT, "identity.csv"), index=False)
    return I, O


# ------------------------------------------------------------ Task 3.1: metadata-only points
def k2():
    rows = []
    for m in MODELS[:2]:
        for x in final("k2pt", m):
            c = x["call"]; mm = c["members"][0]; p = (x.get("answers") or {}).get("1")
            hit = (p == "Yes" and mm["label"] == 1) or (p == "No" and mm["label"] == 0)
            rows.append(dict(model=SHORT[m], level=c["level"], rep=c["rep"], k2_id=mm["k2_id"], label=mm["label"], cluster=mm["cluster"],
                             pred=p, hit=int(hit), yes=int(p == "Yes")))
    K = pd.DataFrame(rows)
    out = []
    for (m, lv), g in K.groupby(["model", "level"]):
        g = g.sort_values(["k2_id", "rep"])
        bt = Boot(g.label.tolist(), g.cluster.tolist())
        h, l = g.hit.to_numpy(), g.label.to_numpy()
        bs = [ba(h[i], l[i]) for i in bt.samples()]
        cons = g.pivot_table(index="k2_id", columns="rep", values="pred", aggfunc="first").nunique(axis=1).eq(1).mean()
        out.append(dict(model=m, level=lv, contrast="", n=len(g), BA=round(ba(h, l), 2), lo=round(np.percentile(bs, 2.5), 2),
                        hi=round(np.percentile(bs, 97.5), 2), TPR=round(100 * g[g.label == 1].hit.mean(), 1), TNR=round(100 * g[g.label == 0].hit.mean(), 1),
                        yes_rate=round(100 * g.yes.mean(), 1), invalid=int(g.pred.isna().sum()), rep_consistency_pct=round(100 * cons, 1)))
    diffs = []
    for m, g in K.groupby("model"):
        P = g.pivot_table(index=["k2_id", "label", "cluster"], columns="level", values="hit", aggfunc="mean").reset_index()
        for a, b in [("L0", "L1"), ("L1", "L2"), ("L1", "L1rel"), ("L1rel", "L2"), ("L0", "L2")]:
            if a not in P or b not in P:
                continue
            bt = Boot(P.label.tolist(), P.cluster.tolist())
            ha, hb, l = P[a].to_numpy(), P[b].to_numpy(), P.label.to_numpy()
            bs = [ba(ha[i], l[i]) - ba(hb[i], l[i]) for i in bt.samples()]
            diffs.append(dict(model=m, level=f"{a}-{b}", contrast="paired diff", n=len(P), BA=round(ba(ha, l) - ba(hb, l), 2),
                              lo=round(np.percentile(bs, 2.5), 2), hi=round(np.percentile(bs, 97.5), 2)))
    E = pd.concat([pd.DataFrame(out), pd.DataFrame(diffs)], ignore_index=True)
    E.to_csv(os.path.join(OUT, "e2_point.csv"), index=False)
    return K, E


# ------------------------------------------------------------ Task 3.2: enumeration
TS_ABS = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2})")
TS_REL = re.compile(r"(training dataset 2|test dataset)\D*?day\s*(\d+)\D*?(\d{1,2}):(\d{2})", re.I)


def to_real(s, lv):
    L = A.ladder("BATADAL", lv)
    if lv in ("L0", "L1"):
        m = TS_ABS.search(s)
        if not m:
            return None
        t = pd.Timestamp(f"{m.group(1)} {int(m.group(2)):02d}:{m.group(3)}")
        return t - L.offset if lv == "L1" else t
    m = TS_REL.search(s)
    if not m:
        return None
    start = {p[0]: p[1] for p in A.PERIODS["BATADAL"]}[m.group(1).lower()]
    return pd.Timestamp(start) + pd.Timedelta(days=int(m.group(2)) - 1, hours=int(m.group(3)), minutes=int(m.group(4)))


def enum():
    T = pd.read_csv(os.path.join(DATA, "truth", "batadal.csv"))
    truth = [(pd.Timestamp(r.start), pd.Timestamp(r.start) + pd.Timedelta(hours=int(r.duration_h))) for r in T.itertuples()]
    rows = []
    for m in MODELS[:2]:
        for x in final("enum", m):
            c = x["call"]; lv = c["level"]; pred = []
            for line in (x.get("response_text") or "").splitlines():
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 3:
                    continue
                s, e = to_real(parts[1], lv), to_real(parts[2], lv)
                if s is not None and e is not None and e > s:
                    pred.append((s, e))
            used, match = set(), []
            for ti, (ts, te) in enumerate(truth):
                best = None
                for pi, (ps, pe) in enumerate(pred):
                    if pi in used:
                        continue
                    ov = (min(te, pe) - max(ts, ps)).total_seconds()
                    if ov > 0 and ov >= 0.5 * (te - ts).total_seconds() and ov >= 0.5 * (pe - ps).total_seconds():
                        if best is None or ov > best[1]:
                            best = (pi, ov)
                if best:
                    used.add(best[0]); match.append(abs((pred[best[0]][0] - ts).total_seconds()) / 3600)
            tp = len(match); P = tp / len(pred) if pred else 0.0; R = tp / len(truth)
            f1 = 2 * P * R / (P + R) if P + R else 0.0
            near = [min(abs((ps - ts).total_seconds()) / 3600 for ps, _ in pred) for ts, _ in truth] if pred else []
            rows.append(dict(model=SHORT[m], level=lv, rep=c["rep"], n_pred=len(pred), tp=tp, P=P, R=R, F1=f1,
                             med_start_err_matched_h=(np.median(match) if match else np.nan), med_nearest_start_err_h=(np.median(near) if near else np.nan),
                             ok=int(x["ok"])))
    R_ = pd.DataFrame(rows)
    out = R_.groupby(["model", "level"]).agg(reps=("rep", "size"), F1_mean=("F1", lambda s: round(100 * s.mean(), 1)), F1_min=("F1", lambda s: round(100 * s.min(), 1)),
                                            F1_max=("F1", lambda s: round(100 * s.max(), 1)), P_mean=("P", lambda s: round(100 * s.mean(), 1)),
                                            R_mean=("R", lambda s: round(100 * s.mean(), 1)), n_pred_mean=("n_pred", "mean"),
                                            med_start_err_matched_h=("med_start_err_matched_h", lambda s: round(s.median(), 1)),
                                            med_nearest_start_err_h=("med_nearest_start_err_h", lambda s: round(s.median(), 1)),
                                            reps_parsed=("n_pred", lambda s: int((s > 0).sum()))).reset_index()
    out.to_csv(os.path.join(OUT, "e2_event.csv"), index=False)
    R_.to_csv(os.path.join(P1D, "e2_event_reps.csv"), index=False)
    return R_, out


# ------------------------------------------------------------ Task 4: E4 pilot
ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
           ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.Name, ast.Load, ast.Constant, ast.Call)


class Vec(ast.NodeTransformer):
    def visit_BoolOp(self, n):
        self.generic_visit(n)
        f = "_and" if isinstance(n.op, ast.And) else "_or"
        out = n.values[0]
        for v in n.values[1:]:
            out = ast.Call(func=ast.Name(f, ast.Load()), args=[out, v], keywords=[])
        return out

    def visit_UnaryOp(self, n):
        self.generic_visit(n)
        if isinstance(n.op, ast.Not):
            return ast.Call(func=ast.Name("_not", ast.Load()), args=[n.operand], keywords=[])
        return n

    def visit_Compare(self, n):
        self.generic_visit(n)
        parts, left = [], n.left
        for op, r in zip(n.ops, n.comparators):
            parts.append(ast.Compare(left=left, ops=[op], comparators=[r])); left = r
        out = parts[0]
        for p in parts[1:]:
            out = ast.Call(func=ast.Name("_and", ast.Load()), args=[out, p], keywords=[])
        return out

    def visit_Call(self, n):
        self.generic_visit(n)
        n.func = ast.Name({"abs": "_abs", "min": "_min", "max": "_max"}[n.func.id], ast.Load())
        return n


def _fold(f):
    def g(*a):
        out = a[0]
        for x in a[1:]:
            out = f(out, x)
        return out
    return g


ENV = dict(_and=np.logical_and, _or=np.logical_or, _not=np.logical_not, _abs=np.abs, _min=_fold(np.minimum), _max=_fold(np.maximum))


def parse_invariants(text, inv_map):
    good, bad = [], []
    for line in text.splitlines():
        s = line.strip().strip("`").strip()
        s = re.sub(r"^(\d+[.)]|[-*•])\s+", "", s)
        if not s or s.startswith("#") or s.lower().startswith("python"):
            continue
        try:
            tree = ast.parse(s, mode="eval")
            okn = all(isinstance(nd, ALLOWED) for nd in ast.walk(tree))
            calls = [nd for nd in ast.walk(tree) if isinstance(nd, ast.Call)]
            okn = okn and all(isinstance(c.func, ast.Name) and c.func.id in ("abs", "min", "max") and not c.keywords for c in calls)
            names = {nd.id for nd in ast.walk(tree) if isinstance(nd, ast.Name)} - {"abs", "min", "max"}
            okn = okn and names <= set(inv_map) and len(names) > 0
            consts = [nd for nd in ast.walk(tree) if isinstance(nd, ast.Constant)]
            okn = okn and all(isinstance(c.value, (int, float)) and not isinstance(c.value, bool) for c in consts)
            if not okn:
                bad.append(s); continue
            vt = ast.fix_missing_locations(Vec().visit(tree))
            good.append((s, compile(vt, "<inv>", "eval"), names))
        except Exception:
            bad.append(s)
    return good, bad


def eval_inv(code, names, inv_map, cols):
    env = dict(ENV); env.update({n: np.asarray(cols[inv_map[n]], float) for n in names})
    with np.errstate(all="ignore"):
        v = eval(code, {"__builtins__": {}}, env)
    v = np.broadcast_to(np.asarray(v, bool), np.asarray(cols[inv_map[next(iter(names))]]).shape)
    return v


def wmetrics(pred, label, att):
    pred, label = np.asarray(pred, bool), np.asarray(label) == 1
    tp = (pred & label).sum(); fp = (pred & ~label).sum(); fn = (~pred & label).sum()
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    ids = [a for a, l in zip(att, label) if l]
    det = {a for a, p, l in zip(att, pred, label) if l and p}
    Rev = len([a for a in ids if a in det]) / len(ids) if ids else 0.0  # with resampling, duplicated attacks count each time
    Fev = 2 * P * Rev / (P + Rev) if P + Rev else 0.0
    return 100 * F, 100 * P, 100 * R, 100 * Rev, 100 * Fev


def e4():
    meta = json.load(open(os.path.join(P1D, "e4_meta.json")))
    rows, inv_docs = [], {lv: [] for lv in ["L0", "L1", "L2", "L3"]}
    W = {x["key"]: x for x in final("e4w", "claude-opus-5-5")}
    I = final("e4i", "claude-opus-5-5")
    for ds in ["BATADAL", "HAI"]:
        win = pd.DataFrame(meta[ds]["windows"])
        lab, att, cl = win.label.to_numpy(), win.attack_no.astype(str).to_numpy(), win.cluster.tolist()
        wid = win.wid.tolist()
        sig = list(meta[ds]["ranges"])
        preds = {}  # (pipeline, level) -> array (gens, n) bool
        extra = {}
        # W: majority of 3 reps; unreadable = normal
        for lv in ["L0", "L1", "L2", "L3"]:
            M = np.zeros((3, len(wid)), bool); val = np.ones((3, len(wid)), bool)
            for j, w in enumerate(wid):
                for rep in range(3):
                    x = W.get(f"e4w|{ds}|{lv}|{w}|{rep}")
                    a = (x.get("answers") or {}).get("1") if x else None
                    M[rep, j] = a == "attack"; val[rep, j] = a is not None
            maj = M.sum(0) >= 2
            preds[("W", lv)] = maj[None, :]
            extra[("W", lv)] = dict(rep_consistency_pct=round(100 * (M.all(0) | (~M).all(0)).mean(), 1), invalid=int((~val).sum()),
                                    attack_rate_pct=round(100 * M.mean(), 1))
        # I: invariants
        ref = pd.read_parquet(os.path.join(P1D, f"e4_ref_rows_{ds}.parquet"))
        wrows = json.load(open(os.path.join(P1D, f"e4_win_rows_{ds}.json")))
        for lv in ["L0", "L1", "L2", "L3"]:
            L = A.ladder(ds, lv)
            inv_map = {L.tag(s): s for s in sig}
            gens, kept_n, parsed_n, bad_n = [], [], [], []
            for x in sorted([x for x in I if x["call"]["ds"] == ds and x["call"]["level"] == lv], key=lambda x: x["call"]["rep"]):
                good, bad = parse_invariants(x.get("response_text") or "", inv_map)
                kept = []
                for s, code, names in good:
                    try:
                        hold = eval_inv(code, names, inv_map, ref).mean()
                    except Exception:
                        bad.append(s); continue
                    if hold >= 0.99:
                        kept.append((s, code, names, hold))
                flag = np.zeros(len(wid), bool)
                for j, w in enumerate(wid):
                    if not kept:
                        continue
                    rows_ = wrows[w]
                    viol = np.zeros(len(rows_[sig[0]]), bool)
                    for s, code, names, _ in kept:
                        viol |= ~eval_inv(code, names, inv_map, rows_)
                    flag[j] = viol.mean() >= 0.2
                gens.append(flag); kept_n.append(len(kept)); parsed_n.append(len(good)); bad_n.append(len(bad))
                inv_docs[lv].append((ds, x["call"]["rep"], [(s, h) for s, _, _, h in kept], len(good), len(bad)))
            preds[("I", lv)] = np.array(gens) if gens else np.zeros((1, len(wid)), bool)
            extra[("I", lv)] = dict(gens=len(gens), parsed_mean=round(float(np.mean(parsed_n)), 1) if gens else 0,
                                    kept_mean=round(float(np.mean(kept_n)), 1) if gens else 0, rejected_mean=round(float(np.mean(bad_n)), 1) if gens else 0)
        # z-score baseline
        med = {s: float(np.median(ref[s])) for s in sig}
        mad = {s: float(np.median(np.abs(ref[s] - med[s]))) * 1.4826 + 1e-9 for s in sig}
        sc = lambda st: max(abs(st[s]["mean"] - med[s]) / mad[s] for s in sig)
        thr = float(np.percentile([sc(st) for st in meta[ds]["refw"]], 99))
        preds[("zscore", "-")] = np.array([[sc(w["stats"]) > thr for w in meta[ds]["windows"]]])
        extra[("zscore", "-")] = dict(threshold=round(thr, 2))
        # metrics + CIs
        bt_idx = list(Boot(lab.tolist(), cl).samples())

        def stat(pm, idx=None):
            idx = np.arange(len(lab)) if idx is None else idx
            v = np.array([wmetrics(g[idx], lab[idx], att[idx]) for g in pm])
            return v.mean(0)
        for (pl, lv), pm in preds.items():
            base = stat(pm)
            bs = np.array([stat(pm, i)[[0, 4]] for i in bt_idx])
            rows.append(dict(ds=ds, pipeline=pl, level=lv, contrast="", n_windows=len(lab), n_attack_windows=int(lab.sum()),
                             F1_window=round(base[0], 1), lo=round(np.percentile(bs[:, 0], 2.5), 1), hi=round(np.percentile(bs[:, 0], 97.5), 1),
                             P=round(base[1], 1), R=round(base[2], 1), event_recall=round(base[3], 1), F1_event=round(base[4], 1),
                             ev_lo=round(np.percentile(bs[:, 1], 2.5), 1), ev_hi=round(np.percentile(bs[:, 1], 97.5), 1), **extra[(pl, lv)]))
        for pl in ["W", "I"]:
            for a, b in [("L0", "L1"), ("L1", "L2"), ("L2", "L3"), ("L0", "L2")]:
                pa, pb = preds[(pl, a)], preds[(pl, b)]
                d = stat(pa) - stat(pb)
                bs = np.array([(stat(pa, i) - stat(pb, i))[[0, 4]] for i in bt_idx])
                rows.append(dict(ds=ds, pipeline=pl, level=f"{a}-{b}", contrast="paired diff", n_windows=len(lab), n_attack_windows=int(lab.sum()),
                                 F1_window=round(d[0], 1), lo=round(np.percentile(bs[:, 0], 2.5), 1), hi=round(np.percentile(bs[:, 0], 97.5), 1),
                                 F1_event=round(d[4], 1), ev_lo=round(np.percentile(bs[:, 1], 2.5), 1), ev_hi=round(np.percentile(bs[:, 1], 97.5), 1)))
    E = pd.DataFrame(rows)
    E.to_csv(os.path.join(OUT, "e4_pilot.csv"), index=False)
    for lv, docs in inv_docs.items():
        path = os.path.join(P1D if lv == "L0" else OUT, f"e4_invariants_{lv}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# E4 pilot — invariants kept (hold >= 99 % on normal reference), level {lv}, Opus, 5 generations per dataset\n"
                    "Names are the level's codes (L1/L2 semantic codes, L3 plain codes). Pilot only.\n\n")
            for ds, rep, kept, ng, nb in docs:
                f.write(f"## {ds} gen {rep}: parsed {ng}, rejected {nb}, kept {len(kept)}\n")
                for s, h in kept:
                    f.write(f"- `{s}`  (holds {100 * h:.2f} %)\n")
                f.write("\n")
    return E


# ------------------------------------------------------------ E2b date anchor (derived from identity.csv and e2_point.csv)
def date_anchor():
    I = pd.read_csv(os.path.join(OUT, "identity.csv")); E = pd.read_csv(os.path.join(OUT, "e2_point.csv"))
    rows = []
    for (ds, m), g in I.groupby(["ds", "model"]):
        a, b = g[g.level == "L1"].iloc[0], g[g.level == "L1rel"].iloc[0]
        rows.append(dict(probe="identity strict % (n=15 each)", ds=ds, model=m, L1=a.strict_pct, L1rel=b.strict_pct, diff=round(a.strict_pct - b.strict_pct, 1),
                         lo=np.nan, hi=np.nan))
    for m, g in E.groupby("model"):
        if "L1rel" not in set(g.level):
            continue
        a, b = g[g.level == "L1"].iloc[0], g[g.level == "L1rel"].iloc[0]; d = g[g.level == "L1-L1rel"].iloc[0]
        rows.append(dict(probe="metadata-only BA (50 points x 3 reps)", ds="BATADAL", model=m, L1=a.BA, L1rel=b.BA, diff=d.BA, lo=d.lo, hi=d.hi))
    D_ = pd.DataFrame(rows); D_.to_csv(os.path.join(OUT, "date_anchor.csv"), index=False)
    return D_


# ------------------------------------------------------------ usage (for COST_P2)
def usage():
    rows = []
    for part in ["ident", "k2pt", "enum", "e4w", "e4i"]:
        for m in MODELS:
            X = final(part, m)
            if not X:
                continue
            u = pd.DataFrame([x.get("usage") or {} for x in X]).fillna(0)
            inp = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
            lat = [x.get("raw", {}).get("_latency", np.nan) for x in X]
            rows.append(dict(part=part, model=SHORT[m], calls=len(X), ok=int(sum(x["ok"] for x in X)),
                             input_tok_mean=round(float(np.mean(inp)), 0), input_uncached_mean=round(float(np.mean(u.get("input_tokens", 0))), 0),
                             output_tok_mean=round(float(np.mean(u.get("output_tokens", 0))), 1), latency_s_mean=round(float(np.nanmean(lat)), 1)))
    U = pd.DataFrame(rows); U.to_csv(os.path.join(OUT, "p1_usage.csv"), index=False)
    return U


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    _, O = identity(); print(O.to_string())
    _, E2 = k2(); print(E2.to_string())
    print(date_anchor().to_string())
    _, EV = enum(); print(EV.to_string())
    E4 = e4(); print(E4.to_string())
    print(usage().to_string())
