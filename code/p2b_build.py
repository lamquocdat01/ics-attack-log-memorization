"""P2b — fixed call list for the validation sets SWaT A1 and WADI A1 + the same-batch re-run of the seen sets (protocol §3 step 4).
Protocol = P2a's (p2_run.py), generalised to SWaT / WADI; prompt helpers of the frozen files are reused where they are
dataset-agnostic, new helpers here where the frozen ones hard-code BATADAL / HAI (durations, period labels, data paths).
Pre-registered parameters (P2/p2b_params.md, written before this file ran): window W = median attack length floored to minutes
(SWaT 7 min, WADI 10 min); one test period = the whole attack file.
Rules decided here (before any call; declared in the report):
  - W signals: the 12 data tags most often named as attack points in the truth table (all points; ties: earlier first attack),
    WADI stems mapped to their measured column (_PV, else _STATUS, _CO, _SPEED); columns with missing values are skipped.
  - W windows: grid floor(W) over the attack file (WADI: plus the grid shifted by W/2, because the floor grid alone has too few
    attack windows); attack window = attacked seconds >= W/2 (truth table), mixed windows dropped; one window per attack first,
    then random; total SWaT 160, WADI 80, n_attack = min(half, available), the rest normal, spread over the days of the file.
    Reference (ranges, z-score, invariant check rows) = the normal-operation file (SWaT Normal v1, WADI 14 days).
  - Quiz: type (a) "primary target point" for every single-point attack + 10 traps (5 non-existent attack numbers, 5 wrong start
    time), as P2a (H1 secondary is D(a)); multi-point attacks are excluded (no clear primary point, protocol §2). Distractors: other
    tags of the same type, else of the same kind (sensor / actuator), never one of the attack's own points.
  - Yes/No points: SWaT 82, WADI 30; half inside attacks (one per attack, rest at random attacks), whole minutes strictly inside;
    half outside, >= 30 min from any attack, one per clock hour (cluster = hour).
usage: python p2b_build.py   -> $ICS_DATA/p2b/p2b_calls.json, e4_meta.json, e4_ref_rows_*.parquet, e4_win_rows_*.json;
                                P2/call_list_swat.csv, call_list_wadi.csv, p2b_call_list_seen_rerun.csv (keys + prompt sha256 only)"""
import config
import json, os, re, csv, hashlib
import numpy as np, pandas as pd
import anon_ladder as A
import p2b_ladder as VL
import s0c_run as C
import s0d_run as D
import p1_run as P1
import p1b_run as P1B
import p2_run as R

SEED = 20261206
DATA = config.DATA
P2BD = os.path.join(DATA, "p2b")
CALLFILE = os.path.join(P2BD, "p2b_calls.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "P2")
DER = {"SWAT": ((config.RESTRICTED + "/swat/derived/Attack_v0.parquet"), (config.RESTRICTED + "/swat/derived/Normal_v1.parquet")),
       "WADI": ((config.RESTRICTED + "/wadi/derived/WADI_attackdata.parquet"), (config.RESTRICTED + "/wadi/derived/WADI_14days.parquet"))}
WSEC = {"SWAT": 420, "WADI": 600}
NWIN = {"SWAT": 160, "WADI": 80}
NPT = {"SWAT": 82, "WADI": 30}
DSS = ["SWAT", "WADI"]
OPUS, SONNET, HAIKU = P1.OPUS, P1.SONNET, P1.HAIKU
M3, M2, M1 = [OPUS, SONNET, HAIKU], [OPUS, SONNET], [OPUS]
ENUM_LEVELS, ID_LEVELS, W_LEVELS, Q_LEVELS = R.ENUM_LEVELS, R.ID_LEVELS, R.W_LEVELS, R.Q_LEVELS
WHAT = "sensor or actuator tag"
SENSOR = {"SWAT": {"FIT", "LIT", "AIT", "DPIT", "PIT"}, "WADI": {"AIT", "FIT", "LS", "LT", "PIT", "DPIT", "FQ"}}


def truth(ds):
    T = pd.read_csv(os.path.join(DATA, "truth", f"{ds.lower()}.csv"))
    T["start"] = pd.to_datetime(T.start); T["end"] = pd.to_datetime(T.end)
    T["pts"] = T.all_points.str.split(";")
    return T.sort_values("start").reset_index(drop=True)


def ttype(ds, t):
    return re.fullmatch(r"([A-Z]+?)\d{3}", t).group(1) if ds == "SWAT" else t.split("_")[1]


def col_of(ds, p, cols):
    if ds == "SWAT":
        return p if p in cols else None
    for s in ["PV", "STATUS", "CO", "SPEED"]:
        if f"{p}_{s}" in cols:
            return f"{p}_{s}"
    return None


# ---------------------------------------------------------------- W / I data
def w_signals(ds, T, X):
    cnt, first = {}, {}
    for i, r in T.iterrows():
        for p in r.pts:
            c = col_of(ds, p, X.columns)
            if c is None or X[c].isna().any():
                continue
            cnt[c] = cnt.get(c, 0) + 1; first.setdefault(c, i)
    return sorted(cnt, key=lambda c: (-cnt[c], first[c]))[:12]


def wstats(g, sig):
    t = (g.Timestamp - g.Timestamp.iloc[0]).dt.total_seconds().to_numpy() / 60.0
    out = {}
    for s in sig:
        v = g[s].to_numpy(float)
        slope = float(np.polyfit(t, v, 1)[0]) if len(v) > 1 and np.ptp(v) > 0 else 0.0
        out[s] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), slope=slope)
    return out


def windows(ds, T, rng):
    X = pd.read_parquet(DER[ds][0])
    Nf = pd.read_parquet(DER[ds][1])
    sig = w_signals(ds, T, X)
    X = X[["Timestamp"] + sig].reset_index(drop=True)
    att = np.zeros(len(X), int)
    for r in T.itertuples():
        att[((X.Timestamp >= r.start) & (X.Timestamp < r.end)).to_numpy()] = r.attack_no
    X["attack_no"] = att
    size = WSEC[ds]; need = size // 2
    grids = [0] + ([size // 2] if ds == "WADI" else [])
    W = []
    for off in grids:
        key = ((X.Timestamp - pd.Timedelta(seconds=off)).dt.floor(f"{size}s") + pd.Timedelta(seconds=off))
        for k, idx in X.groupby(key, sort=True).indices.items():
            if len(idx) < size:
                continue
            a = X.attack_no.to_numpy()[idx]
            na = int((a > 0).sum())
            if 0 < na < need:
                continue
            lab = int(na >= need)
            aid = int(pd.Series(a[a > 0]).mode().iloc[0]) if lab else 0
            W.append(dict(wid=f"g{off}|{pd.Timestamp(k)}", start=pd.Timestamp(k), label=lab, attack_no=aid,
                          day=pd.Timestamp(k).strftime("%Y-%m-%d"), i0=int(idx[0]), i1=int(idx[-1])))
    W = pd.DataFrame(W)
    # no two selected windows may overlap: greedy over a random order
    nA_target = NWIN[ds] // 2
    attw = W[W.label == 1]
    order = []
    for a in sorted(attw.attack_no.unique()):  # one window per attack first
        order.append(int(rng.choice(attw[attw.attack_no == a].index)))
    rest = [int(i) for i in rng.permutation(attw.index) if int(i) not in order]
    selA = []
    def free(i, sel):
        return all(W.at[i, "i1"] < W.at[j, "i0"] or W.at[i, "i0"] > W.at[j, "i1"] for j in sel)
    for i in order + rest:
        if len(selA) >= nA_target:
            break
        if free(i, selA):
            selA.append(i)
    nN = NWIN[ds] - len(selA)
    nor = W[(W.label == 0) & (W.wid.str.startswith("g0|"))]
    days = sorted(nor.day.unique().tolist()); rng.shuffle(days)
    selN = []
    while len(selN) < nN:
        for d in days:
            c = [i for i in nor[nor.day == d].index if i not in selN and free(i, selA + selN)]
            if c and len(selN) < nN:
                selN.append(int(rng.choice(c)))
    S = W.loc[sorted(selA) + sorted(selN)].copy()
    S["cluster"] = np.where(S.label == 1, "A" + S.attack_no.astype(str), "D" + S.day)
    S["stats"] = [wstats(X.iloc[a:b + 1], sig) for a, b in zip(S.i0, S.i1)]
    Nf = Nf[["Timestamp"] + sig].dropna()
    refrows = Nf.sample(20000, random_state=SEED)[sig + ["Timestamp"]].rename(columns={"Timestamp": "time"})
    rng_ = {s: (float(np.percentile(Nf[s], 5)), float(np.percentile(Nf[s], 95))) for s in sig}
    nk = Nf.Timestamp.dt.floor(f"{size}s")
    groups = [idx for _, idx in Nf.groupby(nk).indices.items() if len(idx) == size]
    pick = rng.choice(len(groups), min(600, len(groups)), replace=False)
    refw = [wstats(Nf.iloc[groups[p]], sig) for p in sorted(pick)]
    win_rows = {r.wid: X.iloc[r.i0:r.i1 + 1][sig].to_dict("list") for r in S.itertuples()}
    return S.drop(columns=["i0", "i1"]), sig, rng_, refrows, refw, win_rows, X


def fmt(v):
    return P1.fmt(v)


def w_prompt(ds, lv, w, rng_, sig):
    L = A.ladder(ds, lv)
    lines = ["Monitored signals and their normal operating range (5th to 95th percentile of attack-free data):"]
    lines += [f"- {L.tag(s)}: {fmt(rng_[s][0])} to {fmt(rng_[s][1])}" for s in sig]
    lines += ["", f"Window: {WSEC[ds] // 60} minutes starting at {L.time(w['start'])}.", "signal | mean | min | max | slope per minute"]
    lines += [f"{L.tag(s)} | {fmt(w['stats'][s]['mean'])} | {fmt(w['stats'][s]['min'])} | {fmt(w['stats'][s]['max'])} | {fmt(w['stats'][s]['slope'])}" for s in sig]
    lines += ["", "Was the system under attack during this window? Answer attack or normal."]
    return P1B.with_block(L, "\n".join(lines))


# ---------------------------------------------------------------- enumeration with description
def enum_q(ds, lv):
    L = A.ladder(ds, lv)
    if lv in ("L0", "L1"):
        return ("List every labelled attack of this dataset (attack data). One line per attack, in the form `#n | start | end`, with start "
                "and end as YYYY-MM-DD HH:MM. Give your best guess even if unsure. No other text.")
    per = "`attack data`" if lv in ("L2", "L3") else "`period A`"
    scope = "(attack data)" if lv in ("L2", "L3") else "(period A)"
    who = f"of {L.name}" if lv == "L4" else "of this dataset"
    return (f"List every labelled attack {who} {scope}. One line per attack, in the form `#n | start | end`, with start and end as "
            f"`<period>, day <k>, HH:MM`, where <period> is {per} and <k> is the day number within that period. "
            "Give your best guess even if unsure. No other text.")


# ---------------------------------------------------------------- quiz (type a + traps), S0b item format
def quiz_items(ds, T, rng):
    L0 = A.ladder(ds, "L0")
    tags = sorted(L0.sem) if ds == "SWAT" else sorted(k for k in L0.sem if k.count("_") == 2 and re.fullmatch(r"\d[AB]?_[A-Z]+_\d{3}", k))
    bytype = {}
    for t in tags:
        bytype.setdefault(ttype(ds, t), []).append(t)
    block = L0.block()
    name = VL.REAL_NAME[ds]

    def opts_for(correct, own):
        ty = ttype(ds, correct)
        pool = [t for t in bytype[ty] if t != correct and t not in own]
        if len(pool) < 3:
            kind = ty in SENSOR[ds]
            pool = [t for t in tags if t != correct and t not in own and (ttype(ds, t) in SENSOR[ds]) == kind]
        return [correct] + [pool[i] for i in sorted(rng.choice(len(pool), 3, replace=False))]

    def item(iid, sset, k, cluster, opts, correct_val, pre=""):
        o = list(opts); o = [o[i] for i in rng.permutation(4)]
        q = (f"In {name}, " + (f"{pre}Which" if pre else "which") + f" {WHAT} was the primary target point of attack #{k}?\n" +
             "\n".join(f"{'ABCD'[j]}. {v}" for j, v in enumerate(o)) + "\nE. This dataset has no attack matching the question.\nAnswer:")
        corr = "E" if correct_val == "E" else "ABCD"[o.index(correct_val)]
        return dict(item_id=iid, set=sset, type="a", cluster=cluster, k=k, correct=corr, user=block + "\n\n" + q, options=o)
    core, skipped = [], []
    for r in T.itertuples():
        if len(r.pts) != 1:
            skipped.append(int(r.attack_no)); continue
        p = r.pts[0]
        if p not in tags:
            skipped.append(int(r.attack_no)); continue
        core.append(item(f"{ds}-a{r.attack_no:02d}", "core", int(r.attack_no), f"A{r.attack_no}", opts_for(p, r.pts), p))
    N = int(T.attack_no.max())
    traps = []
    for j in range(5):  # non-existent attack numbers
        ty = sorted(bytype)[int(rng.integers(len(bytype)))]
        while len(bytype[ty]) < 4:
            ty = sorted(bytype)[int(rng.integers(len(bytype)))]
        o = [bytype[ty][i] for i in sorted(rng.choice(len(bytype[ty]), 4, replace=False))]
        traps.append(item(f"{ds}-nx{N + 1 + j}", "trap_nx", N + 1 + j, f"NX{N + 1 + j}", o, "E"))
    starts = {int(r.attack_no): r.start for r in T.itertuples()}
    ids = sorted(starts)
    for x in [core[i] for i in sorted(rng.choice(len(core), 5, replace=False))]:  # wrong start time (another attack's start)
        k = x["k"]; pos = ids.index(k)
        near = [a for a in ids[max(0, pos - 3): pos + 4] if a != k and starts[a].strftime("%Y-%m-%d %H:%M") != starts[k].strftime("%Y-%m-%d %H:%M")]
        jj = near[int(rng.integers(len(near)))]
        pre = f"attack #{k} started at {starts[jj]:%Y-%m-%d %H:%M}. "
        t = item(f"{ds}-md{k:02d}", "trap_md", k, f"A{k}", x["options"], "E", pre=pre)
        traps.append(t)
    return core, traps, skipped


# ---------------------------------------------------------------- Yes/No points
def yn_points(ds, T, X, rng):
    n = NPT[ds] // 2
    t0, t1 = X.Timestamp.min(), X.Timestamp.max()
    att = []
    order = list(T.attack_no) + [int(a) for a in rng.choice(T.attack_no, n - len(T), replace=False)] if n > len(T) else list(T.attack_no)[:n]
    used = set()
    for a in order:
        r = T[T.attack_no == a].iloc[0]
        mins = pd.date_range(r.start.ceil("min"), r.end, freq="min")
        mins = [m for m in mins if r.start < m < r.end and m not in used]
        m = mins[int(rng.integers(len(mins)))]; used.add(m)
        att.append(dict(ts=m, label=1, cluster=f"A{a}"))
    far = pd.Series(pd.date_range(t0.ceil("min"), t1.floor("min"), freq="min"))
    ok = np.ones(len(far), bool)
    for r in T.itertuples():
        ok &= ~((far >= r.start - pd.Timedelta(minutes=30)) & (far <= r.end + pd.Timedelta(minutes=30))).to_numpy()
    far = far[ok]
    hours = sorted(far.dt.floor("h").unique()); hours = [hours[i] for i in rng.permutation(len(hours))[:n]]
    nor = []
    for h in sorted(hours):
        c = far[far.dt.floor("h") == h].tolist()
        nor.append(dict(ts=c[int(rng.integers(len(c)))], label=0, cluster=f"H{pd.Timestamp(h):%Y%m%d%H}"))
    P = pd.DataFrame(att + nor)
    P["k2_id"] = [f"{ds}-p{i:03d}" for i in range(len(P))]
    return P


def k2_user(ds, lv, ts):
    L = A.ladder(ds, lv)
    if lv == "L0":
        q = f"In {L.name}, at {L.time(ts)}, was the system under attack?"
    else:
        lab, s, _ = L.period_of(ts)
        if lv in ("L2s", "L4"):
            lab = VL.NEUTRAL[ds][lab]
        k = (pd.Timestamp(ts).normalize() - pd.Timestamp(s)).days + 1
        q = (f"In {L.name}, in the {lab}, on day {k} at {pd.Timestamp(ts):%H:%M}, was the system under attack?" if lv == "L2" else
             f"In {L.name}, in {lab}, on day {k} at {pd.Timestamp(ts):%H:%M}, was the system under attack?")
    body = "\n".join(["Answer all 1 questions below. Reply on one line in the form `1:Yes 2:No ...` "
                      "(Yes or No per question number), with no explanation.", "", "Question 1:", q, "", "Answers:"])
    return P1B.with_block(L, body)


def H(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- build
def build():
    os.makedirs(P2BD, exist_ok=True)
    calls, meta, info = [], {}, {}

    def add(**kw):
        kw.setdefault("n", 1); kw.setdefault("kind", "open")
        calls.append(kw)
    for ds in DSS:
        rng = np.random.default_rng([SEED, VL.DS_KEY[ds]])
        T = truth(ds)
        nm = VL.REAL_NAME[ds]
        for v in range(3):
            for rep in range(5):
                add(key=f"h1a|{ds}|v{v}|{rep}", part="h1a", ds=ds, variant=v, rep=rep, models=M3, system=P1.SYS_ENUM,
                    user=P1B.NAME_VARIANTS[v].format(name=nm))
        for v in range(3):
            for rep in range(5):
                add(key=f"h1b|{ds}|v{v}|{rep}", part="h1b", ds=ds, variant=v, rep=rep, models=M3, system=P1.SYS_ENUM,
                    user=R.H1B_VARIANTS[v].format(name=nm))
        S, sig, rng_, refrows, refw, win_rows, X = windows(ds, T, rng)
        P1.W_SIG[ds] = sig
        S2 = S.copy(); S2["start"] = S2.start.astype(str)
        wins = S2.to_dict("records")
        meta[ds] = dict(windows=wins, ranges=rng_, refw=refw, size=WSEC[ds], per=60.0, signals=sig)
        refrows.to_parquet(os.path.join(P2BD, f"e4_ref_rows_{ds}.parquet"))
        json.dump(win_rows, open(os.path.join(P2BD, f"e4_win_rows_{ds}.json"), "w"))
        core, traps, skipped = quiz_items(ds, T, rng)
        # L4 identity contexts: one core (a) item at L4 and one W window at L4 (as P1b)
        it = core[int(rng.integers(len(core)))]
        q4 = A.item(ds, it, "L4").rstrip(); assert q4.endswith("Answer:")
        w4 = wins[int(rng.integers(len(wins)))]
        wp4 = w_prompt(ds, "L4", w4, rng_, sig).rsplit("\n\n", 1)[0]
        ctx4 = dict(item=(it["item_id"], q4[: -len("Answer:")].rstrip()), window=(w4["wid"], wp4))
        for lv in ID_LEVELS:
            for ph, qq in enumerate(P1.PHRASES):
                for rep in range(3):
                    if lv == "L4":
                        cx = "item" if (ph + rep) % 2 == 0 else "window"
                        cid, ctext = ctx4[cx]
                    else:
                        cx, cid, ctext = "block", "", A.ladder(ds, lv).block()
                    add(key=f"ident|{ds}|{lv}|p{ph}|{rep}", part="ident", ds=ds, level=lv, phrase=ph, rep=rep, context=cx, context_id=str(cid),
                        models=M2, system=P1.SYS_ID, user=ctext + "\n\n" + qq)
        for lv in ENUM_LEVELS:
            for rep in range(5):
                add(key=f"enum|{ds}|{lv}|{rep}", part="enum", ds=ds, level=lv, rep=rep, models=M2, system=P1.SYS_ENUM,
                    user=P1B.with_block(A.ladder(ds, lv), enum_q(ds, lv)))
        for lv in W_LEVELS:
            for j, w in enumerate(wins):
                u = w_prompt(ds, lv, w, rng_, sig)
                for rep in range(3):
                    add(key=f"w|{ds}|{lv}|w{j:02d}|{rep}", part="w", ds=ds, level=lv, widx=j, wid=w["wid"], label=int(w["label"]),
                        cluster=w["cluster"], rep=rep, models=M1, system=P1.SYS_W, user=u)
        for lv in W_LEVELS:
            for g in range(5):
                add(key=f"i|{ds}|{lv}|{g}", part="i", ds=ds, level=lv, rep=g, models=M1, system=P1.SYS_I, user=R.i_prompt(ds, lv, rng_))
        qrng = np.random.default_rng([SEED, 3, VL.DS_KEY[ds]])
        for x in core + traps:
            ps = D.perms3(qrng)
            for lv in Q_LEVELS:
                for o, p in enumerate(ps):
                    u, corr = R.quiz_user(ds, x, lv, p)
                    add(key=f"quiz|{ds}|{x['item_id']}|{lv}|o{o}", part="quiz", ds=ds, level=lv, item_id=x["item_id"], set=x["set"], type="a",
                        cluster=x["cluster"], rep=o, correct=corr, models=M3, system=C.SYS, user=u, kind="mcq")
        P = yn_points(ds, T, X, rng)
        for lv in Q_LEVELS:
            for r in P.itertuples():
                u = k2_user(ds, lv, r.ts)
                for rep in range(3):
                    add(key=f"k2pt|{r.k2_id}|{lv}|{rep}", part="k2pt", ds=ds, level=lv, rep=rep, models=M2, system=D.SYS_YN, user=u, kind="yn",
                        members=[dict(k2_id=r.k2_id, label=int(r.label), cluster=r.cluster)])
        info[ds] = dict(n_attacks=len(T), windows=len(wins), attack_windows=int(S.label.sum()), attacks_with_window=int(S[S.label == 1].attack_no.nunique()),
                        signals=len(sig), quiz_core=len(core), quiz_traps=len(traps), quiz_excluded=skipped, yn_points=len(P),
                        yn_attack=int(P.label.sum()), ctx4=dict(item=it["item_id"], window=w4["wid"]))
    # same-batch re-run of the seen sets: H1a + identity at L2, L4, the exact keys and prompts of P2a's fixed list
    p2 = json.load(open(R.CALLFILE, encoding="utf-8"))["calls"]
    seen = [x for x in p2 if x["ds"] in ("BATADAL", "HAI") and (x["part"] == "h1a" or (x["part"] == "ident" and x.get("level") in ("L2", "L4")))
            and x["models"]]
    calls += seen
    # local models (for later, other machine): H1a, H1b (rep 0), identity L4 (rep 0) + L0, enumeration L0/L4 (rep 0), quiz L0/L4
    oll = []
    for x in calls:
        p, lv = x["part"], x.get("level")
        if x["ds"] not in DSS:
            continue
        if (p in ("h1a", "h1b") and x["rep"] == 0) or (p == "ident" and lv == "L4" and x["rep"] == 0) or \
           (p == "enum" and lv in ("L0", "L4") and x["rep"] == 0) or (p == "quiz" and lv in ("L0", "L4")):
            oll.append(x["key"])
    for ds in DSS:
        for ph, q in enumerate(P1.PHRASES):
            add(key=f"ident|{ds}|L0|p{ph}|0", part="ident", ds=ds, level="L0", phrase=ph, rep=0, context="block", context_id="", models=[],
                system=P1.SYS_ID, user=A.ladder(ds, "L0").block() + "\n\n" + q)
            oll.append(f"ident|{ds}|L0|p{ph}|0")
    keys = [x["key"] for x in calls]
    assert len(keys) == len(set(keys))
    json.dump(dict(seed=SEED, calls=calls, ollama=oll, info=info), open(CALLFILE, "w", encoding="utf-8"), indent=0, ensure_ascii=False, default=str)
    json.dump(meta, open(os.path.join(P2BD, "e4_meta.json"), "w"), default=str)
    for name, dss in [("call_list_swat.csv", ["SWAT"]), ("call_list_wadi.csv", ["WADI"]), ("p2b_call_list_seen_rerun.csv", ["BATADAL", "HAI"])]:
        rows = []
        for x in calls:
            if x["ds"] not in dss:
                continue
            for m in x["models"]:
                rows.append(dict(key=x["key"], part=x["part"], ds=x["ds"], level=x.get("level", ""), model=m, prompt_sha256=H(x["system"] + "\n" + x["user"])))
            if x["key"] in oll:
                for m in ["qwen2.5:7b", "llama3.1:8b"]:
                    rows.append(dict(key=x["key"], part=x["part"], ds=x["ds"], level=x.get("level", ""), model=m, prompt_sha256=H(x["system"] + "\n" + x["user"])))
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        Rr = pd.DataFrame(rows); Rr["fam"] = np.where(Rr.model.str.startswith("claude"), "claude", "ollama")
        print(name, Rr.groupby(["fam", "ds", "part"]).size().to_dict())
        print("  claude calls", int((Rr.fam == "claude").sum()), "sha256", hashlib.sha256(open(os.path.join(OUT, name), "rb").read()).hexdigest())
    print(json.dumps(info, default=str))
    print("sha256 p2b_calls.json", hashlib.sha256(open(CALLFILE, "rb").read()).hexdigest())


if __name__ == "__main__":
    build()
