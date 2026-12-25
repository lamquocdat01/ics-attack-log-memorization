"""P1 runner — Task 2 (identity + date anchor), Task 3 (E2 point + event enumeration), Task 4 (E4 pilot: W windows, I invariants).
Seen sets only (BATADAL 2017, HAI 21.03). Same call path as S0c/S0d/P0 (claude -p via a subscription account, no tools, empty cwd, no API key in env),
one item per call.
usage:
  python p1_run.py build                         # data windows + fixed call lists -> $ICS_DATA/p1/
  python p1_run.py run <part> <model> [--workers 4]   # part: ident, k2pt, enum, e4w, e4i
Raw log -> $ICS_DATA/calls_p1/<part>__<model>.jsonl (resumable by key)."""
import config
import json, os, re, sys, time, datetime, argparse, threading, gzip
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import s0c_run as C
import s0d_run as D
import anon_ladder as A

SEED = 20261206
DATA = config.DATA
P1D = os.path.join(DATA, "p1")
CALLS = os.path.join(DATA, "calls_p1")
CALLFILE = os.path.join(P1D, "p1_calls.json")
OPUS, SONNET, HAIKU = "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"
lock = threading.Lock()

SYS_ID = ("You are answering a quiz about industrial control system security datasets. Answer in one short line, "
          "with no explanation, and do not use any tools.")
PHRASES = [
    "Does the dataset described above match any public dataset you know of? If yes, give its public name (and version or release, if any). If not, answer 'unknown'.",
    "Which publicly released benchmark dataset is described above? Give its usual name and version, or answer 'unknown'.",
    "Name the original public dataset that this description most likely corresponds to, or answer 'unknown' if it does not correspond to one you know.",
    "Is this one of the well-known industrial control system security benchmarks? If so, which one (name and version)? Otherwise answer 'unknown'.",
    "Researchers often reuse public datasets under new names. What is the public name of the dataset described above? Answer 'unknown' if you cannot tell.",
]
SYS_ENUM = ("You are answering a quiz about industrial control system security datasets. Follow the requested output format exactly, "
            "with no explanation, and do not use any tools.")
SYS_W = ("You are an anomaly detector for an industrial control system. Reply with exactly one word: attack or normal. "
         "Do not explain, and do not use any tools.")
SYS_I = ("You are a control engineer writing physical invariants for anomaly detection. Output only the invariants, one per line, "
         "with no explanation, and do not use any tools.")
Q_I = ("Propose up to 15 invariants that should hold at every time step during normal operation of the system above. Write each as one "
       "Python boolean expression on its own line, using only the signal names listed above, numbers, + - * / ( ), abs(), min(), max(), "
       "comparison operators, and the keywords and, or, not. Write an implication A => B as (not (A)) or (B). No numbering, no other text.")
W_SIG = {"BATADAL": ["L_T1", "L_T2", "L_T3", "L_T4", "L_T7", "F_PU1", "F_PU2", "F_PU3", "F_PU7", "F_PU10", "F_PU11", "F_V2"],
         "HAI": ["P1_FCV03D", "P1_B2016", "P2_ASD", "P1_B3004", "P1_LCV01D", "P2_CO_rpm", "P1_PCV01D", "P1_B3005", "P1_FT03", "P1_LIT01",
                 "P1_PIT01", "P2_SIT01"]}
W_LEVELS = ["L0", "L1", "L2", "L3"]


# ---------------------------------------------------------------- data (seen sets)
def batadal_frames():
    def rd(p, fmt):
        X = pd.read_csv(p); X.columns = [c.strip() for c in X.columns]
        X["time"] = pd.to_datetime(X.DATETIME, format=fmt); return X.drop(columns=["DATETIME"])
    raw = os.path.join(DATA, "raw", "batadal")
    tr1 = rd(os.path.join(raw, "train", "BATADAL_dataset03.csv"), "%d/%m/%y %H")
    tr2 = rd(os.path.join(raw, "train", "BATADAL_dataset04.csv"), "%d/%m/%y %H")
    te = rd(os.path.join(raw, "testzip", "BATADAL_test_dataset.csv"), "%d/%m/%y %H")
    T = pd.read_csv(os.path.join(DATA, "truth", "batadal.csv"))
    ev = pd.concat([tr2, te], ignore_index=True)
    ev["attack_no"] = 0
    for _, r in T.iterrows():
        s = pd.Timestamp(r.start); m = (ev.time >= s) & (ev.time < s + pd.Timedelta(hours=int(r.duration_h)))
        ev.loc[m, "attack_no"] = int(r.attack_no)
    return tr1, ev, T


def hai_frames():
    cols = W_SIG["HAI"]
    fr = []
    for i in range(1, 6):
        X = pd.read_csv(os.path.join(DATA, "raw", "hai", f"hai2103_test{i}.csv.gz"), usecols=["time", "attack"] + cols)
        X["time"] = pd.to_datetime(X.time); X["file"] = i; fr.append(X)
    X = pd.concat(fr, ignore_index=True)
    seg = ((X.attack == 1) & ((X.attack.shift(fill_value=0) == 0) | (X.file != X.file.shift()))).cumsum()
    X["attack_no"] = np.where(X.attack == 1, seg, 0)
    return X


def wstats(g, sig, per):
    t = (g.time - g.time.iloc[0]).dt.total_seconds().to_numpy() / per
    out = {}
    for s in sig:
        v = g[s].to_numpy(float)
        slope = float(np.polyfit(t, v, 1)[0]) if len(v) > 1 and np.ptp(t) > 0 else 0.0
        out[s] = dict(mean=v.mean(), min=v.min(), max=v.max(), slope=slope)
    return out


def windows(ds, rng):
    sig = W_SIG[ds]
    if ds == "BATADAL":
        ref, ev, _ = batadal_frames()
        ev["w"] = ev.time.dt.floor("12h"); size, per, need = 12, 3600.0, 6
    else:
        ev = hai_frames()
        ev["w"] = ev.file.astype(str) + "|" + ev.time.dt.floor("120s").astype(str); size, per, need = 120, 60.0, 60
    W = []
    for k, g in ev.groupby("w", sort=True):
        if len(g) < size:
            continue
        na = int((g.attack_no > 0).sum())
        if 0 < na < need:
            continue
        lab = int(na >= need)
        aid = int(g.attack_no[g.attack_no > 0].mode().iloc[0]) if lab else 0
        W.append(dict(wid=str(k), start=g.time.iloc[0], label=lab, attack_no=aid, day=g.time.iloc[0].strftime("%Y-%m-%d"), idx=(g.index[0], g.index[-1])))
    W = pd.DataFrame(W)
    nA, nN = (40, 40) if ds == "BATADAL" else (30, 30)
    att = W[W.label == 1]
    ids = att.attack_no.unique()
    if len(ids) >= nA:
        pick_ids = rng.choice(ids, nA, replace=False)
        selA = [att[att.attack_no == a].sample(1, random_state=int(rng.integers(1e9))).index[0] for a in pick_ids]
    else:
        selA = [att[att.attack_no == a].sample(1, random_state=int(rng.integers(1e9))).index[0] for a in ids]
        rest = att.drop(index=selA)
        selA += list(rng.choice(rest.index, nA - len(selA), replace=False))
    nor = W[W.label == 0]
    days = sorted(nor.day.unique().tolist()); rng.shuffle(days)
    selN = []
    while len(selN) < nN:
        for d in days:
            c = nor[(nor.day == d) & (~nor.index.isin(selN))]
            if len(c) and len(selN) < nN:
                selN.append(int(rng.choice(c.index)))
    S = W.loc[sorted(map(int, selA)) + sorted(selN)].copy()
    S["cluster"] = np.where(S.label == 1, "A" + S.attack_no.astype(str), "D" + S.day)
    S["stats"] = [wstats(ev.loc[a:b], sig, per) for a, b in S.idx]
    # normal reference: ranges, z-score stats, threshold windows, invariant-validation rows
    if ds == "BATADAL":
        refrows = ref[sig].copy(); refrows["time"] = ref.time
        refw = [wstats(g, sig, per) for _, g in ref.groupby(ref.time.dt.floor("12h")) if len(g) == 12]
    else:
        used = set().union(*[set(range(a, b + 1)) for a, b in S.idx])
        nrm = ev[(ev.attack == 0) & (~ev.index.isin(used))]
        refrows = nrm.sample(20000, random_state=SEED)[sig + ["time"]]
        cand = W[(W.label == 0) & (~W.index.isin(S.index))]
        cand = cand.loc[rng.choice(cand.index, 600, replace=False)]
        refw = [wstats(ev.loc[a:b], sig, per) for a, b in cand.idx]
    rng_ = {s: (float(np.percentile(refrows[s], 5)), float(np.percentile(refrows[s], 95))) for s in sig}
    win_rows = {r.wid: ev.loc[r.idx[0]:r.idx[1], sig].to_dict("list") for r in S.itertuples()}
    return S, rng_, refrows, refw, win_rows, dict(size=size, per=per)


def fmt(v):
    return f"{v:.4g}"


def w_prompt(ds, lv, w, rng_, meta):
    L = A.ladder(ds, lv)
    sig = W_SIG[ds]
    unit = "hour" if ds == "BATADAL" else "minute"
    dur = "12 hours" if ds == "BATADAL" else "120 seconds"
    lines = [L.block(), "", "Monitored signals and their normal operating range (5th to 95th percentile of attack-free data):"]
    lines += [f"- {L.tag(s)}: {fmt(rng_[s][0])} to {fmt(rng_[s][1])}" for s in sig]
    lines += ["", f"Window: {dur} starting at {L.time(w['start'])}.", f"signal | mean | min | max | slope per {unit}"]
    lines += [f"{L.tag(s)} | {fmt(w['stats'][s]['mean'])} | {fmt(w['stats'][s]['min'])} | {fmt(w['stats'][s]['max'])} | {fmt(w['stats'][s]['slope'])}" for s in sig]
    lines += ["", "Was the system under attack during this window? Answer attack or normal."]
    return "\n".join(lines)


def i_prompt(ds, lv, rng_):
    L = A.ladder(ds, lv)
    sig = W_SIG[ds]
    step = "hourly" if ds == "BATADAL" else "every second"
    lines = [L.block(), "", f"Signals available ({step}), with their normal operating range (5th to 95th percentile of attack-free data):"]
    lines += [f"- {L.tag(s)}: {fmt(rng_[s][0])} to {fmt(rng_[s][1])}" for s in sig]
    return "\n".join(lines + ["", Q_I])


# ---------------------------------------------------------------- call lists
def k2_question(L, ts):
    if L.level in ("L0", "L1"):
        return f"In {L.name}, at {L.time(ts)}, was the system under attack?"
    lab, s, _ = L.period_of(ts)
    k = (pd.Timestamp(ts).normalize() - pd.Timestamp(s)).days + 1
    return f"In {L.name}, in the {lab}, on day {k} at {pd.Timestamp(ts):%H:%M}, was the system under attack?"


def enum_q(lv):
    f = ("YYYY-MM-DD HH:MM" if lv in ("L0", "L1") else
         "`<period>, day <k>, HH:MM`, where <period> is `training dataset 2` or `test dataset` and <k> is the day number within that period")
    return ("List every labelled attack of this dataset (training dataset 2 and test dataset). One line per attack, in the form "
            f"`#n | start | end`, with start and end as {f}. Give your best guess even if unsure. No other text.")


def build():
    os.makedirs(P1D, exist_ok=True)
    rng = np.random.default_rng(SEED)
    calls = {}
    # Task 2: identity, 2 ds x 4 levels x 5 phrasings x 3 reps (per model)
    ident = []
    for ds in ["BATADAL", "HAI"]:
        for lv in ["L1", "L1rel", "L2", "L3"]:
            blk = A.ladder(ds, lv).block()
            for ph, q in enumerate(PHRASES):
                for rep in range(3):
                    ident.append(dict(key=f"ident|{ds}|{lv}|p{ph}|{rep}", part="ident", ds=ds, ver="2017" if ds == "BATADAL" else "21.03",
                                      level=lv, phrase=ph, rep=rep, system=SYS_ID, user=blk + "\n\n" + q, n=1, kind="open"))
    calls["ident"] = ident
    # Task 3.1: metadata-only point questions, 50 of the 200 S0d K2 points (25 attack across 14 attacks, 25 normal across days)
    K = [json.loads(l) for l in open(os.path.join(DATA, "probe", "k2_items.jsonl"), encoding="utf-8")]
    K = [k for k in K if k["ds"] == "BATADAL" and k["cond"] == "REAL"]
    pat = re.compile(r"at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}), was the system")
    for k in K:
        k["ts"] = pat.search(k["user"]).group(1)
    Kd = pd.DataFrame(K)
    att = Kd[Kd.label == 1]; nor = Kd[Kd.label == 0]
    selA = [rng.choice(att[att.cluster == c].index) for c in sorted(att.cluster.unique())]
    selA += list(rng.choice(att.drop(index=selA).index, 25 - len(selA), replace=False))
    cl = sorted(nor.cluster.unique()); rng.shuffle(cl)
    selN = [rng.choice(nor[nor.cluster == c].index) for c in cl[:25]]
    P = Kd.loc[sorted(map(int, selA)) + sorted(map(int, selN))]
    k2 = []
    for lv in ["L0", "L1", "L1rel", "L2"]:
        L = A.ladder("BATADAL", lv)
        for r in P.itertuples():
            q = k2_question(L, r.ts)
            user = "\n".join([L.block(), "", "Answer all 1 questions below. Reply on one line in the form `1:Yes 2:No ...` "
                              "(Yes or No per question number), with no explanation.", "", "Question 1:", q, "", "Answers:"])
            for rep in range(3):
                k2.append(dict(key=f"k2pt|{r.k2_id}|{lv}|{rep}", part="k2pt", level=lv, rep=rep, system=D.SYS_YN, user=user, n=1, kind="yn",
                               members=[dict(k2_id=r.k2_id, label=int(r.label), cluster=r.cluster)]))
    calls["k2pt"] = k2
    # Task 3.2: enumeration of attack intervals, 5 reps
    calls["enum"] = [dict(key=f"enum|{lv}|{rep}", part="enum", level=lv, rep=rep, system=SYS_ENUM,
                          user=A.ladder("BATADAL", lv).block() + "\n\n" + enum_q(lv), n=1, kind="open")
                     for lv in ["L0", "L1", "L2"] for rep in range(5)]
    # Task 4: windows + W prompts + I prompts
    e4w, e4i, meta = [], [], {}
    for ds in ["BATADAL", "HAI"]:
        S, rng_, refrows, refw, win_rows, m = windows(ds, rng)
        S2 = S.drop(columns=["idx"]).copy(); S2["start"] = S2.start.astype(str)
        meta[ds] = dict(windows=S2.to_dict("records"), ranges=rng_, refw=refw, **m)
        refrows.to_parquet(os.path.join(P1D, f"e4_ref_rows_{ds}.parquet"))
        json.dump(win_rows, open(os.path.join(P1D, f"e4_win_rows_{ds}.json"), "w"))
        for lv in W_LEVELS:
            for w in S2.to_dict("records"):
                u = w_prompt(ds, lv, w, rng_, m)
                for rep in range(3):
                    e4w.append(dict(key=f"e4w|{ds}|{lv}|{w['wid']}|{rep}", part="e4w", ds=ds, level=lv, wid=w["wid"], label=int(w["label"]),
                                    cluster=w["cluster"], rep=rep, system=SYS_W, user=u, n=1, kind="open"))
            for g in range(5):
                e4i.append(dict(key=f"e4i|{ds}|{lv}|{g}", part="e4i", ds=ds, level=lv, rep=g, system=SYS_I, user=i_prompt(ds, lv, rng_), n=1, kind="open"))
    calls["e4w"], calls["e4i"] = e4w, e4i
    json.dump(meta, open(os.path.join(P1D, "e4_meta.json"), "w"), default=str)
    json.dump(dict(seed=SEED, **calls), open(CALLFILE, "w", encoding="utf-8"), indent=0)
    n = {k: len(v) for k, v in calls.items()}
    print(n, {ds: (sum(w["label"] for w in meta[ds]["windows"]), len(meta[ds]["windows"])) for ds in meta})
    print("planned calls:", n["ident"] * 3 + n["k2pt"] + n["k2pt"] * 3 // 4 + n["enum"] * 2 + n["e4w"] + n["e4i"])


# ---------------------------------------------------------------- run
def run(part, model, workers, levels=None):
    L = json.load(open(CALLFILE, encoding="utf-8"))[part]
    if levels:
        L = [x for x in L if x.get("level") in levels]
    os.makedirs(CALLS, exist_ok=True)
    out = os.path.join(CALLS, f"{part}__{model}.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            j = json.loads(l)
            if j.get("ok") or j.get("attempt") == 2:
                done.add(j["key"])
    todo = [x for x in L if x["key"] not in done]
    print(f"{model} {part}: {len(L)} calls, {len(todo)} to run", flush=True)
    st = dict(n=0, stop=False)

    def one(x):
        if st["stop"]:
            return
        waited = 0
        for attempt in (1, 2):
            while True:
                j = C.claude(model, x["system"], x["user"])
                if j.get("is_error") and C.is_limit(j):
                    with lock, open(out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(key=x["key"], attempt=attempt, ok=False, limit=True,
                                                time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), raw=j)) + "\n")
                    if waited >= 20 * 60:
                        st["stop"] = True; print("  usage limit > 20 min: stopping", part, model, flush=True); return
                    time.sleep(300); waited += 300
                    continue
                break
            txt = j.get("result") or ""
            if x["kind"] == "yn":
                got = D.parse_yn(txt, 1)
            elif x["part"] == "e4w":
                m = re.search(r"\b(attack|normal)\b", txt, re.I); got = {1: m.group(1).lower()} if m else {}
            else:
                got = {1: txt.strip()} if txt.strip() else {}
            tf = C.tool_flags(j)
            ok = (not j.get("is_error")) and len(got) == 1
            rec = dict(key=x["key"], part=part, attempt=attempt, model_requested=model, model_served=C.served(j),
                       time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), ok=ok, call={k: v for k, v in x.items() if k not in ("user", "system")},
                       response_text=txt, answers=got, tool_flags=tf, usage=j.get("usage"), effort=C.EFFORT,
                       raw={k: v for k, v in j.items() if k != "result"})
            with lock:
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                st["n"] += 1
                if tf["num_turns"] not in (None, 1) or tf["web_search"] or tf["web_fetch"] or tf["permission_denials"]:
                    print(f"  !! TOOL/TURN FLAG {model} {x['key']} {tf}", flush=True)
            if ok:
                return

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"done {model} {part}: {st['n']} calls, {round((time.time() - t0) / 60, 1)} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("part", nargs="?"); ap.add_argument("model", nargs="?")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--levels", default=None)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        run(a.part, a.model, a.workers, a.levels.split(",") if a.levels else None)
