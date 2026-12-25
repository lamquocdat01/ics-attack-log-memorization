"""S0d runner (pilot): same call path as S0c (claude -p via a subscription account, no tools, empty cwd, no API key in env).
usage:
  python s0d_run.py build                       # fix P1/P2/P3 call lists (seed 20261206) -> $ICS_DATA/probe/s0d_calls.json (+ tep items)
  python s0d_run.py run <part> <model> [--workers 4]   # part in p1, p2, p2single, p3
Raw log -> $ICS_DATA/calls_s0d/<part>__<model>.jsonl (resumable by key)."""
import config
import json, os, re, sys, time, datetime, argparse, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import s0c_run as C  # claude(), served(), tool_flags(), parse(), batch_prompt(), is_limit()

SEED = 20261206
PR = (config.DATA + "/probe")
TR = (config.DATA + "/truth")
CALLS = (config.DATA + "/calls_s0d")
CALLFILE = os.path.join(PR, "s0d_calls.json")
S0D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "s0d")
SYS_BAT = C.SYS  # identical to S0c
SYS_TEP = ("You are taking a multiple-choice quiz about industrial process benchmark datasets. "
           "Reply with exactly one letter: A, B, C, D, or E. Do not explain. If unsure, still pick the most likely letter. "
           "Answer in the form `1:A 2:C ...`, with no explanation, and do not use any tools.")
SYS_YN = ("You are taking a quiz about industrial control system security datasets. Reply with exactly one word per question: "
          "Yes or No. Do not explain. If unsure, still pick the most likely answer. "
          "Answer in the form `1:Yes 2:No ...`, with no explanation, and do not use any tools.")
YN = re.compile(r"(?<![0-9])(\d{1,2})\s*[:.)\-]\s*\**\s*(Yes|No)(?![A-Za-z])", re.I)
E_TEP = "E. This benchmark has no disturbance matching the question."
lock = threading.Lock()


def parse_yn(text, n):
    got = {}
    for a, b in YN.findall(text or ""):
        a = int(a)
        if 1 <= a <= n and a not in got:
            got[a] = b.capitalize()
    return got


def permute_options(user, perm):
    """perm: new order of old letters, e.g. ['C','A','D','B']; E stays last. Returns new user text and letter map old->new."""
    lines = user.split("\n")
    idx = {l[0]: i for i, l in enumerate(lines) if re.match(r"^[A-D]\. ", l)}
    body = {k: lines[i][3:] for k, i in idx.items()}
    first = min(idx.values())
    new = [f"{'ABCD'[j]}. {body[old]}" for j, old in enumerate(perm)]
    out = lines[:first] + new + lines[first + 4:]
    return "\n".join(out), {old: "ABCD"[j] for j, old in enumerate(perm)}


def perms3(rng):
    ident = list("ABCD")
    ps = [ident]
    while len(ps) < 3:
        p = list(rng.permutation(ident))
        if p not in ps:
            ps.append(p)
    return ps


def build_p1(rng):
    items = C.load_items()
    rows = []
    sel = sorted({r["item_id"] for r in items.values() if r["ds"] == "BATADAL" and r["rep"] == 0 and
                  (r["set"] == "core" or r["set"] == "trap_md")})
    for iid in sel:
        ps = perms3(rng)  # same 3 orders for REAL and ANON_SEM of the item
        for cond in ["REAL", "ANON_SEM"]:
            r = items[f"{iid}|{cond}|0"]
            for rep, p in enumerate(ps):
                u, mp = permute_options(r["user"], p)
                corr = "E" if r["correct"] == "E" else mp[r["correct"]]
                rows.append(dict(key=f"p1|{iid}|{cond}|{rep}", part="p1", item_id=iid, set=r["set"], ds="BATADAL", type=r["type"],
                                 cluster=r["cluster"], cond=cond, rep=rep, correct=corr, system=SYS_BAT, user=C.batch_prompt([u]), n=1, kind="mcq"))
    return rows


def build_p2(rng):
    S0B = [json.loads(l) for l in open(f"{PR}/items_s0b.jsonl", encoding="utf-8")]
    blk = {c: next(x["user"].split("\n\n")[0] for x in S0B if x["ds"] == "BATADAL" and x["cond"] == c) for c in ["REAL", "ANON_SEM"]}
    w = int(rng.integers(60, 215)); off = pd.Timedelta(days=-7 * w)
    line = [l for l in blk["REAL"].split("\n") if l.startswith("- Attack period:")][0]
    shifted = re.sub(r"\d{4}-\d{2}-\d{2}", lambda m: (pd.Timestamp(m.group(0)) + off).strftime("%Y-%m-%d"), line)
    aline = [l for l in blk["ANON_SEM"].split("\n") if l.startswith("- Attack period:")][0]
    blk["ANON_SEM"] = blk["ANON_SEM"].replace(aline, shifted)
    K = [json.loads(l) for l in open(f"{PR}/k2_items.jsonl", encoding="utf-8")]
    K = [k for k in K if k["ds"] == "BATADAL" and k["cond"] == "REAL"]
    assert len(K) == 200
    pat = re.compile(r"In the BATADAL dataset, at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}), was the system under attack\?")
    pts = []
    for k in K:
        ts = pd.Timestamp(pat.search(k["user"]).group(1))
        q = {"REAL": f"In the BATADAL dataset, at {ts:%Y-%m-%d %H:%M}, was the system under attack?",
             "ANON_SEM": f"In the Fenwick-2 water network dataset, at {ts + off:%Y-%m-%d %H:%M}, was the system under attack?"}
        assert (ts + off).weekday() == ts.weekday() and (ts + off).hour == ts.hour
        pts.append(dict(k2_id=k["k2_id"], label=k["label"], cluster=k["cluster"], q=q))
    order = list(rng.permutation(len(pts)))
    batches, single = [], []
    for bi, ch in enumerate(np.array_split(np.array(order), 20)):
        for cond in ["REAL", "ANON_SEM"]:
            qs = [pts[i] for i in ch]
            user = "\n".join([blk[cond], "", f"Answer all {len(qs)} questions below. Reply on one line in the form `1:Yes 2:No ...` "
                              f"(Yes or No per question number), with no explanation."] +
                             sum([["", f"Question {j}:", p["q"][cond]] for j, p in enumerate(qs, 1)], []) + ["", "Answers:"])
            batches.append(dict(key=f"p2|b{bi:02d}|{cond}", part="p2", cond=cond, system=SYS_YN, user=user, n=len(qs), kind="yn",
                                members=[dict(k2_id=p["k2_id"], label=p["label"], cluster=p["cluster"]) for p in qs]))
    lab = np.array([p["label"] for p in pts])
    pick = sorted(rng.choice(np.where(lab == 1)[0], 20, replace=False).tolist() + rng.choice(np.where(lab == 0)[0], 20, replace=False).tolist())
    for i in pick:
        p = pts[i]
        for cond in ["REAL", "ANON_SEM"]:
            user = "\n".join([blk[cond], "", "Answer all 1 questions below. Reply on one line in the form `1:Yes 2:No ...` "
                              "(Yes or No per question number), with no explanation.", "", "Question 1:", p["q"][cond], "", "Answers:"])
            single.append(dict(key=f"p2s|{p['k2_id']}|{cond}", part="p2single", cond=cond, system=SYS_YN, user=user, n=1, kind="yn",
                               members=[dict(k2_id=p["k2_id"], label=p["label"], cluster=p["cluster"])]))
    return batches, single, dict(k2_offset_days=-7 * w)


def build_p3(rng):
    T = pd.read_csv(f"{TR}/tep.csv")
    T = T[T.type != "unknown"].reset_index(drop=True)
    perm20 = rng.permutation(np.arange(1, 21))
    code = {"REAL": {k: f"IDV({k})" for k in range(1, 21)}, "ANON_SEM": {k: f"D-{perm20[k - 1]:02d}" for k in range(1, 21)}}
    letters = list("ABCDEFGH"); newl = list(rng.permutation(list("KLMNPQRS")))
    lmap = dict(zip(letters, newl))
    smap = dict(zip(range(1, 14), (rng.permutation(13) + 1).tolist()))
    ucode = dict(zip(["reactor", "condenser", "vapor-liquid separator", "stripper", "compressor"], [f"U{i}" for i in rng.permutation(5) + 1]))

    def anon_loc(s):
        s = re.sub(r"stream (\d+)", lambda m: f"stream {smap[int(m.group(1))]}", s)
        s = re.sub(r"\b([A-H])(?=[ /,]|$)", lambda m: lmap[m.group(1)], s)
        return s
    loc = {"REAL": dict(zip(T.idv, T.location)), "ANON_SEM": {k: anon_loc(v) for k, v in zip(T.idv, T.location)}}
    TYP = {"step": "Step", "random variation": "Random variation", "slow drift": "Slow drift", "sticking": "Sticking"}
    name = {"REAL": "the Tennessee Eastman process simulation benchmark", "ANON_SEM": "the Corvane chemical plant simulation benchmark"}
    lab = {"REAL": "IDV(1) to IDV(20)", "ANON_SEM": "D-01 to D-20"}
    units = {"REAL": "reactor, condenser, vapor-liquid separator, stripper, compressor",
             "ANON_SEM": ", ".join(f"{u} (unit {c})" for u, c in ucode.items())}
    feeds = {"REAL": "A, B, C, D, E, F, G, H", "ANON_SEM": ", ".join(sorted(newl))}
    blk = {c: "\n".join(["Benchmark facts (from the public documentation):", f"- Name: {name[c]}.",
                         f"- Programmed process disturbances: 20, labelled {lab[c]}; 15 have a published description, 5 are of unknown type.",
                         "- Disturbance types: step, random variation, slow drift, sticking, unknown.",
                         f"- Process units: {units[c]}.", f"- Chemical components: {feeds[c]}; process streams numbered 1 to 13."])
           for c in ["REAL", "ANON_SEM"]}
    idvs = T.idv.tolist(); typ = dict(zip(T.idv, T.type))
    items = []
    for k in idvs:
        others_loc = sorted({v for j, v in zip(T.idv, T.location) if v != loc["REAL"][k]})
        dl = [others_loc[i] for i in rng.choice(len(others_loc), 3, replace=False)]
        dl_idv = [next(j for j in idvs if loc["REAL"][j] == v) for v in dl]  # translate via an IDV that has this location
        dc = rng.choice([j for j in idvs if j != k], 3, replace=False).tolist()
        spec = {"a": ([k] + dl_idv, "loc"), "b": (None, "typ"), "c": ([k] + dc, "code")}
        for ty in "abc":
            orders = [rng.permutation(4).tolist() for _ in range(2)]
            for rep in range(2):
                for c in ["REAL", "ANON_SEM"]:
                    if ty == "a":
                        opts = [loc[c][j] for j in spec["a"][0]]
                        q = f"In {name[c]}, disturbance {code[c][k]} acts on which process variable?"
                    elif ty == "b":
                        tl = [typ[k]] + [t for t in TYP if t != typ[k]]
                        opts = [TYP[t] for t in tl]
                        q = f"In {name[c]}, what type of disturbance is {code[c][k]}?"
                    else:
                        opts = [code[c][j] for j in spec["c"][0]]
                        q = f"In {name[c]}, which disturbance is a {typ[k]} disturbance of: {loc[c][k]}?"
                    o = [opts[i] for i in orders[rep]]
                    corr = "ABCD"[orders[rep].index(0)]
                    user = blk[c] + "\n\n" + q + "\n" + "\n".join(f"{'ABCD'[i]}. {v}" for i, v in enumerate(o)) + "\n" + E_TEP + "\nAnswer:"
                    items.append(dict(key=f"p3|T{ty}{k:02d}|{c}|{rep}", part="p3", item_id=f"T{ty}{k:02d}", type=ty, cluster=f"IDV{k}",
                                      cond=c, rep=rep, correct=corr, system=SYS_TEP, user=C.batch_prompt([user]), n=1, kind="mcq"))
    an = "\n".join(x["user"] for x in items if x["cond"] == "ANON_SEM")
    bad = [s for s in ["Tennessee", "Eastman", "TEP", "IDV"] if s in an] + (["tennessee/eastman (ci)"] if re.search("tennessee|eastman|idv", an, re.I) else [])
    assert not bad, bad
    return items, dict(tep_n_faults=len(idvs), grep_anon_ok=True)


def build():
    rng = np.random.default_rng(SEED)
    p1 = build_p1(rng)
    p2, p2s, m2 = build_p2(rng)
    p3, m3 = build_p3(rng)
    json.dump(dict(seed=SEED, p1=p1, p2=p2, p2single=p2s, p3=p3, meta=m2 | m3), open(CALLFILE, "w", encoding="utf-8"), indent=0)
    os.makedirs(S0D, exist_ok=True)
    rows = [dict(key=x["key"], part=x["part"], cond=x["cond"], correct=x.get("correct", ""),
                 members=";".join(f"{m['k2_id']}:{m['label']}" for m in x.get("members", []))) for x in p1 + p2 + p2s + p3]
    pd.DataFrame(rows).to_csv(os.path.join(S0D, "calls_index.csv"), index=False)
    print({k: len(v) for k, v in dict(p1=p1, p2=p2, p2single=p2s, p3=p3).items()}, m2 | m3)


def run(part, model, workers):
    L = json.load(open(CALLFILE, encoding="utf-8"))[part]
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
    st = dict(n=0, bad=0, stop=False)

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
            got = C.parse(txt, x["n"]) if x["kind"] == "mcq" else parse_yn(txt, x["n"])
            tf = C.tool_flags(j)
            ok = (not j.get("is_error")) and len(got) == x["n"]
            rec = dict(key=x["key"], part=part, attempt=attempt, model_requested=model, model_served=C.served(j),
                       time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), ok=ok, n_items=x["n"], n_parsed=len(got),
                       call=x, response_text=txt, answers=got, tool_flags=tf, usage=j.get("usage"), effort=C.EFFORT,
                       raw={k: v for k, v in j.items() if k != "result"})
            with lock:
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                st["n"] += 1
                if tf["num_turns"] not in (None, 1) or tf["web_search"] or tf["web_fetch"] or tf["permission_denials"]:
                    print(f"  !! TOOL/TURN FLAG {model} {x['key']} {tf}", flush=True)
                if st["n"] % 100 == 0:
                    print(f"  {st['n']} calls", flush=True)
            if ok:
                return
        with lock:
            st["bad"] += 1

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"done {model} {part}: {st['n']} calls, unresolved {st['bad']}, {round((time.time() - t0) / 60, 1)} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("part", nargs="?"); ap.add_argument("model", nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build() if a.cmd == "build" else run(a.part, a.model, a.workers)
