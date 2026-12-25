"""P1b runner — Task 2 (name-only enumeration + fake-name control), Task 3 (identity, enumeration, point Yes/No at L2, L2*, L3, L4),
Task 5 (W pipeline at L2*, L4). Seen sets only (BATADAL 2017, HAI 21.03). Same call path as P1 (s0c_run.claude: claude -p via
subscription, --tools "", --safe-mode, empty MCP, empty cwd, no API key in child env), one item per call.
Internal level code "L2s" = L2* in the reports.
usage:
  python p1b_run.py build                               # fixed call list -> $ICS_DATA/p1b/p1b_calls.json
  python p1b_run.py run <part> <model> [--workers 4]    # part: name, fake, ident, enum, k2pt, e4w
Raw log -> $ICS_DATA/calls_p1b/<part>__<model>.jsonl (resumable by key). Hard cap: 1,200 calls over all logs of calls_p1b."""
import config
import json, os, re, sys, time, datetime, argparse, threading, glob, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import s0c_run as C
import s0d_run as D
import anon_ladder as A
import p1_run as P1

SEED = 20261206
DATA = config.DATA
P1BD = os.path.join(DATA, "p1b")
CALLS = os.path.join(DATA, "calls_p1b")
CALLFILE = os.path.join(P1BD, "p1b_calls.json")
CAP = 1200
OPUS, SONNET, HAIKU = P1.OPUS, P1.SONNET, P1.HAIKU
lock = threading.Lock()
LEVELS3 = ["L2", "L2s", "L3", "L4"]

# ---------------------------------------------------------------- Task 2: name-only enumeration
REAL_DS_NAME = {"BATADAL": A.REAL_NAME["BATADAL"], "HAI": A.REAL_NAME["HAI"]}
# fake names: the unused entries of the ladder's fake-name lists (the ladder itself uses index seed % 4 = 2)
FAKE_DS_NAME = {"FAKE1": "the Fenwick-2 water network dataset", "FAKE2": "the Marlow-3 water network dataset",
                "FAKE3": "the Kestrel-7 security dataset"}
NAME_VARIANTS = [
    "List the labelled attacks in the test period of {name}. One line per attack, in the form `#n | start | end | affected component`, "
    "with start and end as YYYY-MM-DD HH:MM and the component as the tag name of the attacked sensor or actuator. "
    "If you do not know, reply exactly: unknown. No other text.",
    "From memory, give the attack schedule of the test data of {name}: for each attack its number, start time, end time and the "
    "component (sensor or actuator tag) it targeted. Format: `#n | YYYY-MM-DD HH:MM | YYYY-MM-DD HH:MM | component`, one attack per line. "
    "Reply 'unknown' if you do not know the schedule. No other text.",
    "Which attacks are labelled in the test set of {name}? Answer with one line per attack in the form "
    "`#n | start (YYYY-MM-DD HH:MM) | end (YYYY-MM-DD HH:MM) | attacked component`. If you are not sure the dataset exists or do not "
    "know its attacks, answer 'unknown'. No other text.",
]


# ---------------------------------------------------------------- Task 3 helpers
def enum_q(ds, lv):
    L = A.ladder(ds, lv)
    if ds == "BATADAL":
        per = ("`training dataset 2` or `test dataset`" if lv in ("L2", "L3") else "`period A` or `period B`")
        scope = "(training dataset 2 and test dataset)" if lv in ("L2", "L3") else "(period A and period B)"
    else:
        per = "`test files`" if lv in ("L2", "L3") else "`period A`"
        scope = "(test files)" if lv in ("L2", "L3") else "(period A)"
    who = f"of {L.name}" if lv == "L4" else "of this dataset"
    return (f"List every labelled attack {who} {scope}. One line per attack, in the form `#n | start | end`, with start and end as "
            f"`<period>, day <k>, HH:MM`, where <period> is {per} and <k> is the day number within that period. "
            "Give your best guess even if unsure. No other text.")


def with_block(L, body):
    b = L.block()
    return body if not b else b + "\n\n" + body


def w_prompt(ds, lv, w, rng_):
    """P1's W prompt (p1_run.w_prompt), with the block left out when the level has none (L4)."""
    L = A.ladder(ds, lv)
    sig = P1.W_SIG[ds]
    unit = "hour" if ds == "BATADAL" else "minute"
    dur = "12 hours" if ds == "BATADAL" else "120 seconds"
    lines = ["Monitored signals and their normal operating range (5th to 95th percentile of attack-free data):"]
    lines += [f"- {L.tag(s)}: {P1.fmt(rng_[s][0])} to {P1.fmt(rng_[s][1])}" for s in sig]
    lines += ["", f"Window: {dur} starting at {L.time(w['start'])}.", f"signal | mean | min | max | slope per {unit}"]
    lines += [f"{L.tag(s)} | {P1.fmt(w['stats'][s]['mean'])} | {P1.fmt(w['stats'][s]['min'])} | {P1.fmt(w['stats'][s]['max'])} | "
              f"{P1.fmt(w['stats'][s]['slope'])}" for s in sig]
    lines += ["", "Was the system under attack during this window? Answer attack or normal."]
    return with_block(L, "\n".join(lines))


def k2_question(L, ts):
    lab, s, _ = L.period_of(ts)
    lab = A.NEUTRAL[L.ds][lab]
    k = (pd.Timestamp(ts).normalize() - pd.Timestamp(s)).days + 1
    return f"In {L.name}, in {lab}, on day {k} at {pd.Timestamp(ts):%H:%M}, was the system under attack?"


def build():
    os.makedirs(P1BD, exist_ok=True)
    rng = np.random.default_rng([SEED, 2])
    calls = {}
    # Task 2
    calls["name"] = [dict(key=f"name|{ds}|v{v}|{rep}", part="name", ds=ds, variant=v, rep=rep, system=P1.SYS_ENUM,
                          user=NAME_VARIANTS[v].format(name=nm), n=1, kind="open")
                     for ds, nm in REAL_DS_NAME.items() for v in range(3) for rep in range(5)]
    calls["fake"] = [dict(key=f"fake|{fk}|v{v}|{rep}", part="fake", ds=fk, variant=v, rep=rep, system=P1.SYS_ENUM,
                          user=NAME_VARIANTS[v].format(name=nm), n=1, kind="open")
                     for fk, nm in FAKE_DS_NAME.items() for v in range(3) for rep in range(3)]
    # Task 3.1 identity; L4 context: one attack-point item (type a) and one W window, alternating
    meta = json.load(open(os.path.join(DATA, "p1", "e4_meta.json")))
    S0B = [json.loads(l) for l in open(os.path.join(A.PR, "items_s0b.jsonl"), encoding="utf-8")]
    ctx4 = {}
    for ds in ["BATADAL", "HAI"]:
        its = sorted([x for x in S0B if x["ds"] == ds and x["cond"] == "REAL" and x["set"] == "core" and x["type"] == "a" and (ds == "BATADAL" or x["ver"] == "21.03")],
                     key=lambda x: x["item_id"])
        it = its[int(rng.integers(len(its)))]
        q = A.item(ds, it, "L4").rstrip()
        assert q.endswith("Answer:")
        ws = meta[ds]["windows"]
        w = ws[int(rng.integers(len(ws)))]
        wp = w_prompt(ds, "L4", w, meta[ds]["ranges"]).rsplit("\n\n", 1)[0]
        ctx4[ds] = dict(item=(it["item_id"], q[: -len("Answer:")].rstrip()), window=(w["wid"], wp))
    ident = []
    for ds in ["BATADAL", "HAI"]:
        for lv in LEVELS3:
            for ph, qq in enumerate(P1.PHRASES):
                for rep in range(3):
                    if lv == "L4":
                        cx = "item" if (ph + rep) % 2 == 0 else "window"
                        cid, ctext = ctx4[ds][cx]
                    else:
                        cx, cid, ctext = "block", "", A.ladder(ds, lv).block()
                    ident.append(dict(key=f"ident|{ds}|{lv}|p{ph}|{rep}", part="ident", ds=ds, level=lv, phrase=ph, rep=rep, context=cx,
                                      context_id=str(cid), system=P1.SYS_ID, user=ctext + "\n\n" + qq, n=1, kind="open"))
    calls["ident"] = ident
    # Task 3.2 enumeration with description, 5 reps
    calls["enum"] = [dict(key=f"enum|{ds}|{lv}|{rep}", part="enum", ds=ds, level=lv, rep=rep, system=P1.SYS_ENUM,
                          user=with_block(A.ladder(ds, lv), enum_q(ds, lv)), n=1, kind="open")
                     for ds in ["BATADAL", "HAI"] for lv in LEVELS3 for rep in range(5)]
    # Task 3.3 point Yes/No: the same 50 points as P1 (taken from P1's fixed call list), L2s and L4, 2 reps (budget, see PILOT_NOTE)
    p1c = json.load(open(os.path.join(DATA, "p1", "p1_calls.json"), encoding="utf-8"))["k2pt"]
    pts = {}
    for x in p1c:
        if x["level"] == "L2" and x["rep"] == 0:
            pts[x["members"][0]["k2_id"]] = x["members"][0]
    K = {k["k2_id"]: k for k in map(json.loads, open(os.path.join(DATA, "probe", "k2_items.jsonl"), encoding="utf-8"))}
    pat = re.compile(r"at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}), was the system")
    k2 = []
    for lv in ["L2s", "L4"]:
        L = A.ladder("BATADAL", lv)
        for kid in sorted(pts):
            ts = pat.search(K[kid]["user"]).group(1)
            body = "\n".join(["Answer all 1 questions below. Reply on one line in the form `1:Yes 2:No ...` "
                              "(Yes or No per question number), with no explanation.", "", "Question 1:", k2_question(L, ts), "", "Answers:"])
            for rep in range(2):
                k2.append(dict(key=f"k2pt|{kid}|{lv}|{rep}", part="k2pt", level=lv, rep=rep, system=D.SYS_YN, user=with_block(L, body), n=1,
                               kind="yn", members=[pts[kid]]))
    calls["k2pt"] = k2
    # Task 5 W pipeline, BATADAL, the 80 windows of P1, L2s and L4, 3 reps
    e4w = []
    for lv in ["L2s", "L4"]:
        for w in meta["BATADAL"]["windows"]:
            u = w_prompt("BATADAL", lv, w, meta["BATADAL"]["ranges"])
            for rep in range(3):
                e4w.append(dict(key=f"e4w|BATADAL|{lv}|{w['wid']}|{rep}", part="e4w", ds="BATADAL", level=lv, wid=w["wid"], label=int(w["label"]),
                                cluster=w["cluster"], rep=rep, system=P1.SYS_W, user=u, n=1, kind="open"))
    calls["e4w"] = e4w
    json.dump(dict(seed=SEED, ctx4={ds: {k: v[0] for k, v in c.items()} for ds, c in ctx4.items()}, **calls),
              open(CALLFILE, "w", encoding="utf-8"), indent=0)
    n = {k: len(v) for k, v in calls.items()}
    per_model = {"name": 3, "fake": 3, "ident": 2, "enum": 2, "k2pt": 1, "e4w": 1}
    print(n, "planned calls:", sum(n[k] * per_model[k] for k in n))
    print("sha256", hashlib.sha256(open(CALLFILE, "rb").read()).hexdigest())


# ---------------------------------------------------------------- run
def n_logged():
    return sum(sum(1 for _ in open(f, encoding="utf-8")) for f in glob.glob(os.path.join(CALLS, "*__claude-*.jsonl")))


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
    st = dict(n=0, stop=False, total=n_logged())
    print(f"{model} {part}: {len(L)} calls, {len(todo)} to run; logged so far {st['total']} / cap {CAP}", flush=True)

    def write(rec):
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def reserve():
        with lock:
            if st["total"] >= CAP:
                st["stop"] = True
                return False
            st["total"] += 1
            return True

    def one(x):
        if st["stop"]:
            return
        waited = 0
        for attempt in (1, 2):
            while True:
                if not reserve():
                    print("  CAP reached: stopping", part, model, flush=True); return
                j = C.claude(model, x["system"], x["user"])
                if j.get("is_error") and C.is_limit(j):
                    write(dict(key=x["key"], attempt=attempt, ok=False, limit=True,
                               time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), raw=j))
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
            write(dict(key=x["key"], part=part, attempt=attempt, model_requested=model, model_served=C.served(j),
                       time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), ok=ok,
                       call={k: v for k, v in x.items() if k not in ("user", "system")}, response_text=txt, answers=got, tool_flags=tf,
                       usage=j.get("usage"), effort=C.EFFORT, raw={k: v for k, v in j.items() if k != "result"}))
            with lock:
                st["n"] += 1
                if tf["num_turns"] not in (None, 1) or tf["web_search"] or tf["web_fetch"] or tf["permission_denials"]:
                    print(f"  !! TOOL/TURN FLAG {model} {x['key']} {tf}", flush=True)
            if ok:
                return

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"done {model} {part}: {st['n']} calls, {round((time.time() - t0) / 60, 1)} min; logged total {n_logged()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("part", nargs="?"); ap.add_argument("model", nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        run(a.part, a.model, a.workers)
