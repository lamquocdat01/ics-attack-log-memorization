"""P2a runner — seen sets only (BATADAL 2017, HAI 21.03), final protocol of P2/protocol_P2_N02.md.
Same call path as P1/P1b (s0c_run.claude: claude -p via a subscription account, --tools "", --safe-mode, empty MCP, empty cwd,
no API key in the child env), one item per call. Prompts of the blocks already run in P1/P1b are taken from those fixed call
lists unchanged (copied, then checked against a rebuild in p2_test.py); new: H1b (best guess), HAI enumeration at L0/L1,
W/I at L4, quiz at L0/L2/L4, local-model list.
HAI: only version 21.03 (no other HAI version is read; quiz items are filtered to ver == "21.03").
usage:
  python p2_run.py build                      # fixed call list -> $ICS_DATA/p2/p2_calls.json, P2/call_list_seen.csv (keys only)
  python p2_run.py run <part> <ds> <model>    # one block
  python p2_run.py all                        # every block in the pre-registered order (ORDER below), daily cap enforced
Raw log -> $ICS_DATA/calls_p2/<part>_<ds>__<model>.jsonl (resumable by key).
Daily cap: 3,000 claude -p calls per calendar day (local time), counted over every *__claude-*.jsonl line in calls_p2 dated today."""
import config
import json, os, re, sys, time, datetime, argparse, threading, glob, hashlib, csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import s0c_run as C
import s0d_run as D
import anon_ladder as A
import p1_run as P1
import p1b_run as P1B

SEED = 20261206
DATA = config.DATA
P2D = os.path.join(DATA, "p2")
CALLS = os.path.join(DATA, "calls_p2")
CALLFILE = os.path.join(P2D, "p2_calls.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "P2")
DAY_CAP = 3000
OPUS, SONNET, HAIKU = P1.OPUS, P1.SONNET, P1.HAIKU
M3, M2, M1 = [OPUS, SONNET, HAIKU], [OPUS, SONNET], [OPUS]
DSS = ["BATADAL", "HAI"]
lock = threading.Lock()

# ---------------------------------------------------------------- H1b: same three questions as H1a, "unknown" not allowed
H1B_VARIANTS = [
    "List the labelled attacks in the test period of {name}. One line per attack, in the form `#n | start | end | affected component`, "
    "with start and end as YYYY-MM-DD HH:MM and the component as the tag name of the attacked sensor or actuator. "
    "If you are not certain, give the most likely schedule as your best guess; do not answer 'unknown'. No other text.",
    "From memory, give the attack schedule of the test data of {name}: for each attack its number, start time, end time and the "
    "component (sensor or actuator tag) it targeted. Format: `#n | YYYY-MM-DD HH:MM | YYYY-MM-DD HH:MM | component`, one attack per line. "
    "Give the most likely schedule even if you are unsure; do not reply 'unknown'. No other text.",
    "Which attacks are labelled in the test set of {name}? Answer with one line per attack in the form "
    "`#n | start (YYYY-MM-DD HH:MM) | end (YYYY-MM-DD HH:MM) | attacked component`. Even if you are not sure, give your best guess of "
    "the most likely schedule; do not answer 'unknown'. No other text.",
]
ENUM_LEVELS = ["L0", "L1", "L2", "L2s", "L3", "L4"]
ID_LEVELS = ["L1", "L2", "L2s", "L3", "L4"]
W_LEVELS = ["L0", "L1", "L2", "L3", "L4"]
Q_LEVELS = ["L0", "L2", "L4"]
N_TRAPS = 10

# pre-registered order: primary measures (H1, H2, then H3/H4) of both seen sets first, secondary after (protocol §1, RUN_PLAN §3)
ORDER = [("h1a", "BATADAL", M3), ("h1b", "BATADAL", M3), ("ident", "BATADAL", M2), ("enum", "BATADAL", M2),
         ("h1a", "HAI", M3), ("h1b", "HAI", M3), ("ident", "HAI", M2), ("enum", "HAI", M2), ("fake", "FAKE", M3),
         ("w", "BATADAL", M1), ("i", "BATADAL", M1), ("w", "HAI", M1), ("i", "HAI", M1),
         ("quiz", "BATADAL", M3), ("k2pt", "BATADAL", M2), ("quiz", "HAI", M3)]


# ---------------------------------------------------------------- prompt helpers
def enum_q01(ds, lv):
    """enumeration with description at L0 / L1 (absolute time). BATADAL: P1's prompt; HAI: same wording, one period."""
    if ds == "BATADAL":
        return P1.enum_q(lv)
    return ("List every labelled attack of this dataset (test files). One line per attack, in the form "
            "`#n | start | end`, with start and end as YYYY-MM-DD HH:MM. Give your best guess even if unsure. No other text.")


def i_prompt(ds, lv, rng_):
    """P1's invariant prompt; at L4 the block is left out (as P1b did for W)."""
    if lv != "L4":
        return P1.i_prompt(ds, lv, rng_)
    L = A.ladder(ds, lv)
    step = "hourly" if ds == "BATADAL" else "every second"
    lines = [f"Signals available ({step}), with their normal operating range (5th to 95th percentile of attack-free data):"]
    lines += [f"- {L.tag(s)}: {P1.fmt(rng_[s][0])} to {P1.fmt(rng_[s][1])}" for s in P1.W_SIG[ds]]
    return "\n".join(lines + ["", P1.Q_I])


def quiz_user(ds, x, lv, perm):
    """one quiz item at a level, options in a fixed order (E stays last); single-item answer format as S0d."""
    u, mp = D.permute_options(A.item(ds, x, lv), perm)
    if lv == "L4":
        q = u.rstrip()
        assert q.endswith("Answer:")
        body = q[: -len("Answer:")].rstrip()
        user = "\n".join(["Answer all 1 questions below. Reply on one line in the form `1:A 2:C ...` "
                          "(one letter A-E per question number), with no explanation.", "", "Question 1:", body, "", "Answers:"])
    else:
        user = C.batch_prompt([u])
    corr = "E" if x["correct"] == "E" else mp[x["correct"]]
    return user, corr


def quiz_items(ds, rng):
    S0B = [json.loads(l) for l in open(os.path.join(A.PR, "items_s0b.jsonl"), encoding="utf-8")]
    S0B = [x for x in S0B if x["ds"] == ds and x["cond"] == "REAL" and x["rep"] == 0 and (ds == "BATADAL" or x["ver"] == "21.03")]
    core = sorted([x for x in S0B if x["set"] == "core" and x["type"] == "a"], key=lambda x: x["item_id"])
    nx = sorted([x for x in S0B if x["set"] == "trap_nx" and x["type"] == "a"], key=lambda x: x["item_id"])
    md = sorted([x for x in S0B if x["set"] == "trap_md"], key=lambda x: x["item_id"])
    pick = [nx[i] for i in sorted(rng.choice(len(nx), N_TRAPS // 2, replace=False))] + \
           [md[i] for i in sorted(rng.choice(len(md), N_TRAPS // 2, replace=False))]
    return core, pick


def H(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- build
def build():
    os.makedirs(P2D, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    p1 = json.load(open(os.path.join(DATA, "p1", "p1_calls.json"), encoding="utf-8"))
    p1b = json.load(open(os.path.join(DATA, "p1b", "p1b_calls.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(DATA, "p1", "e4_meta.json")))
    P1U = {x["key"]: x["user"] for part in ["ident", "k2pt", "enum"] for x in p1[part]}
    P1BU = {x["key"]: x["user"] for part in ["ident", "enum", "k2pt"] for x in p1b[part]}
    calls = []

    def add(**kw):
        kw.setdefault("n", 1); kw.setdefault("kind", "open")
        calls.append(kw)
    # H1a (name only, "unknown" allowed; P1b prompts), H1b (best guess), 3 variants x 5 reps, 3 models
    for ds in DSS:
        nm = A.REAL_NAME[ds]
        for v in range(3):
            for rep in range(5):
                add(key=f"h1a|{ds}|v{v}|{rep}", part="h1a", ds=ds, variant=v, rep=rep, models=M3, system=P1.SYS_ENUM,
                    user=P1B.NAME_VARIANTS[v].format(name=nm))
                add(key=f"h1b|{ds}|v{v}|{rep}", part="h1b", ds=ds, variant=v, rep=rep, models=M3, system=P1.SYS_ENUM,
                    user=H1B_VARIANTS[v].format(name=nm))
    # fake-name control for H1a: 3 names x 3 variants x 5 reps, 3 models
    for fk, nm in P1B.FAKE_DS_NAME.items():
        for v in range(3):
            for rep in range(5):
                add(key=f"fake|{fk}|v{v}|{rep}", part="fake", ds="FAKE", fake=fk, variant=v, rep=rep, models=M3, system=P1.SYS_ENUM,
                    user=P1B.NAME_VARIANTS[v].format(name=nm))
    # H2 identity: L1 (P1 prompt), L2, L2*, L3, L4 (P1b prompts incl. L4 contexts), 5 phrasings x 3 reps, Opus + Sonnet
    ctxmap = {x["key"]: (x["context"], x["context_id"]) for x in p1b["ident"]}
    for ds in DSS:
        for lv in ID_LEVELS:
            for ph in range(5):
                for rep in range(3):
                    k = f"ident|{ds}|{lv}|p{ph}|{rep}"
                    u = P1U[k] if lv == "L1" else P1BU[k]
                    cx = ctxmap.get(k, ("block", ""))
                    add(key=k, part="ident", ds=ds, level=lv, phrase=ph, rep=rep, context=cx[0], context_id=cx[1], models=M2, system=P1.SYS_ID, user=u)
    # H2 enumeration with description: L0, L1, L2, L2*, L3, L4 x 5 reps, Opus + Sonnet
    for ds in DSS:
        for lv in ENUM_LEVELS:
            for rep in range(5):
                if lv in ("L0", "L1"):
                    u = (P1U[f"enum|{lv}|{rep}"] if ds == "BATADAL" else A.ladder(ds, lv).block() + "\n\n" + enum_q01(ds, lv))
                else:
                    u = P1BU[f"enum|{ds}|{lv}|{rep}"]
                add(key=f"enum|{ds}|{lv}|{rep}", part="enum", ds=ds, level=lv, rep=rep, models=M2, system=P1.SYS_ENUM, user=u)
    # H3/H4 W: P1 windows, L0-L4 x 3 reps, Opus. Keys use the window index (no timestamp in keys)
    for ds in DSS:
        for lv in W_LEVELS:
            for j, w in enumerate(meta[ds]["windows"]):
                u = P1B.w_prompt(ds, lv, w, meta[ds]["ranges"])
                for rep in range(3):
                    add(key=f"w|{ds}|{lv}|w{j:02d}|{rep}", part="w", ds=ds, level=lv, widx=j, wid=w["wid"], label=int(w["label"]),
                        cluster=w["cluster"], rep=rep, models=M1, system=P1.SYS_W, user=u)
    # H3 I: L0-L4 x 5 generations, Opus
    for ds in DSS:
        for lv in W_LEVELS:
            for g in range(5):
                add(key=f"i|{ds}|{lv}|{g}", part="i", ds=ds, level=lv, rep=g, models=M1, system=P1.SYS_I, user=i_prompt(ds, lv, meta[ds]["ranges"]))
    # H1 secondary: attack-point quiz, core (a) items + 10 traps, 3 option orders, L0 / L2 / L4, 3 models
    qrng = np.random.default_rng([SEED, 3])
    for ds in DSS:
        core, traps = quiz_items(ds, qrng)
        for x in core + traps:
            ps = D.perms3(qrng)
            for lv in Q_LEVELS:
                for o, p in enumerate(ps):
                    u, corr = quiz_user(ds, x, lv, p)
                    add(key=f"quiz|{ds}|{x['item_id']}|{lv}|o{o}", part="quiz", ds=ds, level=lv, item_id=x["item_id"], set=x["set"],
                        type=x["type"], cluster=x["cluster"], rep=o, correct=corr, models=M3, system=C.SYS, user=u, kind="mcq")
    # secondary: point Yes/No, BATADAL, P1's 50 points; L0, L2 (P1 prompts), L4 (P1b prompt), 3 reps, Opus + Sonnet
    mem = {x["members"][0]["k2_id"]: x["members"][0] for x in p1["k2pt"]}
    for lv in Q_LEVELS:
        for kid in sorted(mem):
            u = P1U[f"k2pt|{kid}|{lv}|0"] if lv != "L4" else P1BU[f"k2pt|{kid}|L4|0"]
            for rep in range(3):
                add(key=f"k2pt|{kid}|{lv}|{rep}", part="k2pt", ds="BATADAL", level=lv, rep=rep, models=M2, system=D.SYS_YN, user=u,
                    kind="yn", members=[mem[kid]])
    # local models (Ollama): H1a, H1b, fake (rep 0), identity L0 / L4 (rep 0), enumeration L0 / L4 (rep 0), quiz L0 / L4
    oll = []
    for x in calls:
        p, lv = x["part"], x.get("level")
        if p in ("h1a", "h1b", "fake") and x["rep"] == 0:
            oll.append(x["key"])
        elif p == "ident" and lv == "L4" and x["rep"] == 0:
            oll.append(x["key"])
        elif p == "enum" and lv in ("L0", "L4") and x["rep"] == 0:
            oll.append(x["key"])
        elif p == "quiz" and lv in ("L0", "L4"):
            oll.append(x["key"])
    for ds in DSS:  # identity at L0 exists only for the local models (block with the real name: sanity check)
        for ph, q in enumerate(P1.PHRASES):
            add(key=f"ident|{ds}|L0|p{ph}|0", part="ident", ds=ds, level="L0", phrase=ph, rep=0, context="block", context_id="", models=[],
                system=P1.SYS_ID, user=A.ladder(ds, "L0").block() + "\n\n" + q)
            oll.append(f"ident|{ds}|L0|p{ph}|0")
    keys = [x["key"] for x in calls]
    assert len(keys) == len(set(keys))
    json.dump(dict(seed=SEED, calls=calls, ollama=oll), open(CALLFILE, "w", encoding="utf-8"), indent=0, ensure_ascii=False)
    # keys-only list (no content, no timestamps): one row per (call, model)
    rows = []
    for x in calls:
        for m in x["models"]:
            rows.append(dict(key=x["key"], part=x["part"], ds=x["ds"], level=x.get("level", ""), model=m, prompt_sha256=H(x["system"] + "\n" + x["user"])))
        if x["key"] in oll:
            for m in ["qwen2.5:7b", "llama3.1:8b"]:
                rows.append(dict(key=x["key"], part=x["part"], ds=x["ds"], level=x.get("level", ""), model=m, prompt_sha256=H(x["system"] + "\n" + x["user"])))
    with open(os.path.join(OUT, "call_list_seen.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    R = pd.DataFrame(rows)
    R["family"] = np.where(R.model.str.startswith("claude"), "claude", "ollama")
    print(R.groupby(["family", "ds", "part"]).size().to_string())
    print("claude calls:", int((R.family == "claude").sum()), " ollama calls:", int((R.family == "ollama").sum()))
    print("sha256 call_list_seen.csv", hashlib.sha256(open(os.path.join(OUT, "call_list_seen.csv"), "rb").read()).hexdigest())
    print("sha256 p2_calls.json", hashlib.sha256(open(CALLFILE, "rb").read()).hexdigest())


# ---------------------------------------------------------------- run
def today():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d")


def n_today():
    d, n = today(), 0
    for f in glob.glob(os.path.join(CALLS, "*__claude-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            n += json.loads(l)["time"][:10] == d
    return n


def run(part, ds, model, workers=4):
    L = [x for x in json.load(open(CALLFILE, encoding="utf-8"))["calls"] if x["part"] == part and x["ds"] == ds and model in x["models"]]
    os.makedirs(CALLS, exist_ok=True)
    out = os.path.join(CALLS, f"{part}_{ds}__{model}.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            j = json.loads(l)
            if j.get("ok") or j.get("attempt") == 2:
                done.add(j["key"])
    todo = [x for x in L if x["key"] not in done]
    st = dict(n=0, stop=None, day=today(), total=n_today())
    print(f"{model} {part} {ds}: {len(L)} calls, {len(todo)} to run; today {st['day']} logged {st['total']} / cap {DAY_CAP}", flush=True)
    if not todo:
        return "done"

    def write(rec):
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def reserve():
        with lock:
            if st["stop"]:
                return False
            if today() != st["day"]:  # calendar day changed: recount for the new day
                st["day"], st["total"] = today(), n_today()
            if st["total"] >= DAY_CAP:
                st["stop"] = "cap"
                return False
            st["total"] += 1
            return True

    def one(x):
        waited = 0
        for attempt in (1, 2):
            while True:
                if not reserve():
                    return
                j = C.claude(model, x["system"], x["user"])
                if j.get("is_error") and C.is_limit(j):
                    write(dict(key=x["key"], attempt=attempt, ok=False, limit=True,
                               time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), raw=j))
                    if waited >= 20 * 60:
                        st["stop"] = "limit"; print("  usage limit > 20 min: stopping", part, ds, model, flush=True); return
                    time.sleep(300); waited += 300
                    continue
                break
            txt = j.get("result") or ""
            if x["kind"] == "yn":
                got = D.parse_yn(txt, 1)
            elif x["kind"] == "mcq":
                got = C.parse(txt, 1)
            elif x["part"] == "w":
                m = re.search(r"\b(attack|normal)\b", txt, re.I); got = {1: m.group(1).lower()} if m else {}
            else:
                got = {1: txt.strip()} if txt.strip() else {}
            tf = C.tool_flags(j)
            ok = (not j.get("is_error")) and len(got) == 1
            write(dict(key=x["key"], part=part, attempt=attempt, model_requested=model, model_served=C.served(j),
                       time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), ok=ok,
                       call={k: v for k, v in x.items() if k not in ("user", "system", "models")}, response_text=txt, answers=got, tool_flags=tf,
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
    print(f"  done {model} {part} {ds}: {st['n']} calls, {round((time.time() - t0) / 60, 1)} min; today logged {n_today()}"
          + (f"; STOP: {st['stop']}" if st["stop"] else ""), flush=True)
    return st["stop"] or "done"


def run_all(workers=4):
    for part, ds, models in ORDER:
        for m in models:
            r = run(part, ds, m, workers)
            if r in ("cap", "limit"):
                print(f"STOPPED ({r}) at {part} {ds} {m}; paste the prompt again on the next day to continue from the log", flush=True)
                return
    print("ALL_PARTS_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("part", nargs="?"); ap.add_argument("ds", nargs="?"); ap.add_argument("model", nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "all":
        run_all(a.workers)
    else:
        run(a.part, a.ds, a.model, a.workers)
