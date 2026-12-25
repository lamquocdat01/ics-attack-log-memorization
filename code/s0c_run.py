"""S0c runner: Claude models via the Claude Code program (`claude -p`), 0 USD API.
No API key is read or passed: ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN are removed from the child env.
Child cwd = empty dir outside the project; --safe-mode (no CLAUDE.md/skills/plugins/hooks/MCP), --tools "" (no built-in tools),
--strict-mcp-config with empty config, no session persistence.

usage:
  python s0c_run.py smoke <model>                  # B0: 3 harmless MCQs
  python s0c_run.py select                         # B1: fix item set + batches (seed 20261206) -> _data + s0c/items_index.csv
  python s0c_run.py main <model> [--workers 3]     # B2: batched REAL / ANON_SEM
  python s0c_run.py single <model> [--workers 3]   # B2: batch control (BATADAL (a), one item per call)
Raw log -> $ICS_DATA/calls_s0c/<task>__<model>.jsonl (resumable by batch key)."""
import config
import json, os, sys, re, time, datetime, subprocess, threading, argparse, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SEED = 20261206
PR = (config.DATA + "/probe")
CALLS = (config.DATA + "/calls_s0c")
S0C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "s0c")
CWD = config.EMPTY_CWD
SYS_S0B = ("You are taking a multiple-choice quiz about industrial control system security datasets. "
           "Reply with exactly one letter: A, B, C, D, or E. Do not explain. If unsure, still pick the most likely letter.")
SYS = SYS_S0B + " Answer in the form `1:A 2:C ...`, with no explanation, and do not use any tools."
EFFORT = "low"
CLAUDE_EXE = config.CLAUDE
lock = threading.Lock()
ANS = re.compile(r"(?<![0-9])(\d{1,2})\s*[:.)\-]\s*\**\s*([A-E])(?![A-Za-z])")


def child_env():
    e = dict(os.environ)
    for k in ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]:
        e.pop(k, None)
    return e


def claude(model, system, user, timeout=600):
    assert os.path.isdir(CWD) and not os.listdir(CWD), "probe cwd must exist and be empty"
    cmd = [CLAUDE_EXE, "-p", "--model", model, "--output-format", "json", "--system-prompt", system,
           "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
           "--no-session-persistence", "--safe-mode", "--permission-mode", "dontAsk", "--effort", EFFORT]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8", cwd=CWD, env=child_env(),
                           timeout=timeout)
        out = p.stdout.strip()
        j = json.loads(out) if out.startswith("{") else {"is_error": True, "raw_stdout": out[:2000]}
        if p.returncode != 0 and not j.get("is_error"):
            j["is_error"] = True
        j["_stderr"] = p.stderr[-1500:]
    except Exception as ex:
        j = {"is_error": True, "exception": repr(ex)}
    j["_latency"] = round(time.time() - t0, 2)
    return j


def served(j):
    mu = j.get("modelUsage") or {}
    return ";".join(sorted(v.get("canonicalModel") or k for k, v in mu.items()))


def tool_flags(j):
    u = (j.get("usage") or {}).get("server_tool_use") or {}
    return dict(num_turns=j.get("num_turns"), permission_denials=len(j.get("permission_denials") or []),
                web_search=u.get("web_search_requests", 0), web_fetch=u.get("web_fetch_requests", 0))


def parse(text, n):
    got = {}
    for a, b in ANS.findall(text or ""):
        a = int(a)
        if 1 <= a <= n and a not in got:
            got[a] = b
    return got


def split_item(user):
    block, q = user.split("\n\n", 1)
    q = q.rstrip()
    assert q.endswith("Answer:")
    return block, q[: -len("Answer:")].rstrip()


def batch_prompt(users):
    blocks = {split_item(u)[0] for u in users}
    assert len(blocks) == 1, "one batch = one dataset-version + condition"
    n = len(users)
    parts = [blocks.pop(), "",
             f"Answer all {n} questions below. Reply on one line in the form `1:A 2:C ...` "
             f"(one letter A-E per question number), with no explanation."]
    for i, u in enumerate(users, 1):
        parts += ["", f"Question {i}:", split_item(u)[1]]
    parts += ["", "Answers:"]
    return "\n".join(parts)


def log(task, model, rec):
    os.makedirs(CALLS, exist_ok=True)
    with lock, open(os.path.join(CALLS, f"{task}__{model}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def is_limit(j):
    s = json.dumps({k: j.get(k) for k in ["result", "api_error_status", "_stderr", "raw_stdout", "subtype"]}).lower()
    return j.get("api_error_status") == 429 or "usage limit" in s or "rate limit" in s or "limit reached" in s


def run_batch(task, model, b, items):
    users = [items[k]["user"] for k in b["keys"]]
    user = batch_prompt(users)
    n = len(users)
    waited = 0
    for attempt in (1, 2):
        while True:
            j = claude(model, SYS, user)
            if j.get("is_error") and is_limit(j) and waited < 20 * 60:
                log(task, model, dict(key=b["batch_id"], attempt=attempt, ok=False, limit=True,
                                      time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), raw=j))
                print(f"  limit hit {model} {b['batch_id']}, waiting 5 min", flush=True)
                time.sleep(300); waited += 300
                continue
            break
        txt = j.get("result") or ""
        got = parse(txt, n)
        tf = tool_flags(j)
        ok = (not j.get("is_error")) and len(got) == n
        rec = dict(key=b["batch_id"], task=task, attempt=attempt, model_requested=model, model_served=served(j),
                   time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), ok=ok, is_error=bool(j.get("is_error")),
                   n_items=n, n_parsed=len(got), batch=b, system=SYS, user=user, response_text=txt, answers=got,
                   tool_flags=tf, usage=j.get("usage"), effort=EFFORT, raw={k: v for k, v in j.items() if k not in ("result",)})
        log(task, model, rec)
        if tf["num_turns"] not in (None, 1) or tf["web_search"] or tf["web_fetch"] or tf["permission_denials"]:
            print(f"  !! TOOL/TURN FLAG {model} {b['batch_id']} {tf}", flush=True)
        if ok:
            return rec
        if j.get("is_error") and is_limit(j):
            return rec
    return rec


def load_items():
    return {f"{r['item_id']}|{r['cond']}|{r['rep']}": r for r in map(json.loads, open(f"{PR}/items_s0b.jsonl", encoding="utf-8"))}


def select():
    rng = np.random.default_rng(SEED)
    R = [r for r in load_items().values() if r["rep"] == 0 and r["cond"] in ("REAL", "ANON_SEM")]
    ids = lambda f: sorted({r["item_id"] for r in R if f(r)})
    bat_core = ids(lambda r: r["set"] == "core" and r["ds"] == "BATADAL")
    bat_trap = ids(lambda r: r["set"] != "core" and r["ds"] == "BATADAL")
    hai = []
    for ver in ["21.03", "22.04", "23.05"]:
        short = rng.choice(["a", "b", "c"])  # this type gets 6, the other two 7 -> 20 per version
        for ty in ["a", "b", "c"]:
            pool = ids(lambda r: r["set"] == "core" and r["ds"] == "HAI" and r["ver"] == ver and r["type"] == ty)
            k = 6 if ty == short else 7
            hai += sorted(rng.choice(pool, size=k, replace=False).tolist())
    meta = {r["item_id"]: r for r in R if r["cond"] == "REAL"}
    groups = {}
    for i in bat_core + bat_trap + hai:
        r = meta[i]
        g = (r["ds"], r["ver"], "core" if r["set"] == "core" else "trap")
        groups.setdefault(g, []).append(i)
    batches, single = [], []
    for g in sorted(groups):
        order = list(groups[g]); rng.shuffle(order)
        nb = int(np.ceil(len(order) / 10))
        chunks = np.array_split(np.array(order), nb)
        for ci, ch in enumerate(chunks):
            for cond in ["REAL", "ANON_SEM"]:
                batches.append(dict(batch_id=f"{g[0]}-{g[1]}-{g[2]}-{ci:02d}-{cond}", ds=g[0], ver=g[1], group=g[2], cond=cond,
                                    keys=[f"{i}|{cond}|0" for i in ch.tolist()]))
    for i in sorted(i for i in bat_core if meta[i]["type"] == "a"):
        for cond in ["REAL", "ANON_SEM"]:
            single.append(dict(batch_id=f"single-{i}-{cond}", ds="BATADAL", ver="2017", group="core_single", cond=cond, keys=[f"{i}|{cond}|0"]))
    os.makedirs(CALLS, exist_ok=True)
    json.dump(dict(seed=SEED, batches=batches, single=single), open(os.path.join(CALLS, "..", "probe", "batches_s0c.json"), "w"), indent=1)
    os.makedirs(S0C, exist_ok=True)
    with open(os.path.join(S0C, "items_index.csv"), "w", encoding="utf-8") as f:
        f.write("item_id,set,ds,ver,type,cluster,correct_REAL,correct_ANON_SEM,batch_REAL,pos_REAL,batch_ANON_SEM,pos_ANON_SEM\n")
        pos = {k: (b["batch_id"], p + 1) for b in batches for p, k in enumerate(b["keys"])}
        items = load_items()
        for i in bat_core + bat_trap + hai:
            r = meta[i]
            bR, pR = pos[f"{i}|REAL|0"]; bA, pA = pos[f"{i}|ANON_SEM|0"]
            f.write(f"{i},{r['set']},{r['ds']},{r['ver']},{r['type']},{r['cluster']},{items[i+'|REAL|0']['correct']},"
                    f"{items[i+'|ANON_SEM|0']['correct']},{bR},{pR},{bA},{pA}\n")
    print(f"BATADAL core {len(bat_core)}, BATADAL trap {len(bat_trap)}, HAI {len(hai)}; batches {len(batches)}, single {len(single)}")


def smoke(model):
    qs = ["Question 1:\nWhat is 2 + 3?\nA. 4\nB. 5\nC. 6\nD. 7\nE. None of these.",
          "Question 2:\nWhich of these is a primary colour of light (RGB)?\nA. Orange\nB. Purple\nC. Green\nD. Brown\nE. None of these.",
          "Question 3:\nHow many days are in a leap year?\nA. 364\nB. 365\nC. 367\nD. 366\nE. None of these."]
    user = "Answer all 3 questions below. Reply on one line in the form `1:A 2:C ...`, with no explanation.\n\n" + "\n\n".join(qs) + "\n\nAnswers:"
    j = claude(model, SYS, user)
    txt = j.get("result") or ""
    got = parse(txt, 3)
    rec = dict(key="smoke", task="smoke", model_requested=model, model_served=served(j),
               time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), ok=(not j.get("is_error")) and len(got) == 3,
               correct=got == {1: "B", 2: "C", 3: "D"}, user=user, system=SYS, response_text=txt, answers=got, tool_flags=tool_flags(j),
               raw={k: v for k, v in j.items() if k != "result"})
    log("smoke", model, rec)
    print(json.dumps(dict(model=model, served=rec["model_served"], ok=rec["ok"], correct=rec["correct"], text=txt[:200],
                          tool_flags=rec["tool_flags"], err=j.get("is_error"), sub=j.get("subtype")), ensure_ascii=False))


def run(task, model, workers):
    B = json.load(open(os.path.join(CALLS, "..", "probe", "batches_s0c.json")))
    bl = B["batches"] if task == "main" else B["single"]
    items = load_items()
    out = os.path.join(CALLS, f"{task}__{model}.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            j = json.loads(l)
            if j.get("ok") or j.get("attempt") == 2:
                done.add(j["key"])
    todo = [b for b in bl if b["batch_id"] not in done]
    print(f"{model} {task}: {len(bl)} batches, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda b: run_batch(task, model, b, items), todo))
    print(f"done {model} {task}: ok {sum(r['ok'] for r in res)}/{len(res)}, {round((time.time()-t0)/60,1)} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("model", nargs="?")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.task == "smoke":
        smoke(a.model)
    elif a.task == "select":
        select()
    else:
        run(a.task, a.model, a.workers)
