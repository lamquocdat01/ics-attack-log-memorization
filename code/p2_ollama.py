"""P2a Task 4 — local open models through Ollama (localhost:11434 only; not counted in the claude -p cap).
Models qwen2.5:7b, llama3.1:8b; digest must equal the P1b record (else stop, no pull, no update). temperature 0, seed 20261206.
Calls: the "ollama" key list of $ICS_DATA/p2/p2_calls.json (H1a, H1b, fake names, identity L0/L4, enumeration L0/L4, quiz L0/L4;
one generation each — deterministic settings), plus a determinism check: the first 10 keys of each model run a second time (det=True).
Raw log -> $ICS_DATA/calls_p2/<part>_<ds>__ollama-<model>.jsonl (resumable by key). Machine-time cap 7 h: stops at a block boundary.
usage: python p2_ollama.py"""
import config
import json, os, re, time, datetime, urllib.request
import s0c_run as C
import s0d_run as D

SEED = 20261206
API = "http://localhost:11434"
DIGEST = {"qwen2.5:7b": "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",
          "llama3.1:8b": "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"}
CALLS = (config.DATA + "/calls_p2")
CALLFILE = (config.DATA + "/p2/p2_calls.json")
MAX_H = 7.0
N_DET = 10


def get(path, body=None, timeout=900):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def parse(x, txt):
    if x["kind"] == "mcq":
        got = C.parse(txt, 1)
        if not got:  # bare letter answer
            mm = re.search(r"\b([A-E])\b", txt.strip()[:40]); got = {1: mm.group(1)} if mm else {}
        return got
    return {1: txt.strip()} if txt.strip() else {}


def main():
    t_start = time.time()
    tags = {m["name"]: m["digest"] for m in get("/api/tags")["models"]}
    J = json.load(open(CALLFILE, encoding="utf-8"))
    byk = {x["key"]: x for x in J["calls"]}
    keys = J["ollama"]
    os.makedirs(CALLS, exist_ok=True)
    for m, dg in DIGEST.items():
        if tags.get(m) != dg:
            print(f"STOP {m}: digest {tags.get(m)} != P1b {dg}"); continue
        blocks = {}
        for k in keys:
            x = byk[k]; blocks.setdefault((x["part"], x["ds"]), []).append(x)
        for (part, ds), L in blocks.items():
            if (time.time() - t_start) / 3600 > MAX_H:
                print(f"STOP: machine time > {MAX_H} h before block {part} {ds} {m}"); return
            out = os.path.join(CALLS, f"{part}_{ds}__ollama-{m.replace(':', '_')}.jsonl")
            done = set()
            if os.path.exists(out):
                done = {json.loads(l)["key"] for l in open(out, encoding="utf-8") if not json.loads(l).get("det")}
            todo = [x for x in L if x["key"] not in done]
            print(f"{m} {part} {ds}: {len(L)} calls, {len(todo)} to run", flush=True)
            with open(out, "a", encoding="utf-8") as f:
                for x in todo:
                    t0 = time.time()
                    r = get("/api/chat", dict(model=m, stream=False, options=dict(temperature=0, seed=SEED),
                                              messages=[dict(role="system", content=x["system"]), dict(role="user", content=x["user"])]))
                    txt = r["message"]["content"]; got = parse(x, txt)
                    f.write(json.dumps(dict(key=x["key"], part=part, attempt=1, ok=len(got) == 1, model_requested=m, model_served=m, digest=dg,
                                            time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), latency_s=round(time.time() - t0, 2),
                                            call={k: v for k, v in x.items() if k not in ("user", "system", "models")}, response_text=txt, answers=got,
                                            eval_count=r.get("eval_count"), prompt_eval_count=r.get("prompt_eval_count")), ensure_ascii=False) + "\n")
                    f.flush()
        # determinism check: first N_DET keys again
        for k in keys[:N_DET]:
            x = byk[k]
            out = os.path.join(CALLS, f"{x['part']}_{x['ds']}__ollama-{m.replace(':', '_')}.jsonl")
            if any(json.loads(l).get("det") and json.loads(l)["key"] == k for l in open(out, encoding="utf-8")):
                continue
            r = get("/api/chat", dict(model=m, stream=False, options=dict(temperature=0, seed=SEED),
                                      messages=[dict(role="system", content=x["system"]), dict(role="user", content=x["user"])]))
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(key=k, det=True, model_requested=m, digest=dg, time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                                        response_text=r["message"]["content"]), ensure_ascii=False) + "\n")
    print(f"OLLAMA_DONE {round((time.time() - t_start) / 3600, 2)} h", flush=True)


if __name__ == "__main__":
    main()
