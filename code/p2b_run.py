"""P2b orchestration (not scoring): runs the frozen runner p2_run.run() block by block on the P2b fixed list, in the order of
the protocol: SWaT (H1a, H1b, identity, enumeration, W, I, quiz, Yes/No), WADI (same), then the seen-set re-run
(BATADAL, HAI: H1a, identity L2/L4). Frozen files are not edited; at run time only:
  - p2_run.CALLFILE / CALLS point to $ICS_DATA/p2b/p2b_calls.json and $ICS_DATA/calls_p2b/ (daily cap 3,000 counted over those
    *__claude-*.jsonl logs, as in P2a);
  - s0c_run.CLAUDE_EXE = the program given in config.py;
  - DISABLE_AUTOUPDATER=1 in the environment inherited by every claude -p child.
Before each block: claude --version must equal VERSION. (The original also checked free memory and other running jobs.)
usage: python p2b_run.py [--from-block N]"""
import config
import os, sys, json, subprocess, datetime, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["DISABLE_AUTOUPDATER"] = "1"
import s0c_run as C
import p2_run as R

VERSION = "2.1.353"
EXE = shutil.which(config.CLAUDE) or config.CLAUDE
C.CLAUDE_EXE = EXE
R.CALLFILE = (config.DATA + "/p2b/p2b_calls.json")
R.CALLS = (config.DATA + "/calls_p2b")
O, S, Hk = R.OPUS, R.SONNET, R.HAIKU
M3, M2, M1 = [O, S, Hk], [O, S], [O]
BLOCKS = []
for ds in ["SWAT", "WADI"]:
    BLOCKS += [("h1a", ds, M3), ("h1b", ds, M3), ("ident", ds, M2), ("enum", ds, M2), ("w", ds, M1), ("i", ds, M1), ("quiz", ds, M3), ("k2pt", ds, M2)]
BLOCKS += [("h1a", "BATADAL", M3), ("ident", "BATADAL", M2), ("h1a", "HAI", M3), ("ident", "HAI", M2)]


def guard():
    v = subprocess.run([EXE, "--version"], capture_output=True, text=True, env=dict(os.environ)).stdout.strip()
    return v


def main(start=0):
    print(f"[p2b_run {datetime.datetime.now():%Y-%m-%d %H:%M:%S}] exe={EXE}", flush=True)
    for bi, (part, ds, models) in enumerate(BLOCKS):
        if bi < start:
            continue
        for m in models:
            v = guard()
            print(f"[guard {datetime.datetime.now():%H:%M:%S}] block {bi} {part} {ds} {m}: claude={v}", flush=True)
            if not v.startswith(VERSION):
                print(f"VERSION_STOP: claude --version '{v}' != {VERSION}", flush=True); return
            r = R.run(part, ds, m, 4)
            if r in ("cap", "limit"):
                print(f"STOPPED ({r}) at block {bi} {part} {ds} {m}", flush=True); return
    print("ALL_CLAUDE_DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[a.index("--from-block") + 1]) if "--from-block" in a else 0)
