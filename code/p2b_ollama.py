"""P2b Task 6 — local open models on SWaT/WADI through the frozen runner p2_ollama.main(); this file only re-points it.
Run-time changes (frozen p2_ollama.py is not edited):
  - CALLFILE = $ICS_DATA/p2b/p2b_calls.json ("ollama" key list: H1a, H1b, identity L0/L4, enumeration L0/L4, quiz L0/L4 on SWAT, WADI;
    348 keys per model), CALLS = $ICS_DATA/calls_p2b/ (logs <part>_<ds>__ollama-<model>.jsonl, resumable by key);
  - CPU only: every /api/chat request gets options.num_gpu = 0 (no layer offloaded to the GPU), on top of the server being started with
    CUDA_VISIBLE_DEVICES=-1 (GPU hidden). temperature 0, seed 20261206 and the digest check (no run on mismatch) come from p2_ollama.
  - 10 determinism re-runs per model (p2_ollama.N_DET, first 10 keys).
Before starting: no claude -p process of P2b running, free RAM >= 6 GB; ollama --version is printed.
usage: python p2b_ollama.py"""
import config
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_ollama as O

O.CALLFILE = (config.DATA + "/p2b/p2b_calls.json")
O.CALLS = (config.DATA + "/calls_p2b")
_get = O.get


def get_cpu(path, body=None, timeout=1800):
    if body is not None and path == "/api/chat":
        body = dict(body); body["options"] = dict(body.get("options") or {}, num_gpu=0)
    return _get(path, body, timeout)


O.get = get_cpu

PS = ("$p=@(Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'python*' -and $_.CommandLine -match 'other_job') -or "
      "($_.Name -like 'python*' -and $_.CommandLine -match 'p2b_run') }).Count; $f=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB; \"$p $f\"")

if __name__ == "__main__":
    n, free = subprocess.run(["powershell", "-NoProfile", "-Command", PS], capture_output=True, text=True).stdout.split()
    v = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip().replace("\n", " ")
    print(f"[p2b_ollama] blocking procs={n} free RAM={float(free):.1f} GB ollama={v}", flush=True)
    if int(n) > 0 or float(free) < 6:
        print("GUARD_STOP", flush=True); sys.exit(1)
    O.main()
