"""Local settings, taken from environment variables, and a check that the inputs of the started script exist."""
import os, sys
DATA = os.environ.get("ICS_DATA", "data")                      # working data: truth tables, windows, call lists, logs
RESTRICTED = os.environ.get("ICS_RESTRICTED", "data/restricted")  # SWaT and WADI files obtained from the data owner
CLAUDE = os.environ.get("CLAUDE_EXE", "claude")                # Claude Code program
EMPTY_CWD = os.environ.get("ICS_EMPTY_CWD", "../empty_cwd")    # existing, empty working directory for the calls

INPUT = {  # kind: (path, what it is and where it comes from)
    "facts": (os.environ.get("ICS_FACTS", RESTRICTED + "/facts.json"), "facts from the SWaT and WADI files; fill in facts.example.json after requesting the data from iTrust"),
    "items": (DATA + "/probe/items_s0b.jsonl", "quiz items of the exploratory phase; not released"),
    "quiz2": (DATA + "/probe/k2_items.jsonl", "yes/no items of the exploratory phase; not released"),
    "calls_explore": (DATA + "/p1/p1_calls.json", "call list of the exploratory phase; not released, written by p1_run.py build"),
    "logs_p1": (DATA + "/calls_p1", "raw model responses of the exploratory phase; not released"),
    "logs_p1b": (DATA + "/calls_p1b", "raw model responses of the exploratory phase; not released"),
    "calls_seen": (DATA + "/p2/p2_calls.json", "call list of the seen sets; written by p2_run.py build"),
    "logs_seen": (DATA + "/calls_p2", "raw model responses, seen sets; not released (hashes/raw_logs.sha256)"),
    "calls_val": (DATA + "/p2b/p2b_calls.json", "call list of SWaT and WADI; written by p2b_build.py, holds values derived from restricted data"),
    "logs_val": (DATA + "/calls_p2b", "raw model responses, SWaT and WADI; not released (hashes/raw_logs.sha256)"),
}
NEEDS = {
    "p1_run.py": ["quiz2"], "p1b_run.py": ["items", "calls_explore"], "p2_run.py": ["items", "calls_explore"], "s0c_run.py": ["items"], "s0d_run.py": ["items", "quiz2"],
    "p1_analyze.py": ["logs_p1"], "p1b_analyze.py": ["logs_p1b"], "p2_ollama.py": ["calls_seen"], "p2_test.py": ["items", "calls_seen"], "test_anon_ladder.py": ["items"],
    "p2_analyze.py": ["logs_seen"], "p2a_score_wrap.py": ["logs_seen"], "p2_recount.py": ["calls_seen", "logs_seen"],
    "p2b_ladder.py": ["facts"], "p2b_build.py": ["facts", "items", "calls_seen"], "p2b_test.py": ["facts", "calls_val"], "p2b_run.py": ["facts", "calls_val"], "p2b_ollama.py": ["facts", "calls_val"],
    "p2b_score.py": ["facts", "logs_val"], "p2b_recount.py": ["facts", "calls_val", "logs_val"], "p3_prompts.py": ["facts"], "p3_recount.py": ["facts", "logs_seen", "logs_val"],
    "p4_analyze.py": ["facts", "logs_seen", "logs_val"], "p4_recount.py": ["facts", "logs_seen", "logs_val"],
}


def check(kinds, who):
    miss = [k for k in kinds if not os.path.exists(INPUT[k][0])]
    if miss:
        sys.exit(f"{who} stops: input missing. This script does not run from the repository alone (see README.md).\n" + "\n".join(f"  - {INPUT[k][0]}: {INPUT[k][1]}" for k in miss))


_main = os.path.basename(getattr(sys.modules.get("__main__"), "__file__", None) or "")
check(NEEDS.get(_main, []), _main)
