"""P2a deviation wrapper (written 15-12-2026, after the freeze; not part of the frozen code, frozen files are not edited).
Why: one logged response (Haiku, h1b|BATADAL|v0|2) writes end times as "YYYY-MM-DD 24:00"; the frozen parsers
p1b_analyze.parse_abs (used by p2_analyze) and p2_recount.abs_ts raise ValueError on hour 24 and stop the whole run.
What: apply protocol §2 "a line that cannot be read is dropped" to such lines only: a line whose timestamp cannot be built
is dropped (parse_abs: per line; abs_ts: returns None, so intervals() drops the line). Every other line is parsed by the
original frozen function, unchanged. Effect on that response: all its intervals are in 2014, the BATADAL truth is in
2016-2017, so its F1 is 0 under any reading of 24:00 (dropped, or next day 00:00).
usage: python p2a_score_wrap.py analyze | recount"""
import os, sys
import config

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def analyze():
    import pandas as pd
    import p1b_analyze as PB
    orig = PB.parse_abs

    def parse_abs_safe(text):
        out = []
        for line in (text or "").splitlines():
            try:
                out += orig(line)
            except ValueError:
                pass
        return out
    PB.parse_abs = parse_abs_safe
    import p2_analyze as M
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 400)
    # same sequence as the __main__ block of p2_analyze.py
    O, FO, NU = M.h1(); print(O[O.variant == "all"].to_string()); print(FO.to_string()); print(NU)
    I = M.identity(); print(I.to_string())
    E = M.enum(); print(E.to_string())
    print(M.quiz().to_string())
    print(M.k2().to_string())
    naming = {(r.ds, r.level): r.strict_pct for r in I[(I.model == "Opus") & (I.context == "all")].itertuples()}
    P = M.pipelines(naming); print(P.to_string())
    print(M.hypotheses(O, I, E, P).to_string())
    print(M.compare(O, I, E, P).to_string())
    U, Dd = M.usage(); print(U.to_string()); print(Dd.to_string())
    print(M.local_det().to_string())


def recount():
    path = os.path.join(HERE, "p2_recount.py")
    src = open(path, encoding="utf-8").read()
    a, b = "def abs_ts(s):", "def intervals(text, conv):"
    assert src.count(a) == 1 and src.count(b) == 1
    src = src.replace(a, "def _abs_ts_frozen(s):").replace(
        b, "def abs_ts(s):\n    try:\n        return _abs_ts_frozen(s)\n    except ValueError:\n        return None\n\n\n" + b)
    g = {"__name__": "__main__", "__file__": path}
    exec(compile(src, path, "exec"), g)


if __name__ == "__main__":
    {"analyze": analyze, "recount": recount}[sys.argv[1]]()
