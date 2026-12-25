"""P2b scoring = p2a_score_wrap.analyze() (protocol §9 amend 1: the only scoring path), pointed at the P2b logs at run time.
Nothing in the scoring functions changes; only data locations and the per-set facts the frozen code hard-codes for BATADAL/HAI:
  - p2_analyze: DSS, CALLS (calls_p2b), P1D (P2b window files), P2D (cache), OUT (temporary folder), NULL_PERIOD (+SWAT, WADI:
    the attack file, 1 s grid); logfile(): the fake-name control logs are P2a's (calls_p2; same models; no new fake calls in P2b);
  - p1b_analyze: truth() and to_real() for SWAT / WADI (truth table from load_swat_truth; one period starting on the attack file's
    first day, as for HAI);
  - p2_analyze.k2() reads only BATADAL: it is run once per set with final() mapping "BATADAL" to that set.
Two passes: (1) validation sets SWAT, WADI; (2) seen sets BATADAL, HAI re-run of the same batch (H1a, identity L2/L4).
Outputs: P2/p2b_<table>.csv (validation) and P2/p2b_seen_<table>.csv (re-run); per-response detail in $ICS_DATA/p2b/score*/.
usage: python p2b_score.py"""
import config
import restricted_facts as RF
import os, sys, re, glob, shutil, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
import anon_ladder as A
import p2b_ladder as VL
import p1b_analyze as PB
import p2_analyze as M
import p2a_score_wrap as WRAP

DATA = config.DATA
OUTP2 = os.path.join(HERE, "..", "P2")
P2CALLS = os.path.join(DATA, "calls_p2")
orig_truth, orig_to_real, orig_final = PB.truth, PB.to_real, M.final


def truth(ds, scope):
    if ds in VL.FAKE:
        T = pd.read_csv(os.path.join(DATA, "truth", f"{ds.lower()}.csv"))
        return [(pd.Timestamp(r.start), pd.Timestamp(r.end), str(r.all_points).split(";")) for r in T.itertuples()]
    return orig_truth(ds, scope)


def to_real(ds, s, lv):
    if ds in VL.FAKE:
        m = re.search(r"day\s*(\d+)\D*?(\d{1,2}):(\d{2})(?::(\d{2}))?", s, re.I)
        if not m:
            return None
        return pd.Timestamp(VL.PERIODS[ds][0][1]) + pd.Timedelta(days=int(m.group(1)) - 1, hours=int(m.group(2)), minutes=int(m.group(3)),
                                                                   seconds=int(m.group(4) or 0))
    return orig_to_real(ds, s, lv)


def logfile(part, ds, m):
    d = P2CALLS if part == "fake" else M.CALLS
    return os.path.join(d, f"{part}_{ds}__{'ollama-' + m.replace(':', '_') if m in M.LOCAL else m}.jsonl")


PB.truth, PB.to_real, M.logfile = truth, to_real, logfile
M.NULL_PERIOD.update(SWAT=(*RF.F["SWAT"]["attack_span"], "1s"), WADI=(*RF.F["WADI"]["attack_span"], "1s"))


def one_pass(dss, p1d, tag):
    tmp = os.path.join(DATA, "p2b", f"score_{tag}_out")
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    M.DSS, M.CALLS, M.P1D, M.P2D, M.OUT = dss, os.path.join(DATA, "calls_p2b"), p1d, os.path.join(DATA, "p2b", f"score_{tag}"), tmp
    os.makedirs(M.P2D, exist_ok=True)
    if tag == "val":
        WRAP.analyze()
    else:  # re-run has only H1a + identity logs: the same two scoring functions (parse_abs already wrapped by the first pass)
        assert PB.parse_abs.__name__ == "parse_abs_safe"
        M.h1(); M.identity()
        return _copy(tmp, tag)
    # Yes/No: the frozen k2() reads BATADAL only -> once per set
    ks = []
    for ds in dss:
        M.final = lambda part, d, m, _ds=ds: orig_final(part, _ds if d == "BATADAL" else d, m)
        K = M.k2()
        if len(K):
            ks.append(K.assign(ds=ds))
        M.final = orig_final
    pd.concat(ks, ignore_index=True).to_csv(os.path.join(tmp, "yesno_point.csv"), index=False) if ks else None
    _copy(tmp, tag)


def _copy(tmp, tag):
    for f in glob.glob(os.path.join(tmp, "*.csv")):
        b = os.path.basename(f)
        if b == "compare_p1_p1b.csv" or (tag == "seen" and b in ("h3h4_pipelines.csv", "h1_quiz.csv", "yesno_point.csv", "h2_enum.csv")):
            continue
        b = b.replace("hypotheses_seen", "hypotheses").replace("p2a_", "")
        shutil.copy(f, os.path.join(OUTP2, ("p2b_" if tag == "val" else "p2b_seen_") + b))


if __name__ == "__main__":
    one_pass(["SWAT", "WADI"], os.path.join(DATA, "p2b"), "val")
    one_pass(["BATADAL", "HAI"], os.path.join(DATA, "p1"), "seen")
