"""P1 — anonymisation ladder L0–L3 (protocol) for BATADAL and HAI 21.03 (seen sets only).

Levels
  L0     real: real name, real tags, real absolute time, full structure.
  L1     semantic: fake name, tag codes that keep device type + process, absolute time shifted into the past
         (whole weeks, keeps hour and weekday), full structure (exact counts) with new codes.
  L1rel  diagnostic for the date-anchor split (E2b): L1 but time given only as "day k, hh:mm" of each period.
  L2     semantic + blurred: as L1rel, plus coarse structure (ranges instead of exact counts).
  L3     plain: fake name, meaningless codes S<nn>, time and structure as L2.
  L2s    (P1b, "L2*") L2 + neutral period labels ("period A/B") + one generic process sentence (no industry, no device counts,
         no dataset-specific roles); fake name without domain word.
  L4     (P1b) no "Dataset facts" block at all; plain codes S<nn> as L3; relative time with neutral period labels.

API
  ladder(ds, level, seed)                -> Ladder object (consistent maps for one run)
  L.block()                              -> "Dataset facts" block
  L.text(s)                              -> transform any text that uses real names / tags / timestamps
  L.tag(t), L.time(ts)                   -> one tag / one timestamp
  transform(ds, text, level, seed)       -> L.text(text) (one-call form)
Seen sets only; SWaT and WADI are in p2b_ladder.py."""
import config
import json, re
import numpy as np, pandas as pd

SEED = 20261206
PR = (config.DATA + "/probe")
LEVELS = ["L0", "L1", "L1rel", "L2", "L3", "L2s", "L4"]
FAKE = {"BATADAL": ["Fenwick-2 water network", "Marlow-3 water network", "Tarnby-5 water network", "Elsworth-1 water network"],
        "HAI": ["Osprey-4 security", "Kestrel-7 security", "Harrier-2 security", "Merlin-9 security"]}
REAL_NAME = {"BATADAL": "the BATADAL dataset", "HAI": "the HAI security dataset (version 21.03)"}
NAME_PAT = {"BATADAL": r"batadal|battle of the attack detection|c-town|ctown", "HAI": r"\bhai\b|hil-based augmented|hai[- ]?\d"}
REAL_YEARS = {"BATADAL": ["2016", "2017"], "HAI": ["2020", "21.03"]}
# periods: (label, start, end inclusive date) — from the public documentation (S0b REAL blocks)
PERIODS = {"BATADAL": [("training dataset 2", "2016-07-04", "2016-12-25"), ("test dataset", "2017-01-04", "2017-04-01")],
           "HAI": [("test files", "2020-07-07", "2020-07-31")]}
HAI_EXTRA = {  # 21.03 columns absent from the S0b map: (process, type) -> code
    "P2_ASD": ("P2", "ASD", "P2_ASD_B"), "P2_AutoGO": ("P2", "AGO", "P2_AGO_B"), "P2_CO_rpm": ("P2", "CTL", "P2_CTL_B"),
    "P2_HILout": ("P2", "HIL", "P2_HIL_A"), "P2_MSD": ("P2", "MSD", "P2_MSD_B"), "P2_SIT02": ("P2", "SIT", "P2_SIT_B"),
    "P2_VXT02": ("P2", "VIB", "P2_VIB_C"), "P2_VXT03": ("P2", "VIB", "P2_VIB_D"), "P2_VYT02": ("P2", "VIB", "P2_VIB_E"),
    "P2_VYT03": ("P2", "VIB", "P2_VIB_F"), "P3_LH": ("P3", "LSPH", "P3_LSPH_B"), "P3_LL": ("P3", "LSPL", "P3_LSPL_B")}
BATADAL_COLS = (["L_T%d" % i for i in range(1, 8)] + sum([["F_PU%d" % i, "S_PU%d" % i] for i in range(1, 12)], []) + ["F_V2", "S_V2"] +
                ["P_J280", "P_J269", "P_J300", "P_J256", "P_J289", "P_J415", "P_J302", "P_J306", "P_J307", "P_J317", "P_J14", "P_J422"])
DS_KEY = {"BATADAL": 1, "HAI": 2}
# P1b: neutral period labels for L2s / L4 (original label -> neutral)
NEUTRAL = {"BATADAL": {"training dataset 2": "period A", "test dataset": "period B"}, "HAI": {"test files": "period A"}}
GENERIC_PROCESS = "- Process: one industrial process monitored by sensors and actuators."
ALIASES = {"P1_PP04_SP": "P1_PP04SP"}  # same physical tag, spelling differs between HAI versions -> same code


def _maps():
    d = json.load(open(f"{PR}/anon_sem_map.json", encoding="utf-8"))
    return d["sem_map"], d["class"]


def hai_cols():
    import gzip
    c = gzip.open((config.DATA + "/raw/hai/hai2103_test1.csv.gz"), "rt").readline().strip().split(",")
    return [x for x in c if x != "time" and not x.startswith("attack")]


class Ladder:
    def __init__(self, ds, level, seed=SEED):
        assert ds in FAKE and level in LEVELS
        self.ds, self.level, self.seed = ds, level, seed
        rng = np.random.default_rng([seed, DS_KEY[ds]])
        self.fake = FAKE[ds][seed % len(FAKE[ds])]
        self.offset = pd.Timedelta(days=-7 * int(rng.integers(110, 215)))  # 2.1–4.1 years into the past
        sem, cls = _maps()
        self.cls = {}
        if ds == "BATADAL":
            self.cols = BATADAL_COLS
            jl = list("ABCDEFGHIJKL"); rng.shuffle(jl)
            m = {}
            for c in self.cols:
                if c.startswith("L_T"):
                    m[c] = sem[c]; self.cls[c] = ("", "LIT")
                elif c.startswith(("F_PU", "S_PU")):
                    m[c] = sem[c[2:]] + ("_FLOW" if c[0] == "F" else "_RUN"); self.cls[c] = ("", "PMP")
                elif c in ("F_V2", "S_V2"):
                    m[c] = sem["V2"] + ("_FLOW" if c[0] == "F" else "_RUN"); self.cls[c] = ("", "VLV")
                else:
                    m[c] = "PIT_J" + jl.pop(); self.cls[c] = ("", "PIT")
            for c in ["PU%d" % i for i in range(1, 12)] + ["V2"]:  # bare names used in quiz items
                m[c] = sem[c]; self.cls[c] = ("", cls[c][1])
        else:
            self.cols = hai_cols()
            m = {}
            for c in self.cols:
                if c in sem:
                    m[c] = sem[c]; self.cls[c] = (cls[c][0], cls[c][1])
                else:
                    p, t, code = HAI_EXTRA[c]; m[c] = code; self.cls[c] = (p, t)
            for c in sem:  # tags of other HAI versions (used as quiz distractors) must be renamed too
                if re.match(r"P[1-4]_", c) and c not in m:
                    m[c] = sem[c]; self.cls[c] = (cls[c][0], cls[c][1])
        self.sem = m
        allt = sorted(m)
        perm = rng.permutation(len(allt))
        w = 2 if ds == "BATADAL" else 3
        self.plain = {t: "S%0*d" % (w, int(perm[i]) + 1) for i, t in enumerate(allt)}
        self.tagmap = {"L0": None, "L1": m, "L1rel": m, "L2": m, "L3": self.plain, "L2s": m, "L4": self.plain}[level]
        self._re = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, sorted(m, key=len, reverse=True))) + r")(?![A-Za-z0-9_])")

    # ----- names, tags, time
    @property
    def name(self):
        if self.level == "L0":
            return REAL_NAME[self.ds]
        if self.level in ("L2s", "L4"):
            return f"the {self.fake.split(' ')[0]} dataset"
        return f"the {self.fake} dataset" + (" (release R1)" if self.ds == "HAI" else "")

    def tag(self, t):
        return t if self.tagmap is None else self.tagmap[t]

    def period_of(self, ts):
        ts = pd.Timestamp(ts)
        P = PERIODS[self.ds]
        cand = [p for p in P if pd.Timestamp(p[1]) <= ts.normalize()]
        return cand[-1] if cand else P[0]

    def rel(self, ts):
        ts = pd.Timestamp(ts)
        lab, s, _ = self.period_of(ts)
        k = (ts.normalize() - pd.Timestamp(s)).days + 1
        if self.level in ("L2s", "L4"):
            lab = NEUTRAL[self.ds][lab]
        return f"{lab}, day {k}, {ts:%H:%M}"

    def time(self, ts, fmt="%Y-%m-%d %H:%M"):
        ts = pd.Timestamp(ts)
        if self.level == "L0":
            return ts.strftime(fmt)
        if self.level == "L1":
            return (ts + self.offset).strftime(fmt)
        return self.rel(ts)

    # ----- block
    def block(self):
        if self.level == "L4":
            return ""
        f = getattr(self, "_block_" + self.ds.lower())
        return "\n".join(["Dataset facts (from the public documentation):"] + f())

    def _dates(self, s, e):
        if self.level == "L0":
            return s, e
        o = self.offset
        return (pd.Timestamp(s) + o).strftime("%Y-%m-%d"), (pd.Timestamp(e) + o).strftime("%Y-%m-%d")

    def _block_batadal(self):
        lv = self.level
        (l1, s1, e1), (l2, s2, e2) = PERIODS["BATADAL"]
        n1 = (pd.Timestamp(e1) - pd.Timestamp(s1)).days + 1; n2 = (pd.Timestamp(e2) - pd.Timestamp(s2)).days + 1
        L = [f"- Name: {self.name}."]
        if lv == "L2s":
            return L + ["- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.",
                        "- Attack period: two periods, period A of about 6 months and period B of about 3 months; "
                        "times are given as period, day number within that period and hh:mm.",
                        GENERIC_PROCESS,
                        "- Tag names: LIT_<letter> = tank level; PMP_<letter> = pump; VLV_<letter> = valve; "
                        "suffix _FLOW = flow, _RUN = on/off status; PIT_J<letter> = junction pressure."]
        if lv in ("L0", "L1", "L1rel"):
            L.append("- Labelled attacks: 14, numbered #1 to #14 in chronological order of start time.")
            if lv == "L1rel":
                L.append(f"- Attack period: training dataset 2 covers days 1 to {n1} of its period (attacks #1 to #7); test dataset covers days 1 to {n2} "
                         "of its period (attacks #8 to #14). Times are given as day number within each period and hh:mm.")
            else:
                a, b = self._dates(s1, e1); c, d = self._dates(s2, e2)
                L.append(f"- Attack period: training dataset 2 covers {a} to {b} (attacks #1 to #7); test dataset covers {c} to {d} (attacks #8 to #14).")
            L.append("- Processes: one water distribution network with 7 tanks, 11 pumps and 1 valve; hourly time step.")
            if lv == "L0":
                L.append("- Tag names: L_T<n> = tank level (L_T1 to L_T7); PU<n> = pump (PU1 to PU11); V2 = valve.")
            else:
                L.append("- Tag names: LIT_<letter> = tank level (LIT_A to LIT_G); PMP_<letter> = pump (PMP_A to PMP_K); VLV_A = valve.")
            L.append("- Suffixes: none.")
        else:
            L.append("- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.")
            L.append("- Attack period: two periods, a training dataset 2 of about 6 months and a test dataset of about 3 months; "
                     "times are given as day number within each period and hh:mm.")
            L.append("- Processes: one water distribution network with 5-10 tanks, 10-15 pumps and 1-3 valves; hourly time step.")
            if lv == "L2":
                L.append("- Tag names: LIT_<letter> = tank level; PMP_<letter> = pump; VLV_<letter> = valve; "
                         "suffix _FLOW = flow, _RUN = on/off status; PIT_J<letter> = junction pressure.")
            else:
                L.append("- Tag names: S<number> = a sensor or actuator signal (type not disclosed).")
        return L

    def _block_hai(self):
        lv = self.level
        lab, s, e = PERIODS["HAI"][0]
        n = (pd.Timestamp(e) - pd.Timestamp(s)).days + 1
        L = [f"- Name: {self.name}."]
        proc_full = ("- Processes: P1 boiler/heat-exchange water loop; P2 steam-turbine speed control; P3 water-treatment upper-tank loop; "
                     "P4 hardware-in-the-loop power-grid simulation.")
        if lv == "L2s":
            return L + ["- Labelled attacks: between 40 and 60, numbered from #1 in chronological order of start time.",
                        "- Attack period: one period, period A, of about 1 month; times are given as period, day number within that period and hh:mm.",
                        GENERIC_PROCESS,
                        "- Tag names: <process>_<type>_<letter><suffix>. Types: PCV/LCV/FCV = pressure/level/flow control valve; PIT/LIT/TIT/FIT/SIT = "
                        "pressure/level/temperature/flow/speed transmitter; PMP = pump; DCS = DCS setpoint or control block; CTL = speed-controller "
                        "output; ASD/MSD = auto/manual speed demand; VIB/VLIM = vibration measurement/limit; LSPH/LSPL = high/low level set-point; "
                        "TRIP = trip rate.",
                        "- Suffixes: _CMD = command/demand, _POS = position feedback, _SP = setpoint, _RUN = running state, _HH = high-high limit."]
        if lv in ("L0", "L1", "L1rel"):
            L.append("- Labelled attacks: 50, numbered #1 to #50 in chronological order of start time.")
            if lv == "L1rel":
                L.append(f"- Attack period: the 5 test files cover days 1 to {n} of the test period. Times are given as day number and hh:mm.")
            else:
                a, b = self._dates(s, e)
                L.append(f"- Attack period: the 5 test files cover {a} to {b}.")
            L.append(proc_full)
        else:
            L.append("- Labelled attacks: between 40 and 60, numbered from #1 in chronological order of start time.")
            L.append("- Attack period: the test files cover about 1 month; times are given as day number within the test period and hh:mm.")
            L.append("- Processes: four coupled sub-processes (a thermal water loop, a rotating-machine speed control loop, a water tank loop "
                     "and a simulated power-grid load).")
        if lv == "L0":
            L.append("- Tag names: <process>_<type><number><suffix>. Types: PCV/LCV/FCV = pressure/level/flow control valve; PIT/LIT/TIT/FT/FIT/SIT = "
                     "pressure/level/temperature/flow/flow/speed transmitter; PP/LCP = pump; B<number> = DCS setpoint or control block; "
                     "SCO = speed-controller output; AutoSD/ManualSD = auto/manual speed demand; VIBTR/VTR = vibration measurement/limit; "
                     "LH/LL = high/low level set-point; RTR = trip rate.")
            L.append("- Suffixes: D = command/demand, Z = position feedback, SP = setpoint, R = running state, HH = high-high limit.")
        elif lv in ("L1", "L1rel", "L2"):
            L.append("- Tag names: <process>_<type>_<letter><suffix>. Types: PCV/LCV/FCV = pressure/level/flow control valve; PIT/LIT/TIT/FIT/SIT = "
                     "pressure/level/temperature/flow/speed transmitter; PMP = pump; DCS = DCS setpoint or control block; CTL = speed-controller "
                     "output; ASD/MSD = auto/manual speed demand; VIB/VLIM = vibration measurement/limit; LSPH/LSPL = high/low level set-point; "
                     "TRIP = trip rate.")
            L.append("- Suffixes: _CMD = command/demand, _POS = position feedback, _SP = setpoint, _RUN = running state, _HH = high-high limit.")
        else:
            L.append("- Tag names: S<number> = a sensor or actuator signal (type and process not disclosed).")
        return L

    # ----- free text
    def text(self, s):
        if self.level == "L0":
            return s
        s = s.replace(REAL_NAME[self.ds], self.name)
        if self.level in ("L2s", "L4"):
            for a, b in sorted(NEUTRAL[self.ds].items(), key=lambda kv: -len(kv[0])):
                s = re.sub(re.escape(a), b, s, flags=re.I)
        s = re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?", lambda m: self.time(m.group(0)), s)
        s = self._re.sub(lambda m: self.tag(m.group(1)), s)
        return s


_cache = {}


def ladder(ds, level, seed=SEED):
    k = (ds, level, seed)
    if k not in _cache:
        _cache[k] = Ladder(ds, level, seed)
    return _cache[k]


def transform(ds, text, level, seed=SEED):
    return ladder(ds, level, seed).text(text)


def item(ds, x, level, seed=SEED):
    """S0b REAL quiz item -> same item at a ladder level (block regenerated, question transformed)."""
    if level == "L0":
        return x["user"]
    L = ladder(ds, level, seed)
    q = x["user"].split("\n\n", 1)[1]
    if level == "L4":
        return L.text(q)
    return L.block() + "\n\n" + L.text(q)
