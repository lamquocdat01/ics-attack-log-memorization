"""P2b — anonymisation ladder L0-L4 for the validation sets SWaT A1 (Dec 2015) and WADI A1 (2017), same API and same level
definitions as anon_ladder.py (frozen, not edited). Importing this module registers the two sets in anon_ladder's tables and
cache at run time, so A.ladder("SWAT", lv), A.item(...), A.REAL_NAME[...] etc. work unchanged for the frozen prompt helpers.
Levels as anon_ladder: L0 real; L1 fake name + semantic codes (type + stage kept) + absolute time shifted into the past
(whole weeks); L2 = L1 with relative time and coarse structure; L3 = L2 with plain codes S<nn>; L2s (L2*) = L2 + neutral period
label + one generic process sentence + fake name without domain word; L4 = no facts block, plain codes, neutral period label.
Fake names are new (not used for any seen set or fake-name control).
Data columns are read from the parquet files written once from the published data (folder config.RESTRICTED)."""
import config
import restricted_facts as RF
import re
import numpy as np, pandas as pd
import anon_ladder as A

SEED = A.SEED
LEVELS = ["L0", "L1", "L2", "L3", "L2s", "L4"]
DER = {"SWAT": (config.RESTRICTED + "/swat/derived/Attack_v0.parquet"), "WADI": (config.RESTRICTED + "/wadi/derived/WADI_attackdata.parquet")}
FAKE = {"SWAT": "Ashcombe-6 treatment plant", "WADI": "Pellham-8 distribution testbed"}
REAL_NAME = {"SWAT": "the SWaT dataset (A1, December 2015)", "WADI": "the WADI dataset (A1, 2017)"}
NAME_PAT = {"SWAT": r"\bswat\b|secure water treatment", "WADI": r"\bwadi\b|\bwa-di\b"}
REAL_YEARS = {"SWAT": ["2015", "2016"], "WADI": ["2017"]}
PERIODS = {d: [("attack data", *RF.F[d]["attack_days"])] for d in ("SWAT", "WADI")}
NEUTRAL = {"SWAT": {"attack data": "period A"}, "WADI": {"attack data": "period A"}}
DS_KEY = {"SWAT": 3, "WADI": 4}
N_ATT = {"SWAT": 36, "WADI": 15}
SW_TYPE = {"FIT": "FLW", "LIT": "LVL", "AIT": "ANL", "DPIT": "DPR", "PIT": "PRS", "MV": "VLV", "P": "PMP", "UV": "UVD"}
WA_TYPE = {"AIT": "ANL", "FIT": "FLW", "LS": "LSW", "LT": "LVL", "MV": "VLV", "P": "PMP", "DPIT": "DPR", "FIC": "FCT", "FQ": "FQT",
           "MCV": "CVL", "PIC": "PCT", "PIT": "PRS", "SV": "SOV"}
WA_SFX = {"PV": "_VAL", "STATUS": "_ST", "CO": "_OUT", "SP": "_SP", "AL": "_LO", "AH": "_HI", "SPEED": "_SPD"}
WA_FIXED = RF.F["WADI"]["columns_without_stage"]  # column name -> code
WA_STAGE = {"1": "Z1", "2": "Z2", "2A": "Z2a", "2B": "Z2b", "3": "Z3"}
LETTERS = [a for a in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + [a + b for a in "ABCDEFGH" for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]


def data_cols(ds):
    import pyarrow.parquet as pq
    return [c for c in pq.read_schema(DER[ds]).names if c not in ("Timestamp", "Normal/Attack")]


class VLadder(A.Ladder):
    """same interface as anon_ladder.Ladder; own constructor and blocks for SWAT / WADI."""

    def __init__(self, ds, level, seed=SEED):
        assert ds in FAKE and level in LEVELS
        self.ds, self.level, self.seed = ds, level, seed
        rng = np.random.default_rng([seed, DS_KEY[ds]])
        self.fake = FAKE[ds]
        self.offset = pd.Timedelta(days=-7 * int(rng.integers(110, 215)))
        self.cols = data_cols(ds)
        m, self.cls = {}, {}
        if ds == "SWAT":
            groups = {}
            for c in self.cols:
                t, st, nn = re.fullmatch(r"([A-Z]+?)(\d)(\d\d)", c).groups()
                groups.setdefault((st, t), []).append(c)
            for (st, t), cs in sorted(groups.items()):
                lets = list(LETTERS[:len(cs)]); rng.shuffle(lets)
                for c, l in zip(sorted(cs), lets):
                    m[c] = f"U{st}_{SW_TYPE[t]}_{l}"; self.cls[c] = (st, SW_TYPE[t])
        else:
            stems = {}
            for c in self.cols:
                if c in WA_FIXED:
                    continue
                st, t, nn, sfx = re.fullmatch(r"(\d[AB]?)_([A-Z]+)_(\d{3})_([A-Z]+)", c).groups()
                stems.setdefault((st, t), set()).add(f"{st}_{t}_{nn}")
            stem_code = {}
            for (st, t), ss in sorted(stems.items()):
                lets = list(LETTERS[:len(ss)]); rng.shuffle(lets)
                for s, l in zip(sorted(ss), lets):
                    stem_code[s] = f"{WA_STAGE[st]}_{WA_TYPE[t]}_{l}"; self.cls[s] = (st, WA_TYPE[t])
            for c in self.cols:
                if c in WA_FIXED:
                    m[c] = WA_FIXED[c]; self.cls[c] = ("", "SYS"); continue
                s, sfx = c.rsplit("_", 1)
                m[c] = stem_code[s] + WA_SFX[sfx]; self.cls[c] = self.cls[s]
            m.update(stem_code)  # stems: attack points and quiz options
        assert len(set(m.values())) == len(m), "semantic codes must be unique"
        self.sem = m
        allt = sorted(m)
        perm = rng.permutation(len(allt))
        w = 2 if ds == "SWAT" else 3
        self.plain = {t: "S%0*d" % (w, int(perm[i]) + 1) for i, t in enumerate(allt)}
        self.tagmap = {"L0": None, "L1": m, "L2": m, "L3": self.plain, "L2s": m, "L4": self.plain}[level]
        self._re = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, sorted(m, key=len, reverse=True))) + r")(?![A-Za-z0-9_])")

    @property
    def name(self):
        if self.level == "L0":
            return REAL_NAME[self.ds]
        if self.level in ("L2s", "L4"):
            return f"the {self.fake.split(' ')[0]} dataset"
        return f"the {self.fake} dataset"

    def rel(self, ts):
        ts = pd.Timestamp(ts)
        lab, s, _ = self.period_of(ts)
        k = (ts.normalize() - pd.Timestamp(s)).days + 1
        if self.level in ("L2s", "L4"):
            lab = NEUTRAL[self.ds][lab]
        return f"{lab}, day {k}, {ts:%H:%M}"

    def block(self):
        if self.level == "L4":
            return ""
        return "\n".join(["Dataset facts (from the public documentation):"] + getattr(self, "_block_" + self.ds.lower())())

    def _block_swat(self):
        lv = self.level
        L = [f"- Name: {self.name}."]
        tags_sem = ("- Tag names: U<stage>_<type>_<letter>, stage U1 to U6. Types: LVL = tank level, FLW = flow, ANL = water-quality analyser, "
                    "DPR = differential pressure, PRS = pressure, VLV = motorised valve, PMP = pump, UVD = UV dechlorinator.")
        if lv == "L2s":
            return L + ["- Labelled attacks: between 30 and 50, numbered from #1 in chronological order of start time.",
                        "- Attack period: one period, period A, of about 4 days; times are given as period, day number within that period and hh:mm.",
                        A.GENERIC_PROCESS, tags_sem.replace(", stage U1 to U6", "")]
        if lv in ("L0", "L1"):
            a, b = self._dates(*RF.F["SWAT"]["attack_days"]); c, d = self._dates(*RF.F["SWAT"]["normal_days"])
            L.append("- Labelled attacks: 41 launched (36 with a physical impact), numbered #1 to #41 in chronological order of start time.")
            L.append(f"- Attack period: the attack data covers {a} to {b}; the normal-operation data covers {c} to {d}.")
            L.append("- Processes: one six-stage water treatment plant (stage 1 raw water, 2 chemical dosing, 3 ultrafiltration, 4 UV "
                     "dechlorination, 5 reverse osmosis, 6 backwash) with 51 sensors and actuators; one-second time step.")
            if lv == "L0":
                L.append("- Tag names: <type><stage><nn>, e.g. " + RF.F["SWAT"]["tag_example"] + ". Types: LIT = tank level, FIT = flow, AIT = water-quality analyser, "
                         "DPIT = differential pressure, PIT = pressure, MV = motorised valve, P = pump, UV = UV dechlorinator.")
            else:
                L.append(tags_sem)
            L.append("- Suffixes: none.")
        else:
            L.append("- Labelled attacks: between 30 and 50, numbered from #1 in chronological order of start time.")
            L.append("- Attack period: one attack data period of about 4 days; times are given as day number within the attack data and hh:mm.")
            L.append("- Processes: one multi-stage water treatment plant with 5-8 stages and 40-60 sensors and actuators; one-second time step.")
            L.append(tags_sem if lv == "L2" else "- Tag names: S<number> = a sensor or actuator signal (type and stage not disclosed).")
        return L

    def _block_wadi(self):
        lv = self.level
        L = [f"- Name: {self.name}."]
        tags_sem = ("- Tag names: Z<stage>_<type>_<letter><suffix>, stages Z1, Z2, Z2a, Z2b, Z3. Types: ANL = water-quality analyser, "
                    "FLW = flow, LVL = tank level, LSW = level switch, PRS = pressure, DPR = differential pressure, VLV = motorised valve, "
                    "CVL = modulating control valve, SOV = solenoid valve, PMP = pump, FCT = flow controller, PCT = pressure controller, "
                    "FQT = flow totaliser.")
        sfx_sem = "- Suffixes: _VAL = measured value, _ST = state, _OUT = controller output, _SP = setpoint, _LO/_HI = low/high alarm, _SPD = speed."
        if lv == "L2s":
            return L + ["- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.",
                        "- Attack period: one period, period A, of about 2 days; times are given as period, day number within that period and hh:mm.",
                        A.GENERIC_PROCESS, tags_sem.replace(", stages Z1, Z2, Z2a, Z2b, Z3", ""), sfx_sem]
        if lv in ("L0", "L1"):
            a, b = self._dates(*RF.F["WADI"]["attack_days"]); c, d = self._dates(*RF.F["WADI"]["normal_days"])
            L.append("- Labelled attacks: 15, numbered #1 to #15 in chronological order of start time.")
            L.append(f"- Attack period: the attack data covers {a} to {b}; the normal-operation data covers {c} to {d}.")
            L.append("- Processes: one water distribution testbed (stage 1 primary supply and raw-water analysis, stage 2 elevated reservoir "
                     "and consumer distribution with analyser groups 2A and 2B, stage 3 return water) with 123 sensors and actuators; "
                     "one-second time step.")
            if lv == "L0":
                L.append("- Tag names: <stage>_<type>_<nnn>_<suffix>, e.g. " + RF.F["WADI"]["tag_example"] + ". Types: AIT = water-quality analyser, FIT = flow, "
                         "LT = tank level, LS = level switch, PIT = pressure, DPIT = differential pressure, MV = motorised valve, "
                         "MCV = modulating control valve, SV = solenoid valve, P = pump, FIC = flow controller, PIC = pressure controller, "
                         "FQ = flow totaliser.")
                L.append("- Suffixes: PV = process value, STATUS = state, CO = controller output, SP = setpoint, AL/AH = low/high alarm, SPEED = speed.")
            else:
                L += [tags_sem, sfx_sem]
        else:
            L.append("- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.")
            L.append("- Attack period: one attack data period of about 2 days; times are given as day number within the attack data and hh:mm.")
            L.append("- Processes: one multi-stage water distribution system with 3-5 stages and 100-150 sensors and actuators; one-second time step.")
            if lv == "L2":
                L += [tags_sem, sfx_sem]
            else:
                L.append("- Tag names: S<number> = a sensor or actuator signal (type and stage not disclosed).")
        return L

    def text(self, s):
        if self.level == "L0":
            return s
        s = s.replace(REAL_NAME[self.ds], self.name)
        if self.level in ("L2s", "L4"):
            for a, b in NEUTRAL[self.ds].items():
                s = re.sub(re.escape(a), b, s, flags=re.I)
        s = re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?", lambda m: self.time(m.group(0)), s)
        return self._re.sub(lambda m: self.tag(m.group(1)), s)


def register():
    """put SWAT / WADI into anon_ladder's tables and cache (run time only; the file is not edited)."""
    for d, src in [(A.FAKE, {k: [v] for k, v in FAKE.items()}), (A.REAL_NAME, REAL_NAME), (A.NAME_PAT, NAME_PAT), (A.REAL_YEARS, REAL_YEARS),
                   (A.PERIODS, PERIODS), (A.NEUTRAL, NEUTRAL), (A.DS_KEY, DS_KEY)]:
        d.update(src)
    for ds in FAKE:
        for lv in LEVELS:
            A._cache[(ds, lv, SEED)] = VLadder(ds, lv)


register()
