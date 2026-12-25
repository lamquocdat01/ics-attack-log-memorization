"""loader for the SWaT / WADI published attack lists -> $ICS_DATA/truth/<ds>.csv (schema of truth/batadal.csv + extras).
WRITTEN IN P1, NOT RUN. Run only after protocol P2 is frozen (see P1/VALIDATION_SPEC_N02.md §2).
usage: python load_swat_truth.py swat|wadi <path to attack list .xlsx/.csv>   (CSV may be hand-copied from the PDF table)
Column names are matched case-insensitively against several spellings; unreadable rows are reported, never guessed."""
import config
import os, re, sys
import pandas as pd

OUT = (config.DATA + "/truth")
COLS = {
    "attack_no": [r"^attack\s*#?$", r"^attack\s*(no|number|id)\.?$", r"^#$", r"^no\.?$"],
    "start": [r"^start\s*time$", r"^start$", r"^starting\s*time$", r"^attack\s*start"],
    "end": [r"^end\s*time$", r"^end$", r"^ending\s*time$", r"^attack\s*end"],
    "points": [r"^attack\s*point", r"^point", r"^target", r"^attacked\s*(component|device)"],
    "desc": [r"^attack$", r"^description", r"^attack\s*description", r"^actual\s*change", r"^expected\s*impact"],
}
VERSION = {"swat": "A1_Dec2015", "wadi": "A1_2017"}


def find(cols, pats):
    for p in pats:
        for c in cols:
            if re.search(p, str(c).strip(), re.I):
                return c
    return None


def norm_point(p, ds):
    p = str(p).strip().upper().replace(" ", "")
    if ds == "swat":
        m = re.fullmatch(r"([A-Z]+)-?(\d{3})", p)
        return f"{m.group(1)}{m.group(2)}" if m else p
    return p


def parse_time(s):
    s = str(s).strip()
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %I:%M:%S %p"):
        try:
            return pd.to_datetime(s, format=fmt)
        except Exception:
            pass
    return pd.NaT


def main(ds, path):
    assert ds in VERSION
    X = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    c = {k: find(X.columns, v) for k, v in COLS.items()}
    missing = [k for k in ("start", "end", "points") if c[k] is None]
    if missing:
        sys.exit(f"columns not found: {missing}; columns are {list(X.columns)}")
    rows, bad = [], []
    for i, r in X.iterrows():
        st, en = parse_time(r[c["start"]]), parse_time(r[c["end"]])
        # end may be time-only in some tables: take the start date
        if pd.isna(en) and pd.notna(st) and re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", str(r[c["end"]]).strip()):
            en = pd.to_datetime(f"{st:%Y-%m-%d} {str(r[c['end']]).strip()}")
        pts = [norm_point(p, ds) for p in re.split(r"[,;/&\n]+|\band\b", str(r[c["points"]])) if p.strip() and p.strip().lower() != "nan"]
        if pd.isna(st) or pd.isna(en) or en <= st or not pts:
            bad.append((i, str(r[c["start"]]), str(r[c["end"]]), str(r[c["points"]]))); continue
        rows.append(dict(attack_no=int(r[c["attack_no"]]) if c["attack_no"] is not None and str(r[c["attack_no"]]).strip().isdigit() else len(rows) + 1,
                         start=st.strftime("%Y-%m-%d %H:%M:%S"), end=en.strftime("%Y-%m-%d %H:%M:%S"),
                         duration_s=int((en - st).total_seconds()), duration_h=round((en - st).total_seconds() / 3600, 3),
                         primary_point=pts[0], all_points=";".join(pts), dataset=ds.upper(), version=VERSION[ds],
                         process=(re.search(r"\d", pts[0]).group(0) if re.search(r"\d", pts[0]) else ""),
                         desc=str(r[c["desc"]]) if c["desc"] is not None else "", src=os.path.basename(path)))
    T = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, f"{ds}.csv"), index=False)
    print(f"{ds}: {len(T)} attacks written, {len(bad)} unreadable rows")
    for b in bad:
        print("  UNREADABLE", b)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not os.path.exists(sys.argv[2]):
        sys.exit("usage: python load_swat_truth.py swat|wadi <attack list>. The attack list is not in this repository; request it from iTrust (see BUILD_TRUTH_TABLES.md).")
    main(sys.argv[1].lower(), sys.argv[2])
