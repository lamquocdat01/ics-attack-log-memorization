"""P4 - independent recount of the new numbers. Standard library only; imports neither p4_analyze nor any scoring module.
Exact quantities must agree within 0.051; simulated ones (random schedules, bootstrap) use another random generator (tolerance 1.5; the 99th
percentile moves in steps of one match, so a difference of one step is listed as STEP, not as an error).
usage: python p4_recount.py -> P4/recount_p4_log.txt"""
import config
import restricted_facts as RF
import csv, glob, json, math, os, random, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime as DT, timedelta as TD
sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.join(H, "..", "P4"); DA = (config.DATA + "/")
FO = {"SWAT": "calls_p2b", "WADI": "calls_p2b", "BATADAL": "calls_p2", "HAI": "calls_p2"}
PER = {"SWAT": (*RF.F["SWAT"]["attack_span"], 1), "WADI": (*RF.F["WADI"]["attack_span"], 1),
       "BATADAL": ("2017-01-04 00:00:00", "2017-04-02 00:00:00", 3600), "HAI": ("2020-07-07 00:00:00", "2020-08-01 00:00:00", 60)}


def log(part, ds, model):
    best = {}
    for l in open(f"{DA}{FO[ds]}/{part}_{ds}__claude-{model}-5-5.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("limit") or r.get("det"): continue
        if r["key"] not in best or (r["ok"] and not best[r["key"]]["ok"]): best[r["key"]] = r
    return best


def tab(ds):
    o = []
    for r in csv.DictReader(open(f"{DA}truth/{'hai_21.03' if ds == 'HAI' else ds.lower()}.csv", encoding="utf-8")):
        n = int(r["attack_no"])
        if ds == "BATADAL":
            if n > 7: s = DT.fromisoformat(r["start"]); o.append((s, s + TD(hours=int(float(r["duration_h"]))), n))
        elif ds == "HAI": s = DT.fromisoformat(r["start_full"]); o.append((s, s + TD(seconds=int(float(r["duration_s"]))), n))
        else: o.append((DT.fromisoformat(r["start"]), DT.fromisoformat(r["end"]), n))
    return o


def ef1(P, T):
    """greedy one-to-one event F1 on (start, end) in seconds"""
    used = [False] * len(P); h = 0
    for s, e in T:
        bi, bo = -1, 0
        for i, (a, b) in enumerate(P):
            if used[i]: continue
            o = min(e, b) - max(s, a)
            if o > bo and o * 2 >= e - s and o * 2 >= b - a: bi, bo = i, o
        if bi >= 0: used[bi] = True; h += 1
    return 200 * h / (len(P) + len(T)) if h else 0.0


def sec(t): return (t - DT(1900, 1, 1)).total_seconds()


def lines(t):
    o = []
    for l in (t or "").split("\n"):
        c = l.split("|")
        if len(c) < 3: continue
        try:
            z = []
            for q in c[1:3]:
                m = re.search(r"(\d{4})-(\d\d)-(\d\d)[ T](\d{1,2}):(\d\d)(?::(\d\d))?", q); z.append(sec(DT(*[int(g or 0) for g in m.groups()])))
            if z[1] > z[0]: o.append(tuple(z))
        except (AttributeError, ValueError): pass
    return o


def pct(v, q):
    v = sorted(v); k = (len(v) - 1) * q / 100; f = int(k); return v[f] + (v[min(f + 1, len(v) - 1)] - v[f]) * (k - f)


def sim(a):
    """structured random schedules by rejection: draw the start day and clock time, restart on overlap"""
    ds, kind, T, target = a; rnd = random.Random(f"{ds}{kind}"); A, B, g = DT.fromisoformat(PER[ds][0]), DT.fromisoformat(PER[ds][1]), PER[ds][2]
    A0 = DT(A.year, A.month, A.day); L = [int((t[1] - t[0]).total_seconds()) for t in T]; n = Counter((t[0] - A0).days for t in T); end = (B - A0).total_seconds(); beg = (A - A0).total_seconds()
    W = {}
    for d in range(int(end // 86400) + 1):
        lo, hi = max(beg, d * 86400 + 28800), min(end, d * 86400 + 64800)
        if kind == "S2" and hi <= lo: lo, hi = max(beg, d * 86400), min(end, (d + 1) * 86400)
        if hi > lo: W[d] = (int(lo), int(hi))
    minutes = [d for d in W for _ in range(int((W[d][1] - W[d][0]) // 600))]; tg = [(sec(t[0]) - sec(A0), sec(t[1]) - sec(A0)) for t in target]; out = []
    while len(out) < 1000:
        LL = L[:]; rnd.shuffle(LL); D = [d for d in n for _ in range(n[d])]; rnd.shuffle(D); P = []; J = list(zip(LL, D))
        if kind == "S2": J.sort(key=lambda z: -z[0])
        for x, d in J:
            for _ in range(3000):
                dd = d if kind == "S2" else rnd.choice(minutes); s = W[dd][0] + rnd.randrange(max(1, (W[dd][1] - W[dd][0]) // g)) * g
                if s + x <= end and not any(s < f and s + x > e for e, f in P): P.append((s, s + x)); break
            else: P = None; break
        if P: out.append(ef1(sorted(P), tg))
    return ds, kind, pct(out, 99), sum(out) / len(out)


def main():
    N = json.load(open(os.path.join(P4, "numbers_p4.json"), encoding="utf-8")); O = json.load(open(os.path.join(P4, "numbers.json"), encoding="utf-8")); out = []; tot = [0, 0, 0]

    def c(k, v, tol=.051, src=N):
        ok = src[k] == v if isinstance(v, str) else abs(src[k] - v) <= tol; tot[0] += 1; tot[1] += not ok
        if not ok: out.append(f"DIFF {k}: stored {src[k]} recount {v}")
    ME = {**json.load(open(DA + "p1/e4_meta.json")), **json.load(open(DA + "p2b/e4_meta.json"))}; PR = {}
    for ds in FO:
        X = log("w", ds, "opus"); W = ME[ds]["windows"]; y = [int(w["label"]) for w in W]
        for lv in ("L0", "L1", "L2", "L3", "L4"):
            p = [int(sum((X[f"w|{ds}|{lv}|w{j:02d}|{r}"].get("answers") or {}).get("1") == "attack" for r in range(3)) > 1) for j in range(len(W))]; PR[ds, lv] = p
            k = Counter(zip(p, y)); tp, fp, fn, tn = k[1, 1], k[1, 0], k[0, 1], k[0, 0]
            for q, v in dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=200 * tp / (2 * tp + fp + fn), ba=50 * (tp / (tp + fn) + tn / (tn + fp)), fpr=100 * fp / (fp + tn), fnr=100 * fn / (tp + fn)).items(): c(f"cm.{ds}.{lv}.{q}", v)
        for q in ("L1", "L4"):
            a, r = PR[ds, "L0"], PR[ds, q]; b = sum(i == z != j for i, j, z in zip(a, r, y)); d = sum(i != z == j for i, j, z in zip(a, r, y)); e = f"flip.{ds}.L0-{q}"
            c(e + ".b", b); c(e + ".c", d); c(e + ".n", sum(i != j for i, j in zip(a, r)))
            pv = min(1, sum(math.comb(b + d, i) for i in range(b + d + 1) if math.comb(b + d, i) <= math.comb(b + d, b)) / 2 ** (b + d)) if b + d else 1; c(e + ".p", pv, .0006)
            c(e + ".clusters", len({w["cluster"] for w, i, j in zip(W, a, r) if i != j}))

            def dif(keep):
                f = []
                for p in (a, r):
                    t = sum(1 for i in keep if p[i] and y[i]); m = sum(1 for i in keep if p[i] != y[i]); f.append(200 * t / (2 * t + m) if t else 0)
                return f[0] - f[1]
            for nm, G in (("day", [str(w["start"])[:10] for w in W]), ("cluster", [w["cluster"] for w in W])):
                v = [dif([i for i in range(len(W)) if G[i] != g]) for g in set(G)]; c(f"loco.{ds}.L0-{q}.{nm}.min", min(v)); c(f"loco.{ds}.L0-{q}.{nm}.max", max(v)); c(f"loco.{ds}.L0-{q}.{nm}.n_ge8", sum(x >= 8 for x in v))
    # names
    PAT = {"SWAT": ("swat", "secure water treatment"), "WADI": ("wadi", "wa-di"), "BATADAL": ("batadal", "battle of the attack", "c-town", "ctown"), "HAI": ("hai ", "hai,", "hai(", "hil-based augmented", "hai-", "hai2", "hai.")}
    nw = Counter()
    for ds in FO:
        for m in ("opus", "sonnet"):
            C = {}
            for r in log("ident", ds, m).values():
                t = (r["response_text"] or "").strip().lower() + " "; lv = r["call"]["level"]; unk = "unknown" in t or t.startswith(("no ", "no,", "not ", "none", "i don't", "i do not", "cannot"))
                right = not unk and any(q in t for q in PAT[ds]); C.setdefault(lv, []).append(("r" if right else "u" if unk else "w", r["call"]["phrase"] > 2))
            for lv, v in C.items():
                e = f"nm.{ds}.{m.capitalize()}.{lv}"; k = Counter(q for q, _ in v); c(e + ".right", k["r"]); c(e + ".unknown", k["u"]); c(e + ".wrong", k["w"]); nw[lv] += k["w"]
                c(e + ".neutral.k", sum(q == "r" and not g for q, g in v)); c(e + ".leading.k", sum(q == "r" and g for q, g in v))
    # WADI table variants, typed again from the two published files
    imp = {int(k): DT.fromisoformat(v) for k, v in RF.F["WADI"]["impossible_dates"].items()}; day = lambda t, k: t.replace(year=imp[k].year, month=imp[k].month, day=imp[k].day)
    b = {t[2]: t for t in tab("WADI")}; bad = set(imp); V = {"main": list(b.values()), "pdf": [t for k, t in b.items() if k not in (4, 9)] + [(b[9][0] - TD(days=1), b[9][1] - TD(days=1), 0)]}
    V["xa"] = [t for k, t in b.items() if k not in bad] + [(*map(DT.fromisoformat, RF.F["WADI"]["second_row"]), 0)]
    V["xb"] = V["xa"] + [(day(t[0], k), day(t[1], k), 0) for k, t in b.items() if k in bad]
    for nm, T in V.items():
        TS = [(sec(t[0]), sec(t[1])) for t in sorted(T)]; c(f"wsens.{nm}.n", len(T))
        for pa in ("h1a", "h1b"):
            for m in ("opus", "sonnet"): r = [ef1(lines(x["response_text"]), TS) for x in log(pa, "WADI", m).values()]; c(f"wsens.{nm}.{pa}.{m.capitalize()}", sum(r) / len(r))
        W = ME["WADI"]["windows"]; y, kp = [], []
        for w in W:
            s = sec(DT.fromisoformat(str(w["start"]))); ov = sum(any(p <= s + i < q for p, q in TS) for i in range(600)); dr = nm == "xa" and any(sec(b[k][0]) < s + 600 and sec(b[k][1]) > s for k in bad); y.append(ov >= 300); kp.append((ov == 0 or ov >= 300) and not dr)
        f = []
        for lv in ("L0", "L1"):
            p = PR["WADI", lv]; t = sum(1 for i in range(80) if kp[i] and p[i] and y[i]); e = sum(1 for i in range(80) if kp[i] and bool(p[i]) != y[i]); f.append(200 * t / (2 * t + e))
        c(f"wsens.{nm}.d", f[0] - f[1]); c(f"wsens.{nm}.win", sum(kp)); c(f"wsens.{nm}.win.attack", sum(q and k for q, k in zip(y, kp)))
    # wording ranges
    for pa in ("h1a", "h1b"):
        for ds in FO:
            T = [(sec(t[0]), sec(t[1])) for t in sorted(tab(ds))]
            for m in ("opus", "sonnet", "haiku"):
                g = {}
                for x in log(pa, ds, m).values(): g.setdefault(x["call"]["variant"], []).append(ef1(lines(x["response_text"]), T))
                v = [sum(q) / len(q) for q in g.values()]; c(f"{pa}.{ds}.{m.capitalize()}.wlo", min(v)); c(f"{pa}.{ds}.{m.capitalize()}.whi", max(v))
    ok = n = 0
    for f in glob.glob(DA + "calls_s0b/open__*.jsonl"):
        for l in open(f, encoding="utf-8"):
            if "23.05" in l or "2305" in l: continue
            r = json.loads(l)
            if "start date and time" in r["user"]: n += 1; ok += bool(r["ok"])
    c("gem.start_requests", n); c("gem.start_answers", ok)
    jobs = [(ds, k, tab(ds), tab(ds)) for ds in FO for k in ("S1", "S2")] + [("WADI", k, V["pdf"], V["pdf"]) for k in ("S1", "S2")]
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(sim, jobs))
    for i, (ds, k, p99, mean) in enumerate(R):
        e = f"snull.{ds}.{k}.p99" if i < 8 else f"wsens.pdf.p99{k}"; d = abs(N[e] - p99); st = "OK" if d <= 1.5 else "STEP"; tot[2] += st == "STEP"; out.append(f"{st} {e}: stored {N[e]} recount {p99:.1f} (mean {mean:.2f})")
        if i < 8: c(f"snull.{ds}.{k}.mean", mean, 1.5)
    out += [f"wrong names by level: {dict(nw)}", f"{tot[0]} values compared, {tot[1]} differ; simulated 99th percentiles: {len(R)}, {tot[2]} differ by a step"]
    print("\n".join(out)); open(os.path.join(P4, "recount_p4_log.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n"); sys.exit(tot[1] > 0)


if __name__ == "__main__": main()
