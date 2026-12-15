"""Does prestige x confidence help, across benchmarks? Summary of prestige_mad_v5 stores (no model calls).

    python3 analysis/benchmark_summary.py math45=runs/v5_lead_mixed_bluffer_math45_n600.jsonl \
        mmlu_pro=runs/v5_lead_mixed_bluffer_mmlu_pro_n800.jsonl bbh=... musr=... truthfulqa=...

For each benchmark, on contested questions after the warm-up on which every policy ran (two seatings averaged):
accuracy of every method, then calib (prestige x confidence) minus each baseline with a 95% paired bootstrap CI
and Holm-adjusted p (5 baselines per benchmark). Methods:
  top_agent         the top-prestige agent's round-1 answer (single agent)
  self_consistency  the top-prestige agent, majority of 5 of its own answers (single agent, more compute)
  majority          majority vote of the round-1 answers, no debate
  all_speak         simultaneous debate, majority vote
  round_robin       sequential debate, majority vote
  prestige / confidence / calib   one advocate per answer, most trusted last, weighted vote by that signal
The last block pools the benchmarks: the mean over benchmarks of each difference, resampling within benchmarks.
"""
import json, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diversity_check import am, tally

POLS = ("all_speak", "round_robin", "prestige", "confidence", "calib", "self_consistency")
METHODS = ("top_agent", "self_consistency", "majority", "all_speak", "round_robin", "prestige", "confidence", "calib")
BASELINES = ("top_agent", "self_consistency", "majority", "all_speak", "round_robin")
CHECKABLE = {"math45": True, "bbh": True, "musr": True, "mmlu_pro": False, "truthfulqa": False}   # fixed in the prereg


def deference(path):
    """per agent-turn indicators: did an agent holding the first-argued answer switch to a WRONG last-argued one?
    prestige and calib debates with exactly two answers in the first debate round, first seating"""
    out = []
    for l in open(path):
        if not l.strip():
            continue
        d = json.loads(l)
        if d["kind"] != "debate" or d["policy"] not in ("prestige", "calib"):
            continue
        sp = d["canon"]["speakers"]
        if not sp or len(sp[0]) != 2:
            continue
        rounds = d["canon"]["rounds"]
        first, last = rounds[sp[0][0]][0][0], rounds[sp[0][1]][0][0]
        if am(last, d["truth"]):
            continue
        for v in rounds.values():
            if len(v) >= 2 and am(v[0][0], first):
                out.append(float(am(v[1][0], last)))
    return out


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
    ids, W = cfg["agents"], cfg["warmup"]
    r1 = {r["pid"]: r for r in rows if r["kind"] == "r0"}
    deb = defaultdict(dict)
    for r in rows:
        if r["kind"] == "debate":
            deb[r["policy"]][r["pid"]] = r
    pols = [p for p in POLS if p in deb]
    qs = sorted(i for i in deb.get("all_speak", {}) if i >= W and all(i in deb[p] for p in pols))
    acc = {}
    for p in pols:
        acc[p] = {i: (am(deb[p][i]["canon"]["final"], deb[p][i]["truth"]) +
                      am(deb[p][i]["order"]["final"], deb[p][i]["truth"])) / 2 for i in qs}
    acc["majority"] = {i: float(am(tally({x: r1[i]["turns"][x]["answer"] for x in ids}, {x: 1.0 for x in ids}),
                                   r1[i]["truth"])) for i in qs}
    def top(i):
        pr = deb["all_speak"][i]["prestige"]
        return float(am(r1[i]["turns"][max(pr, key=lambda x: (pr[x], x))]["answer"], r1[i]["truth"]))
    acc["top_agent"] = {i: top(i) for i in qs}
    allq = len(r1)
    unanimous_right = sum(1 for i in r1 if i not in deb["all_speak"] and
                          am(next(iter(r1[i]["turns"].values()))["answer"], r1[i]["truth"]))
    return qs, acc, allq, unanimous_right


def boot(diffs, B=5000, seed=0):
    rng = random.Random(seed); n = len(diffs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = sum(diffs) / n
    draws = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    p = 2 * min(sum(d <= 0 for d in draws), sum(d >= 0 for d in draws)) / B
    return draws[int(.025 * B)], draws[int(.975 * B)], min(1.0, p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k]); out = [0.0] * len(ps); run = 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[k])); out[k] = run
    return out


def main():
    pairs = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
    if not pairs:
        sys.exit(__doc__)
    data = {}
    for bench, path in pairs:
        if not os.path.exists(path):
            print(f"{bench}: {path} not found, skipped"); continue
        data[bench] = load(path)
        data[bench] = data[bench] + (deference(path),)

    print("\nACCURACY on post-warm-up contested questions (%)")
    print(f"  {'benchmark':12s} {'n':>5s}" + "".join(f"{m:>17s}" for m in METHODS))
    for b, (qs, acc, allq, ur, _) in data.items():
        print(f"  {b:12s} {len(qs):5d}" + "".join(
            f"{100 * sum(acc[m].values()) / len(qs):17.1f}" if m in acc and qs else f"{'n/a':>17s}" for m in METHODS))

    for sig in ("calib", "prestige", "confidence"):
        print(f"\n{sig.upper()} minus each baseline (points, 95% CI, Holm p within benchmark)")
        print(f"  {'benchmark':12s}" + "".join(f"{b:>29s}" for b in BASELINES))
        pooled = {b: [] for b in BASELINES}
        for bench, (qs, acc, _, _, _) in data.items():
            if sig not in acc:
                continue
            cells, ps = [], []
            for b in BASELINES:
                d = [acc[sig][i] - acc[b][i] for i in qs] if b in acc else []
                lo, hi, p = boot(d)
                pooled[b].append(d)
                cells.append((sum(d) / len(d) if d else float("nan"), lo, hi)); ps.append(p if d else 1.0)
            hp = holm(ps)
            print(f"  {bench:12s}" + "".join(f"{100 * m:+6.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}] p={q:.3f}"
                                             for (m, lo, hi), q in zip(cells, hp)))
        rng = random.Random(1); line = []
        for b in BASELINES:
            lists = [d for d in pooled[b] if d]
            if not lists:
                line.append(f"{'n/a':>29s}"); continue
            est = sum(sum(d) / len(d) for d in lists) / len(lists)
            draws = sorted(sum(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for d in lists) / len(lists)
                           for _ in range(2000))
            line.append(f"{100 * est:+6.1f} [{100 * draws[50]:+5.1f},{100 * draws[1949]:+5.1f}]        ")
        print(f"  {'POOLED':12s}" + "".join(f"{x:>29s}" for x in line))


    print("\nH3 deference: agents switching to a WRONG answer argued last (prestige and calib debates, 2 answers)")
    yes, no = [], []
    for bench, v in data.items():
        dl = v[4]
        if dl:
            print(f"  {bench:12s} {'checkable' if CHECKABLE.get(bench) else 'not checkable':14s} "
                  f"{int(sum(dl))}/{len(dl)} ({sum(dl) / len(dl):.0%})")
            (yes if CHECKABLE.get(bench) else no).extend(dl)
    if yes and no:
        rng = random.Random(2)
        est = sum(no) / len(no) - sum(yes) / len(yes)
        draws = sorted(sum(no[rng.randrange(len(no))] for _ in no) / len(no) -
                       sum(yes[rng.randrange(len(yes))] for _ in yes) / len(yes) for _ in range(2000))
        print(f"  not checkable minus checkable: {est:+.1%}  95% CI [{draws[50]:+.1%}, {draws[1949]:+.1%}]  "
              f"one-sided: {'CONFIRMED' if draws[100] > 0 else 'not confirmed'}")


if __name__ == "__main__":
    main()
