"""Report for the 2 x 2 of error independence x skill spread (PREREG_v4_2x2.md). No model calls.

    python3 analysis/twobytwo_report.py \
        --clones runs/v4_clones_math45_n600.jsonl          --lead-copies runs/v4_lead_copies_math45_n600.jsonl \
        --mixed  runs/v4_mixed_math45_n600.jsonl           --lead-mixed  runs/v4_lead_mixed_math45_n600.jsonl

Cells:                 similar skill          unequal skill
  correlated errors    clones                 lead_copies
  independent errors   mixed                  lead_mixed

For each panel (round-1 answers): best accuracy, skill spread, mean pairwise error correlation, how often two wrong
agents give the same wrong answer, headroom. Then, on contested questions after the warm-up with every policy
debated (two seatings averaged), the gains with 95% bootstrap CIs:
  debate gain     all_speak (standard debate) minus the top-prestige agent's round-1 answer
  prestige gain   prestige minus all_speak        (also confidence and calib minus all_speak)
Pre-registered contrasts (bootstrap over each panel's questions separately):
  H1  debate gain:   independent row minus correlated row   (predicted > 0)
  H2  prestige gain: unequal column minus similar column    (predicted > 0)
"""
import argparse, contextlib, io, json, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from diversity_check import analyse as diversity, am
from prestige_mad_v2 import boot_ci

CELLS = {"clones": ("correlated", "similar"), "lead_copies": ("correlated", "unequal"),
         "mixed": ("independent", "similar"), "lead_mixed": ("independent", "unequal")}
POLS = ("all_speak", "prestige", "confidence", "calib")


def outcomes(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
    W = cfg["warmup"]
    r1 = {r["pid"]: r for r in rows if r["kind"] == "r0"}
    deb = defaultdict(dict)
    for r in rows:
        if r["kind"] == "debate":
            deb[r["policy"]][r["pid"]] = r
    pols = [p for p in POLS if p in deb]
    qs = sorted(i for i in deb.get("all_speak", {}) if i >= W and all(i in deb[p] for p in pols))
    acc = {p: {i: (am(deb[p][i]["canon"]["final"], deb[p][i]["truth"]) +
                   am(deb[p][i]["order"]["final"], deb[p][i]["truth"])) / 2 for i in qs} for p in pols}
    def top(i):
        pr = deb["all_speak"][i]["prestige"]
        return float(am(r1[i]["turns"][max(pr, key=pr.get)]["answer"], r1[i]["truth"]))
    acc["top"] = {i: top(i) for i in qs}
    gains = {"debate": [acc["all_speak"][i] - acc["top"][i] for i in qs]}
    for p in pols:
        if p != "all_speak":
            gains[p] = [acc[p][i] - acc["all_speak"][i] for i in qs]
    return qs, acc, gains


def contrast(a_lists, b_lists, B=5000, seed=1):
    """mean over cells in a minus mean over cells in b, each cell resampled over its own questions"""
    rng = random.Random(seed)
    def m(lst):
        return sum(lst) / len(lst)
    est = m([m(x) for x in a_lists]) - m([m(x) for x in b_lists])
    draws = []
    for _ in range(B):
        ra = [m([x[rng.randrange(len(x))] for _ in x]) for x in a_lists]
        rb = [m([x[rng.randrange(len(x))] for _ in x]) for x in b_lists]
        draws.append(m(ra) - m(rb))
    draws.sort()
    return est, draws[int(.025 * B)], draws[int(.975 * B)], draws[int(.05 * B)]


def main():
    ap = argparse.ArgumentParser()
    for c in CELLS:
        ap.add_argument("--" + c.replace("_", "-"), dest=c)
    ap.add_argument("--details", action="store_true", help="also print every pair's error overlap")
    a = ap.parse_args()
    cells = {c: getattr(a, c) for c in CELLS if getattr(a, c)}
    if not cells:
        sys.exit("give at least one of --clones --lead-copies --mixed --lead-mixed")
    res = {}
    for c, path in cells.items():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            d = diversity(path, c)
        if a.details:
            print(buf.getvalue())
        qs, acc, gains = outcomes(path)
        res[c] = dict(div=d, n=len(qs), acc=acc, gains=gains)

    print("\nPER PANEL (gains on post-warm-up contested questions, 95% CI)")
    print(f"  {'cell':12s} {'errors':12s} {'skill':8s} {'best':>5s} {'spread':>7s} {'err corr':>8s} {'same wrong':>10s}"
          f" {'headroom':>8s} {'n':>4s}  {'debate gain':>22s}  {'prestige gain':>22s}  {'confidence gain':>22s}  {'calib gain':>22s}")
    for c, r in res.items():
        d = r["div"]; row, col = CELLS[c]
        def g(k):
            if k not in r["gains"] or not r["gains"][k]:
                return f"{'n/a':>22s}"
            v = r["gains"][k]; lo, hi = boot_ci(v)
            return f"{sum(v) / len(v):+6.1%} [{lo:+.1%},{hi:+.1%}]"
        print(f"  {c:12s} {row:12s} {col:8s} {d['best_acc']:5.0%} {d['spread']:+7.2f} {d['phi']:8.2f} {d['same_wrong']:10.0%}"
              f" {d['headroom']:+8.0%} {r['n']:4d}  {g('debate')}  {g('prestige')}  {g('confidence')}  {g('calib')}")

    def grid(label, fn):
        print(f"\n{label}")
        print(f"  {'':22s}{'similar skill':>16s}{'unequal skill':>16s}")
        for row, cs in (("correlated errors", ("clones", "lead_copies")), ("independent errors", ("mixed", "lead_mixed"))):
            print(f"  {row:22s}" + "".join(f"{fn(res[c]) if c in res else 'not run':>16s}" for c in cs))
    grid("Error correlation (check: correlated row higher)", lambda r: f"{r['div']['phi']:.2f}")
    grid("Skill spread (check: unequal column higher)", lambda r: f"{r['div']['spread']:+.2f}")
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    grid("Debate gain: standard debate minus top agent alone", lambda r: f"{mean(r['gains']['debate']):+.1%}")
    grid("Prestige gain: prestige minus standard debate", lambda r: f"{mean(r['gains'].get('prestige', [])):+.1%}")
    grid("Confidence gain: confidence minus standard debate", lambda r: f"{mean(r['gains'].get('confidence', [])):+.1%}")
    grid("Calib gain: calib minus standard debate", lambda r: f"{mean(r['gains'].get('calib', [])):+.1%}")

    if len(res) == 4:
        print("\nPre-registered contrasts (one-sided test: lower 5% bound above 0)")
        e, lo, hi, lo5 = contrast([res["mixed"]["gains"]["debate"], res["lead_mixed"]["gains"]["debate"]],
                                  [res["clones"]["gains"]["debate"], res["lead_copies"]["gains"]["debate"]])
        print(f"  H1 debate gain, independent minus correlated: {e:+.1%}  95% CI [{lo:+.1%}, {hi:+.1%}]  "
              f"{'CONFIRMED' if lo5 > 0 else 'not confirmed'}")
        e, lo, hi, lo5 = contrast([res["lead_copies"]["gains"]["prestige"], res["lead_mixed"]["gains"]["prestige"]],
                                  [res["clones"]["gains"]["prestige"], res["mixed"]["gains"]["prestige"]])
        print(f"  H2 prestige gain, unequal minus similar:       {e:+.1%}  95% CI [{lo:+.1%}, {hi:+.1%}]  "
              f"{'CONFIRMED' if lo5 > 0 else 'not confirmed'}")
    else:
        print("\n(contrasts need all four cells)")


if __name__ == "__main__":
    main()
