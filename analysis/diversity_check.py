"""How diverse is each panel, and does that line up with what debate and prestige did? No model calls.

    python3 analysis/diversity_check.py STORE1 STORE2 ... [--names "Gemini GPQA" "Qwen 7B+3B" ...]

Two kinds of diversity, from round-1 answers (all questions):
  skill spread       best agent's accuracy minus the mean of the others
  error overlap      for each pair of agents: correlation of right/wrong across questions (phi), and how often
                     they give the SAME wrong answer when both are wrong. High overlap = agents fail together,
                     so one cannot correct the other.
  headroom           share of questions some agent got right, minus the best agent's accuracy: what a group
                     could in principle add over its best member
Outcomes, on contested questions with both debates, two seatings averaged:
  debate gain        standard debate (all_speak, majority) minus the top-prestige agent's round-1 answer
  prestige gain      prestige debate re-scored with weight = prestige, minus standard debate
                     (the open-model runs stored a broken vote; weight = prestige is valid for every store)
"""
import argparse, functools, itertools, json, math, os, signal, sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from prestige_mad_v2 import answers_match as _am, boot_ci


def _norm(x):
    return "".join(str(x).split()).lower().strip("$.")


@functools.lru_cache(maxsize=None)
def _match(a, b):
    if _norm(a) == _norm(b):
        return True
    def stop(*_):
        raise TimeoutError
    old = signal.signal(signal.SIGALRM, stop); signal.alarm(2)
    try:
        return bool(_am(a, b))
    except TimeoutError:
        return False
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)


def am(a, b):
    return _match(str(a), str(b))


def tally(ans, w):
    t = {}
    for a, x in ans.items():
        for g in t:
            if am(x, g):
                t[g] += w.get(a, 0.0); break
        else:
            t[x] = w.get(a, 0.0)
    if not any(v > 0 for v in t.values()):
        return tally(ans, {a: 1.0 for a in ans})
    return max(t, key=t.get)


def phi(x, y):
    n = len(x); a = sum(i and j for i, j in zip(x, y)); px, py = sum(x) / n, sum(y) / n
    den = math.sqrt(px * (1 - px) * py * (1 - py))
    return (a / n - px * py) / den if den else float("nan")


def mean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def analyse(path, name):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
    ids, W = cfg["agents"], cfg["warmup"]
    r1 = {r["pid"]: r for r in rows if r["kind"] == "r0"}
    deb = defaultdict(dict)
    for r in rows:
        if r["kind"] == "debate":
            deb[r["policy"]][r["pid"]] = r
    qs = sorted(r1)
    ok = {a: [am(r1[i]["turns"][a]["answer"], r1[i]["truth"]) for i in qs] for a in ids}
    acc = {a: mean(ok[a]) for a in ids}
    best = max(ids, key=acc.get)
    spread = acc[best] - mean([acc[a] for a in ids if a != best])
    pairs = list(itertools.combinations(ids, 2))
    ph = {p: phi(ok[p[0]], ok[p[1]]) for p in pairs}
    same = {}
    for a, b in pairs:
        both = [i for k, i in enumerate(qs) if not ok[a][k] and not ok[b][k]]
        same[(a, b)] = mean([am(r1[i]["turns"][a]["answer"], r1[i]["turns"][b]["answer"]) for i in both])
    oracle = mean([any(ok[a][k] for a in ids) for k in range(len(qs))])

    both = [i for i in sorted(set(deb.get("prestige", {})) & set(deb.get("all_speak", {}))) if i >= W]
    def side_acc(d, w_fn):
        s = 0
        for side in ("canon", "order"):
            fin = {x: v[-1][0] for x, v in d[side]["rounds"].items()}
            s += am(tally(fin, w_fn(d)), d["truth"])
        return s / 2
    std = {i: side_acc(deb["all_speak"][i], lambda d: {x: 1.0 for x in ids}) for i in both}
    pre = {i: side_acc(deb["prestige"][i], lambda d: dict(d["prestige"])) for i in both}
    top = {i: float(am(r1[i]["turns"][max(deb["prestige"][i]["prestige"], key=deb["prestige"][i]["prestige"].get)]["answer"],
                       r1[i]["truth"])) for i in both}
    dg = [std[i] - top[i] for i in both]; pg = [pre[i] - std[i] for i in both]
    out = dict(name=name, n=len(qs), agents=len(ids), best=best, best_acc=acc[best], spread=spread,
               phi=mean(ph.values()), same_wrong=mean(same.values()), oracle=oracle, headroom=oracle - acc[best],
               contested=len(both), debate_gain=mean(dg), debate_ci=boot_ci(dg), prestige_gain=mean(pg),
               prestige_ci=boot_ci(pg))

    print(f"\n=== {name}  ({path})")
    print("  round-1 accuracy: " + ", ".join(f"{a} {acc[a]:.2f}" for a in ids))
    print(f"  {'pair':36s} {'error corr (phi)':>17s} {'same wrong answer':>18s}")
    for p in sorted(pairs, key=lambda p: -(ph[p] if ph[p] == ph[p] else -9)):
        print(f"  {p[0] + ' / ' + p[1]:36s} {ph[p]:17.2f} {same[p]:18.0%}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stores", nargs="+")
    ap.add_argument("--names", nargs="+")
    a = ap.parse_args()
    names = a.names or [os.path.basename(os.path.dirname(p)) or os.path.basename(p) for p in a.stores]
    res = [analyse(p, n) for p, n in zip(a.stores, names)]
    print("\nSUMMARY (accuracy differences on post-warm-up contested questions, 95% CI)")
    hdr = (f"  {'panel':22s} {'best acc':>8s} {'skill spread':>12s} {'error corr':>10s} {'same wrong':>10s} "
           f"{'headroom':>9s} {'debate vs best':>24s} {'prestige vs debate':>24s}")
    print(hdr)
    for r in res:
        print(f"  {r['name']:22s} {r['best_acc']:8.0%} {r['spread']:+12.2f} {r['phi']:10.2f} {r['same_wrong']:10.0%} "
              f"{r['headroom']:+9.0%} {r['debate_gain']:+7.1%} [{r['debate_ci'][0]:+.1%},{r['debate_ci'][1]:+.1%}]"
              f" {r['prestige_gain']:+7.1%} [{r['prestige_ci'][0]:+.1%},{r['prestige_ci'][1]:+.1%}]")
    print("\n  error corr: mean pairwise correlation of right/wrong (higher = agents fail on the same questions)")
    print("  same wrong: when two agents are both wrong, how often they give the same wrong answer")
    print("  headroom:   share of questions some agent got right, minus the best agent's accuracy")


if __name__ == "__main__":
    main()
