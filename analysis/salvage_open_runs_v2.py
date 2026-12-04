"""v2: same analyses as salvage_open_runs.py, with answer comparisons cached and limited to 2 s each
(falls back to plain-text comparison), so MATH stores with long or malformed answers finish.

What can still be learned from a prestige_mad_v2/v3 store whose final vote was broken (no model calls).

In the open-model MATH runs every agent's prestige was below 0.5, so the stored log-odds vote had negative
weights. Prestige only chose WHO spoke and in WHAT ORDER (a ranking, unaffected by the sign), and the vote runs
once after the debate, so every debate transcript is valid. This script re-uses the transcripts:

  A. Vote rules with an honest hold-out. Rules are compared on even-numbered questions; the rule that wins there
     is reported on odd-numbered questions only. (All rules on all questions are printed too, marked exploratory.)
  B. Structure vs vote. Final answers of the prestige debate (one advocate per answer, most trusted last) and of
     all_speak (everyone), each tallied by majority, by weight = prestige, and by following the top agent. Tells
     whether gains come from who speaks or from how the vote counts.
  C. Debate dynamics. How often debate rescues a right minority, loses a right majority, and how much each agent
     improves from round 1 to its final answer. Run it on the Gemini GPQA store too, to compare a task where
     answers can be checked (MATH) with one where they cannot (multiple choice).
  D. Position effect. In prestige debates with exactly two answers after round 1, how often agents switch to the
     answer argued last vs first, split by which one is correct.

    python3 analysis/salvage_open_runs_v2.py runs/2026-11-25_prestige_mixed_math45/store.jsonl [more stores...]
"""
import functools, json, math, os, signal, sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from prestige_mad_v2 import answers_match as _answers_match, boot_ci, logodds, mcnemar

SLOW = [0]


def _norm(x):
    return "".join(str(x).split()).lower().strip("$.")


@functools.lru_cache(maxsize=None)
def _match(a, b):
    """answers_match, cached, and given at most 2 s (symbolic checks on long or malformed MATH answers can stall);
    on time-out it falls back to comparing the answers as normalised text."""
    if _norm(a) == _norm(b):
        return True
    def stop(*_):
        raise TimeoutError
    old = signal.signal(signal.SIGALRM, stop); signal.alarm(2)
    try:
        return bool(_answers_match(a, b))
    except TimeoutError:
        SLOW[0] += 1
        return False
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)


def answers_match(a, b):
    return _match(str(a), str(b))


def groups(ans):
    """answers (dict agent -> answer) -> list of representative answers, merged by answers_match."""
    reps = []
    for x in ans.values():
        if not any(answers_match(x, g) for g in reps):
            reps.append(x)
    return reps


def tally(ans, w):
    t = {}
    for a, x in ans.items():
        for g in t:
            if answers_match(x, g):
                t[g] += w.get(a, 0.0); break
        else:
            t[x] = w.get(a, 0.0)
    if not any(v > 0 for v in t.values()):          # all weights zero -> one agent one vote
        return tally(ans, {a: 1.0 for a in ans})
    return max(t, key=t.get)


def chance_logodds(p, k):
    """log-odds against guessing among k candidate answers: log(p (k-1) / (1-p)), clipped at 0."""
    p = min(max(p, 0.02), 0.98)
    return max(0.0, math.log(p * max(k - 1, 1) / (1 - p)))


RULES = {   # name -> f(prestige dict, final answers, round-1 answers) -> weights
    "majority":       lambda p, fin, r1: {a: 1.0 for a in fin},
    "linear":         lambda p, fin, r1: dict(p),
    "logodds_clip0":  lambda p, fin, r1: {a: max(0.0, logodds(v)) for a, v in p.items()},
    "logodds_chance": lambda p, fin, r1: {a: chance_logodds(v, len(groups(r1))) for a, v in p.items()},
    "follow_top":     lambda p, fin, r1: {a: (1.0 if a == max(p, key=p.get) else 0.0) for a in p},
}


def finals(d, side):
    return {a: v[-1][0] for a, v in d[side]["rounds"].items()}


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
    r0 = {r["pid"]: r for r in rows if r["kind"] == "r0"}
    deb = defaultdict(dict)
    for r in rows:
        if r["kind"] == "debate":
            deb[r["policy"]][r["pid"]] = r
    return cfg, r0, deb


def acc_of(d, rule, warm, r0):
    """mean over the two seatings of correctness under a vote rule (one-agent-one-vote during warm-up)."""
    s = 0
    for side in ("canon", "order"):
        fin = finals(d, side)
        w = RULES[rule](d["prestige"], fin, {a: t["answer"] for a, t in r0[d["pid"]]["turns"].items()}) \
            if d["pid"] >= warm else {a: 1.0 for a in fin}
        s += answers_match(tally(fin, w), d["truth"])
    return s / 2


def line(name, m, base, ks):
    diff = [m[i] - base[i] for i in ks]
    lo, hi = boot_ci(diff)
    return f"    {name:28s} {sum(m[i] for i in ks) / len(ks):6.1%}   {sum(diff) / len(ks):+6.1%} [{lo:+.1%}, {hi:+.1%}]"


def analyse(path):
    cfg, r0, deb = load(path)
    warm, ids = cfg["warmup"], cfg["agents"]
    both = sorted(set(deb.get("prestige", {})) & set(deb.get("all_speak", {})))
    top_alone = {i: answers_match(r0[i]["turns"][max(deb["prestige"][i]["prestige"],
                                                     key=deb["prestige"][i]["prestige"].get)]["answer"],
                                  r0[i]["truth"]) for i in both} if both else {}
    print(f"\n=== {path}\n{len(r0)} questions, {len(both)} contested with both debates, warm-up {warm}")
    if not both:
        print("needs both prestige and all_speak debates"); return
    base = {i: acc_of(deb["all_speak"][i], "majority", warm, r0) for i in both}

    # ---- A. hold-out choice of vote rule (prestige debates) ----
    even = [i for i in both if i % 2 == 0 and i >= warm]
    odd = [i for i in both if i % 2 == 1 and i >= warm]
    pre = {r: {i: acc_of(deb["prestige"][i], r, warm, r0) for i in both} for r in RULES}
    pick = max(RULES, key=lambda r: sum(pre[r][i] for i in even))
    print("\nA. vote rule chosen on even questions, tested on odd (after warm-up); contested accuracy, vs all_speak")
    print(f"    chosen on even: {pick}")
    print(line(f"prestige + {pick} (odd only)", pre[pick], base, odd))
    print(line("prestige + majority (odd only)", pre["majority"], base, odd))
    print("  all rules, all contested questions (exploratory):")
    for r in RULES:
        print(line(f"prestige + {r}", pre[r], base, both))
    print(f"    best agent alone (round 1)   {sum(top_alone.values()) / len(both):6.1%}")

    # ---- B. structure vs vote ----
    print("\nB. who speaks x how the vote counts (contested accuracy, both seatings)")
    print(f"    {'':12s}" + "".join(f"{r:>16s}" for r in ("majority", "linear", "follow_top")))
    for pol in ("prestige", "all_speak"):
        cells = [sum(acc_of(deb[pol][i], r, warm, r0) for i in both) / len(both)
                 for r in ("majority", "linear", "follow_top")]
        print(f"    {pol:12s}" + "".join(f"{c:16.1%}" for c in cells))

    # ---- C. dynamics ----
    print("\nC. debate dynamics (first seating), by how many agents were right after round 1")
    for pol in ("prestige", "all_speak"):
        g = defaultdict(lambda: [0, 0])
        gain = {a: [0, 0] for a in ids}
        for i in both:
            d = deb[pol][i]; n = len(ids)
            k = sum(answers_match(t["answer"], d["truth"]) for t in r0[i]["turns"].values())
            key = "none right" if k == 0 else "right minority" if k <= (n - 1) // 2 else "right majority"
            fin = finals(d, "canon")
            g[key][0] += 1
            g[key][1] += answers_match(tally(fin, {a: 1.0 for a in fin}), d["truth"])
            for a in ids:
                gain[a][0] += answers_match(r0[i]["turns"][a]["answer"], d["truth"])
                gain[a][1] += answers_match(fin[a], d["truth"])
        print(f"  {pol}: final majority right in  " + ", ".join(
            f"{k} {v[1]}/{v[0]} ({v[1] / v[0]:.0%})" for k, v in sorted(g.items()) if v[0]))
        print("    each agent, right answers round 1 -> final: " + ", ".join(
            f"{a} {v[0]}->{v[1]}" for a, v in gain.items()))

    # ---- D. position effect ----
    print("\nD. position effect in prestige debates with exactly two answers after round 1 (first seating)")
    sw = {("last", True): [0, 0], ("last", False): [0, 0], ("first", True): [0, 0], ("first", False): [0, 0]}
    for i in both:
        d = deb["prestige"][i]
        r1 = {a: v[0][0] for a, v in d["canon"]["rounds"].items()}
        reps = groups(r1)
        if len(reps) != 2 or any(len(v) < 2 for v in d["canon"]["rounds"].values()):
            continue
        spk = d["canon"]["speakers"][:2]               # round-1 board: less trusted first, most trusted last
        first, last = r1[spk[0]], r1[spk[1]]
        for a, v in d["canon"]["rounds"].items():
            nxt = v[1][0]
            if answers_match(v[0][0], first):           # holds the first-argued answer: can switch to last
                sw[("last", answers_match(last, d["truth"]))][0] += 1
                sw[("last", answers_match(last, d["truth"]))][1] += answers_match(nxt, last)
            elif answers_match(v[0][0], last):
                sw[("first", answers_match(first, d["truth"]))][0] += 1
                sw[("first", answers_match(first, d["truth"]))][1] += answers_match(nxt, first)
    for (pos, right), (n, k) in sw.items():
        if n:
            print(f"    switch to the answer argued {pos:5s} when it is {'right' if right else 'wrong'}: "
                  f"{k}/{n} ({k / n:.0%})")
    print("    (in the prestige design the last answer is also the most trusted, so position and trust are tied)")
    if SLOW[0]:
        print(f"\n(note: {SLOW[0]} answer comparisons took over 2 s and were compared as plain text instead)")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyse(p)
