"""D = stated confidence - prestige, over a moving window of questions, AFTER the warm-up. Any prestige_mad store.
    python3 d_over_time_v2.py STORE1 STORE2 ... --titles "a" "b" ... --window 50 --out fig.png
Prestige here is each agent's running accuracy before question t, as in the run (fixed at 0.5 during the
warm-up, which is shaded; --skip-warmup leaves those questions out). D is averaged over the last --window
questions rather than from question 1, so the warm-up does not linger in the line after it ends. A flat line means calibration is not changing; a line falling toward 0 would mean it improves."""
import argparse, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"expert": "7B expert", "weak1": "3B #1", "weak2": "3B #2", "weak3": "3B #3", "weak4": "3B #4",
         "qwen2_7b": "Qwen2-7B", "qwen25_7b": "Qwen2.5-7B", "qwen25_coder7b": "Qwen2.5-Coder-7B",
         "qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B", "ministral3_8b": "Ministral-3-8B",
         "nemotron_8b": "Nemotron-8B", "gemma3_4b": "Gemma-3-4B", "phi4_mini": "Phi-4-mini"}
ap = argparse.ArgumentParser(); ap.add_argument("stores", nargs="+"); ap.add_argument("--titles", nargs="+")
ap.add_argument("--window", type=int, default=50); ap.add_argument("--cols", type=int, default=0, help="panels per row (default: 2x2 for four stores)"); ap.add_argument("--skip-warmup", action="store_true"); ap.add_argument("--out", default="d_over_time.png"); a = ap.parse_args()
import math
ncol = a.cols or (2 if len(a.stores) == 4 else len(a.stores))
nrow = math.ceil(len(a.stores) / ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(max(7.5, 6.4 * ncol), 4.6 * nrow + 0.6), sharey=True, squeeze=False)
axes = [ax for row in axes for ax in row]
for ax in axes[len(a.stores):]:
    ax.set_visible(False)
for k, (path, ax) in enumerate(zip(a.stores, axes)):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
    Ds = sorted([r for r in rows if r["kind"] == "D"], key=lambda r: r["pid"])
    ids = cfg["agents"]; W = cfg["warmup"]; n = len(Ds)
    finalp = {x: Ds[-1]["p"][x] for x in ids}
    order = sorted(ids, key=finalp.get, reverse=True)
    ax.axvspan(0, W, color=GRID, alpha=0.6, lw=0)
    ax.text(W / 2, 0.97, ("warm-up\n(left out)" if a.skip_warmup else "warm-up\n(p = 0.5)"), ha="center", va="top", fontsize=8.5, color=INK2, transform=ax.get_xaxis_transform())
    ends = []
    for j, x in enumerate(order):
        s0 = W if a.skip_warmup else 0
        d = [r["D"][x] for r in Ds[s0:]]
        run = [sum(d[max(0, t - a.window + 1):t + 1]) / (t + 1 - max(0, t - a.window + 1)) for t in range(len(d))]
        c = PAL[j % len(PAL)]
        ax.plot(range(s0 + 1, n + 1), run, color=c, lw=2.4 if j == 0 else 1.6)
        ends.append([run[-1], f"{NAMES.get(x, x)}  {run[-1]:+.2f} (acc {finalp[x]:.0%})", c])
    ends.sort(key=lambda e: -e[0])                      # spread labels so they do not overlap
    for i in range(1, len(ends)):
        if ends[i - 1][0] - ends[i][0] < 0.045:
            ends[i][0] = ends[i - 1][0] - 0.045
    for y, txt, c in ends:
        ax.text(n * 1.02, y, txt, va="center", fontsize=8.5, color=INK)
        ax.plot([n, n * 1.015], [y, y], color=c, lw=1.2)
    ax.axhline(0, color=INK2, lw=1)
    ax.text(n * 0.98, 0.01, "calibrated (D = 0)", ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xlim(0, n * 1.55); ax.set_ylim(-0.05, 1.0)
    ax.set_xticks([t for t in range(0, n + 1, 100)])
    ax.set_xlabel("questions seen (t)", color=INK)
    if k % ncol == 0: ax.set_ylabel(f"D = confidence - prestige\n(mean of last {a.window} questions)", color=INK)
    ax.set_title(a.titles[k] if a.titles else path, loc="left", fontsize=11.5, color=INK)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
import textwrap
note = (f"Round-1 answers. D averaged over the last {a.window} questions" + (", warm-up left out." if a.skip_warmup else "; during the shaded warm-up prestige is fixed at 0.5, so D there is confidence - 0.5.") + f" Labels: final D (accuracy = final prestige). "
         "A flat line means each agent's calibration stays the same; nothing in these runs teaches agents to recalibrate.")
fig.text(0.01, 0.01, textwrap.fill(note, int(fig.get_figwidth() * 17)), fontsize=8.5, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.11 / nrow, 1, 1), w_pad=2, h_pad=2.5)
fig.savefig(a.out, dpi=170, facecolor="white"); print("wrote", a.out)
