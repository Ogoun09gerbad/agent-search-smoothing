"""Header figure of the README, built from the stored traces.

Run from the repository root:  python figures/make_hero.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_search import load_traces  # noqa: E402
from smoothing import all_distances, select, smooth  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

runs = {name: load_traces(str(ROOT / "results" / name)) for name in ("electricity", "adult")}
H_HALF = len(runs["electricity"]) // 2
H_GRID = np.geomspace(0.02, 3, 25)


def crossfit_optimism(rs):
    """Optimism (reported - test) of arg-max and of config-distance smoothing,
    with the bandwidth tuned on the other half of the runs (as in the notebook)."""
    D = [all_distances(n, P)["config"] for n, P, _ in rs]
    reg = np.array([[n.test.max() - n.test.iloc[select(n, "smooth", D[k], h)] for h in H_GRID]
                    for k, (n, _, _) in enumerate(rs)])
    first = np.arange(len(rs)) < H_HALF
    h_for = {True: H_GRID[np.argmin(reg[~first].mean(0))], False: H_GRID[np.argmin(reg[first].mean(0))]}
    am, sm = [], []
    for k, (n, _, _) in enumerate(rs):
        i = select(n, "argmax"); am.append(n.val[i] - n.test[i])
        s = smooth(n.val.values, D[k], h_for[bool(first[k])]); j = int(np.nanargmax(s))
        sm.append(s[j] - n.test.iloc[j])
    return 100 * np.mean(am), 100 * np.mean(sm)


fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.3), gridspec_kw={"width_ratios": [1.55, 1]})
fig.subplots_adjust(left=0.06, right=0.97, top=0.74, bottom=0.12, wspace=0.28)
fig.text(0.06, 0.95, "An AI agent optimising a noisy score fools itself", fontsize=19,
         fontweight="bold", color=INK, va="top")
fig.text(0.06, 0.875, "Greedy tree search over scikit-learn pipelines · 300 validation rows, 20,000 test rows · "
         "2 datasets × 20 searches × 120 nodes", fontsize=11.5, color=INK2, va="top")

# --- Panel A: one search ------------------------------------------------------
n = runs["electricity"][0][0]
t = np.arange(len(n))
sel = [int(np.argmax(n.val.values[:k + 1])) for k in t]
v, te = 100 * n.val.values[sel], 100 * n.test.values[sel]
a.scatter(t, 100 * n.val, s=9, color=BLUE, alpha=.22, lw=0)
a.scatter(t, 100 * n.test, s=9, color=ORANGE, alpha=.22, lw=0)
a.step(t, v, where="post", color=BLUE, lw=2.2)
a.step(t, te, where="post", color=ORANGE, lw=2.2)
a.set(xlim=(0, len(n) + 26), ylim=(76, 83.6), xlabel="search step", xticks=range(0, len(n) + 1, 20))
a.set_ylabel("accuracy (%)")
a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
for s in ("top", "right"):
    a.spines[s].set_visible(False)
end = len(n) - 1
a.text(end + 2, v[-1], "score the agent sees\n(best validation so far)", color=INK, fontsize=10, va="center")
a.text(end + 2, te[-1] - .55, "true score of that\nsolution (test)", color=INK, fontsize=10, va="center")
a.annotate("", xy=(end - 3, te[-1] + .05), xytext=(end - 3, v[-1] - .05),
           arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
a.text(end - 5, (v[-1] + te[-1]) / 2, f"+{v[-1] - te[-1]:.1f} pts\nwinner's curse", ha="right",
       va="center", fontsize=10.5, fontweight="bold", color=INK)
a.set_title("One search on electricity", loc="left", fontsize=12.5, color=INK, pad=8)

# --- Panel B: optimism of the reported score -----------------------------------
names = list(runs)
vals = {name: crossfit_optimism(runs[name]) for name in names}
y = np.arange(len(names))[::-1]
hgt = .34
for k, name in enumerate(names):
    am, sm = vals[name]
    a_bar = b.barh(y[k] + hgt / 2 + .02, am, height=hgt, color=BLUE)
    s_bar = b.barh(y[k] - hgt / 2 - .02, sm, height=hgt, color=AQUA)
    b.text(am + .08, y[k] + hgt / 2 + .02, f"+{am:.1f}  arg-max", va="center", fontsize=10, color=INK)
    b.text(max(sm, 0) + .08, y[k] - hgt / 2 - .02, f"{sm:+.1f}  smoothed".replace("-", "\u2212"), va="center", fontsize=10, color=INK)
b.axvline(0, color=INK2, lw=1)
b.set_yticks(y, names, fontsize=11, color=INK)
b.tick_params(axis="y", length=0)
b.set(xlim=(-0.8, 4.6), xlabel="reported score − true score (accuracy points)")
b.grid(axis="x", color=GRID, lw=.8); b.set_axisbelow(True)
for s in ("top", "right", "left"):
    b.spines[s].set_visible(False)
b.set_title("Smoothing over similar solutions makes\nthe reported score more honest", loc="left",
            fontsize=12.5, color=INK, pad=8)

out = ROOT / "figures" / "hero.png"
fig.savefig(out, dpi=150, facecolor="white")
print("saved", out, {k: tuple(round(x, 2) for x in v) for k, v in vals.items()})
