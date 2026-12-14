"""Fig. 2: interval score on new units against the source ratio a, and with a chosen by leave-one-unit-out (dashed).
Reads tables/fig2_anchor.csv written by analysis/make_tables.py. Usage: python analysis/make_fig2.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "tables" / "fig2_anchor.csv")
COL = {"SSO-SI": "#1f5fa8", "RS": "#8a8a8a"}
MK = {"SSO-SI": "o", "RS": "s"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.35))
panels = [("N-CMAPSS", 5, "N-CMAPSS: best with\nno source data"), ("Batteries", 10, "Batteries: best with\nsome source data")]
for ax, (lab, k, title) in zip(axes, panels):
    sub = df[(df.dataset == lab) & (df.k == k)]
    ys = []
    for m in ("RS", "SSO-SI"):
        s = sub[(sub.method == m) & (sub.ratio != "auto")].copy()
        s["a"] = s.ratio.astype(float)
        s = s.sort_values("a")
        ys.append(s.IS.values)
        ax.plot(np.arange(5), s.IS, color=COL[m], marker=MK[m], ms=3.5, lw=1.3 if m == "SSO-SI" else 1.0, zorder=3)
        auto = sub[(sub.method == m) & (sub.ratio == "auto")].IS.iloc[0]
        ax.axhline(auto, color=COL[m], ls=(0, (3, 2)), lw=0.9, zorder=2)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0", "1", "2", "4", "8"])
    ax.set_xlabel("Source ratio $a$")
    ax.set_title(title, fontsize=8, loc="left")
    ax.margins(0.06)
    if lab == "Batteries":
        ax.set_xlim(-0.35, 6.3)
        for y, m in zip(ys, ("RS", "SSO-SI")):
            ax.text(4.25, y[-1], m, color=COL[m], fontsize=7, va="center")
        ax.text(0.98, 0.97, "↓ lower = better", transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#6B6B6B")
axes[0].set_ylabel("Interval score")
for ax, letter in zip(axes, "ab"):
    ax.text(-0.25 if letter == "a" else -0.12, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
fig.tight_layout(w_pad=1.2)
out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "fig2_anchor.png")
print("saved", out / "fig2_anchor.png")
