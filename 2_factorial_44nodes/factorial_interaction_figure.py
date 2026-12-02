# Interaction figure of the factorial design from the expected average response
# time (same layout and style as ESTDH_factorial_latex.interaction_figure).
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d_all = pd.read_csv(sys.argv[1]); out = sys.argv[2]
METHODS = [("ESTDH-S", "S"), ("ESTDH-T", "T"), ("ESTDH-TS", "TS")]
colors = {5: "#2a78d6", 10: "#eb6834", 15: "#1baf7a"}
markers = {5: "o", 10: "s", 15: "^"}
ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted, "axes.titlecolor": ink})
fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey="row")
for col, (label, key) in enumerate(METHODS):
    d = d_all[d_all.method == key]
    top = d.pivot_table(index="P", columns="q", values="T")
    mid = d.pivot_table(index="P", columns="m", values="T")
    delta = mid.sub(mid[3], axis=0)
    for row, (table, xlabel) in enumerate(((top, "$q_p$"), (delta, "$m_p$"))):
        ax = axes[row, col]
        x = range(len(table.columns))
        labelled = row == 0 and col == 0
        for P in table.index:
            ax.plot(x, table.loc[P].values, color=colors[P], marker=markers[P], markersize=5,
                    linewidth=1.5, label=f"$P={P}$", markeredgecolor="white", markeredgewidth=0.8)
            if labelled:
                ax.annotate(f"$P={P}$", (len(table.columns) - 1, table.loc[P].values[-1]),
                            xytext=(5, 0), textcoords="offset points", va="center", fontsize=7, color=muted)
        ax.set_xticks(list(x), [str(c) for c in table.columns])
        ax.set_xlim(-0.3, len(table.columns) - 1 + (0.75 if labelled else 0.3))
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=grid, linewidth=0.6); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if row == 1:
            ax.axhline(0, color="#898781", linewidth=0.8, zorder=1)
        else:
            ax.set_title(label, fontsize=9)
axes[0, 0].set_ylabel("Expected response time (min)")
axes[1, 0].set_ylabel("Change vs. $m_p=3$ (min)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("->", out)
