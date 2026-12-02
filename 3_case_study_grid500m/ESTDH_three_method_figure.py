# -*- coding: utf-8 -*-
"""
One figure for the paper combining the three relocation-penalty sweeps
(P = 90): columns ESTDH-T / ESTDH-S / ESTDH-TS, rows average response time
and relocations used, shared x = relocation budget m_p per ambulance and a
shared y-scale per row so the three methods compare directly. Times New
Roman text, STIX math, fonts embedded (pdf.fonttype 42).

ESTDH-TS is read from the Mac re-run (folder 33) once it holds all 25
configurations, otherwise from the earlier run (folder 32).

Writes ESTDH_penalty_sweep_combined.{pdf,png} next to this script.

Run:  ~/anaconda3_x86/bin/python ESTDH_three_method_figure.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDERS = {
    "ESTDH-T": ["30 ESTDH_T penalty sweep p=90 qp=300 o=4 v=4 This is the data "
                "for the case study pure temporal decomposition"],
    "ESTDH-S": ["31 ESTDH penalty sweep p=90 qp=300 border=10"],
    "ESTDH-TS": ["33 ESTDH_TS penalty sweep p=90 qp=300 o=4 v=4 border=10 Mac",
                 "32 ESTDH_TS penalty sweep p=90 qp=300 o=4 v=4 border=10"],
}
OUT = os.path.join(SCRIPT_DIR, "ESTDH_penalty_sweep_combined")

# Reference categorical palette, slots 1-4 in fixed order (validated:
# adjacent CVD dE >= 9.1); every series also has its own marker shape.
SERIES = {0.0: ("#2a78d6", "o"), 0.01: ("#eb6834", "s"),
          0.1: ("#1baf7a", "^"), 1.0: ("#eda100", "D")}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(method):
    for folder in FOLDERS[method]:
        f = os.path.join(SCRIPT_DIR, folder, "sweep_summary.csv")
        if os.path.isfile(f):
            d = pd.read_csv(f)
            if len(d) == 25 or folder == FOLDERS[method][-1]:
                print(f"[data] {method}: {folder} ({len(d)} configs)")
                if "zones_time_limited" not in d:
                    d["zones_time_limited"] = 0
                return d
    raise FileNotFoundError(method)


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
    })
    data = {m: load(m) for m in FOLDERS}
    m_levels = sorted(data["ESTDH-T"]["m_p"].unique())
    xpos = {m: k for k, m in enumerate(m_levels)}
    P = int(data["ESTDH-T"]["P"].iloc[0])

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True,
                             sharey="row",
                             gridspec_kw={"hspace": 0.12, "wspace": 0.08})
    # Only the marked budgets were solved; the thin lines are a visual
    # guide across the (unequally spaced) budget levels, not interpolation.
    MS, LW = 3.4, 1.0
    for c, (method, df) in enumerate(data.items()):
        top, bot = axes[0, c], axes[1, c]
        base = df[df["m_p"] == 0]
        for eps, (color, marker) in SERIES.items():
            d = pd.concat([base, df[(df["penalty"] == eps) & (df["m_p"] > 0)]])
            d = d.sort_values("m_p")
            x = [xpos[m] for m in d["m_p"]]
            lim = d["zones_time_limited"].fillna(0).to_numpy() > 0
            for ax, col in ((top, "avg_response_time_min"),
                            (bot, "relocations_used")):
                y = d[col].to_numpy()
                ax.plot(x, y, color=color, lw=LW, alpha=0.9, zorder=2)
                ax.plot([xi for xi, f in zip(x, lim) if not f],
                        [yi for yi, f in zip(y, lim) if not f],
                        ls="none", marker=marker, ms=MS, color=color,
                        mec="none", zorder=3)
                # hollow marker: a zone stopped at its time limit above 1%
                ax.plot([xi for xi, f in zip(x, lim) if f],
                        [yi for yi, f in zip(y, lim) if f],
                        ls="none", marker=marker, ms=MS, mfc="white",
                        mec=color, mew=0.8, zorder=4)
        bot.plot(range(len(m_levels)), [P * m for m in m_levels], color=MUTED,
                 lw=0.8, ls=(0, (4, 2)), zorder=1)
        top.set_title(f"({'abc'[c]}) {method}", color=TEXT, pad=4)

    axes[0, 0].set_ylabel("Average response time (min)")
    axes[1, 0].set_ylabel("Relocations used per day")
    axes[1, 0].set_yscale("symlog", linthresh=10)
    # fixed range: symlog autoscaling pads below 0 into negative values
    axes[1, 0].set_ylim(-2, 3500)
    axes[1, 0].set_yticks([0, 10, 100, 1000])
    axes[1, 0].set_yticklabels(["0", "10", "100", "1000"])
    for ax in axes[1]:
        ax.set_xticks(range(len(m_levels)))
        ax.set_xticklabels([str(m) for m in m_levels])
        ax.set_xlim(-0.35, len(m_levels) - 0.65)
    axes[1, 1].set_xlabel(r"Relocation budget per ambulance, $m_p$")
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.6)

    handles = [Line2D([], [], color=c, lw=LW, marker=mk, ms=MS, mec="none",
                      label=rf"$\epsilon = {e:g}$")
               for e, (c, mk) in SERIES.items()]
    handles.append(Line2D([], [], color=MUTED, lw=0.8, ls=(0, (4, 2)),
                          label=rf"budget $P\,m_p$ ($P={P}$)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.905), handlelength=2.0,
               handletextpad=0.5, columnspacing=1.4)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight")
        print(f"[plot] -> {OUT}.{ext}")


if __name__ == "__main__":
    main()
