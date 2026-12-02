# -*- coding: utf-8 -*-
"""
Two-panel figure of the ESTDH_T relocation-penalty sweep
(ESTDH_T_penalty_sweep.py -> sweep_summary.csv), shared x = relocation
budget m_p per ambulance:

  top    : average response time (min) of the committed plan
  bottom : relocations used, with the total budget P * m_p dashed

One line per penalty eps. m_p = 0 is solved once (eps has no effect) and
drawn as the common starting point of every line.

Run:  ~/anaconda3_x86/bin/python ESTDH_T_penalty_sweep_plot.py ["<sweep folder>" ["<title>"]]
      (defaults: the ESTDH_T sweep folder and title)
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SWEEP_DIR = os.path.join(SCRIPT_DIR, "30 ESTDH_T penalty sweep p=90 qp=300 o=4 v=4 This is the data for the case study pure temporal decomposition")

# Reference categorical palette, slots 1-4 in fixed order (validated:
# adjacent CVD dE >= 9.1). Slots 3-4 are below 3:1 contrast, so every line
# also carries its own marker shape and a direct label.
SERIES = {0.0: ("#2a78d6", "o"), 0.01: ("#eb6834", "s"),
          0.1: ("#1baf7a", "^"), 1.0: ("#eda100", "D")}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main(sweep_dir=SWEEP_DIR, title_method="ESTDH_T"):
    df = pd.read_csv(os.path.join(sweep_dir, "sweep_summary.csv"))
    P = int(df["P"].iloc[0])
    base = df[df["m_p"] == 0]
    m_levels = sorted(df["m_p"].unique())
    xpos = {m: k for k, m in enumerate(m_levels)}   # evenly spaced categories

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED,
                         "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1],
                                                "hspace": 0.08})

    ends = []   # (label, x, y) of each line's right end, for direct labels
    for eps, (color, marker) in SERIES.items():
        d = pd.concat([base, df[(df["penalty"] == eps) & (df["m_p"] > 0)]])
        d = d.sort_values("m_p")
        if len(d) < 2:
            continue
        x = [xpos[m] for m in d["m_p"]]
        label = f"ε = {eps:g}"
        for ax, col in ((ax1, "avg_response_time_min"), (ax2, "relocations_used")):
            ax.plot(x, d[col], color=color, lw=2, marker=marker, ms=7,
                    mec="white", mew=1.5, label=label, zorder=3)
            # hollow marker: a zone solve stopped at its time limit above
            # the MIP gap (spatial sweep only; see zone_mip_gaps)
            lim = d["zones_time_limited"].fillna(0).to_numpy() > 0 \
                if "zones_time_limited" in d else []
            for xi, yi, flag in zip(x, d[col], lim):
                if flag:
                    ax.plot(xi, yi, marker=marker, ms=7, mfc="white",
                            mec=color, mew=1.8, zorder=4)
        ends.append((label, x[-1], d["relocations_used"].iloc[-1]))

    # total budget P * m_p
    ax2.plot([xpos[m] for m in m_levels], [P * m for m in m_levels],
             color=MUTED, lw=1.2, ls="--", label=f"budget ({P} × m_p)",
             zorder=2)

    ax1.set_ylabel("Average response time (min)")
    ax2.set_ylabel("Relocations used (per day)")
    ax2.set_yscale("symlog", linthresh=10)
    ax2.set_xlabel("Relocation budget per ambulance, m_p")
    ax2.set_xticks(range(len(m_levels)))
    ax2.set_xticklabels([str(m) for m in m_levels])
    ax2.set_xlim(-0.3, len(m_levels) - 0.3)

    # Direct labels at the right end of each line, pushed apart vertically
    # (in screen points) so that lines ending close together stay legible.
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    placed = sorted(((ax2.transData.transform((x, y))[1] * to_pt, label, x, y)
                     for label, x, y in ends))
    min_gap, prev = 11.0, None
    for y_pt, label, x, y in placed:
        target = y_pt if prev is None else max(y_pt, prev + min_gap)
        ax2.annotate(label, (x, y), xytext=(8, target - y_pt),
                     textcoords="offset points", va="center", fontsize=9,
                     color=TEXT)
        prev = target
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # legend above the plot area so it never covers a data point
    ax1.legend(frameon=False, ncol=4, loc="lower left",
               bbox_to_anchor=(0.0, 1.0), fontsize=9, borderaxespad=0.2)
    ax2.legend(handles=[ax2.get_lines()[-1]], frameon=False, loc="upper left",
               fontsize=9)
    fig.suptitle(f"{title_method}, P = {P}: relocation penalty ε vs. budget", y=0.97,
                 x=0.08, ha="left", fontsize=12, color=TEXT)

    if "zones_time_limited" in df and (df["zones_time_limited"].fillna(0) > 0).any():
        worst = df["max_zonal_mip_gap"].max()
        fig.text(0.08, 0.005, "Hollow markers: at least one zone stopped at its "
                 f"{int(df['zone_time_limit_s'].dropna().iloc[-1]) if pd.api.types.is_numeric_dtype(df['zone_time_limit_s']) else 1800} s "
                 f"time limit (largest zone gap {worst:.2%}).",
                 fontsize=8.5, color=MUTED, ha="left")

    for ext in ("png", "pdf"):
        out = os.path.join(sweep_dir, f"penalty_sweep.{ext}")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"[plot] -> {out}")


if __name__ == "__main__":
    main(*[os.path.join(SCRIPT_DIR, a) if k == 0 else a
           for k, a in enumerate(sys.argv[1:3])])
