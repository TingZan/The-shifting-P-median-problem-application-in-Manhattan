# -*- coding: utf-8 -*-
"""
LaTeX tables for the three-method 3^3 factorial (ESTDH_factorial_three_methods.py):
one design-and-results table per method (the format of the paper's Table 6),
one combined blocked-ANOVA table and one table of marginal means.
Reads the summaries / minitab / ANOVA files of OUT_ROOT and writes
factorial_tables.tex next to them.

Run:  python ESTDH_factorial_latex.py
"""
import os

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(SCRIPT_DIR, "39 Factorial full availability penalty=0.1")
METHODS = [("ESTDH-S", "estdh_s", "s"), ("ESTDH-T", "estdh_t", "t"),
           ("ESTDH-TS", "estdh_ts", "ts")]
LEVEL = {"Low": "Low", "Medium": "Medium", "High": "High"}
SOURCES = ["Replication", "P", "q_p", "m_p", "P x q_p", "P x m_p",
           "q_p x m_p", "P x q_p x m_p", "Error", "Total"]
SOURCE_TEX = {"Replication": "Replication (block)", "P": "$P$", "q_p": "$q_p$",
              "m_p": "$m_p$", "P x q_p": r"$P\times q_p$",
              "P x m_p": r"$P\times m_p$", "q_p x m_p": r"$q_p\times m_p$",
              "P x q_p x m_p": r"$P\times q_p\times m_p$",
              "Error": "Error", "Total": "Total"}


def sc(label):
    return r"\textsc{" + label + "}"


def design_table(label, tag, key):
    s = pd.read_csv(os.path.join(OUT_ROOT, label, f"{tag}_27runs_summary.csv"))
    s = s.sort_values("Run")
    gap_note = ("maximum MIP gap over the 12 rolling-horizon windows"
                if key == "t" else
                "maximum MIP gap over the zone" +
                ("-window" if key == "ts" else "") + " problems")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (r"\caption{Full $3^3$ factorial design and summary results of "
         + sc(label) + r" under full availability ($A_{pl}=1$) and relocation "
         r"penalty $\epsilon=0.1$. Gap (\%) is the " + gap_note + ".}"),
        rf"\label{{tab:doe_{key}}}",
        r"\renewcommand{\arraystretch}{1.1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}c ccc cc cc c c@{}}",
        r"\toprule",
        (r"\multirow{2}{*}{Run} & \multicolumn{3}{c}{Factor Levels} "
         r"& \multicolumn{2}{c}{Computational Performance} "
         r"& \multicolumn{2}{c}{Expected Result} "
         r"& Simulated Result ($R=100$, 95\% CI) "
         r"& \multirow{2}{*}{Relocations Budget/Used} \\"),
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){9-9}",
        (r" & $P$ & $q_p$ & $m_p$ & CPU Time (s) & Gap (\%) & $Z$ & $\bar{T}$ "
         r"& $\bar{T}_{sim}$ & \\"),
        r"\midrule",
    ]
    for i, r in enumerate(s.itertuples()):
        if i and i % 9 == 0:
            lines.append(r"\midrule")
        lines.append(
            f"{r.Run} & {LEVEL[r.P_level]} & {LEVEL[r.q_p_level]} & "
            f"{LEVEL[r.m_p_level]} & {r.SolveRuntime_s:.2f} & "
            f"{100 * r.MaxMIPGap:.2f} & {r.Objective:.2f} & "
            f"{r.AvgResponseTime:.3f} & {r.FinalMeanResponseTime:.3f} "
            f"($\\pm${r.FinalCI95Halfwidth:.3f}) & "
            f"{int(r.RelocationsBudget)}/{int(r.RelocationsUsed)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    return "\n".join(lines)


def fmt_p(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def anova_table():
    tabs = {label: pd.read_csv(os.path.join(OUT_ROOT, label, f"{tag}_anova.csv"),
                               index_col=0)
            for label, tag, _ in METHODS}
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (r"\caption{Blocked ANOVA of the simulated average response time "
         r"(27 factor combinations $\times$ 100 matched replications $=$ 2,700 "
         r"observations per method; full availability, $\epsilon=0.1$).}"),
        r"\label{tab:anova_three}",
        r"\renewcommand{\arraystretch}{1.1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c ccc ccc ccc@{}}",
        r"\toprule",
        (r"\multirow{2}{*}{Source} & \multirow{2}{*}{DF} & "
         + " & ".join(rf"\multicolumn{{3}}{{c}}{{{sc(label)}}}"
                      for label, _, _ in METHODS) + r" \\"),
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
        " & & " + " & ".join(["Adj.\\ SS & $F$ value & $p$ value"] * 3) + r" \\",
        r"\midrule",
    ]
    for src in SOURCES:
        if src == "Total":
            lines.append(r"\midrule")
        first = tabs[METHODS[0][0]].loc[src]
        cells = [SOURCE_TEX[src], f"{int(first['DF'])}"]
        for label, _, _ in METHODS:
            row = tabs[label].loc[src]
            cells.append(f"{row['Adj SS']:.2f}")
            if src in ("Error", "Total"):
                cells += ["--", "--"]
            else:
                cells += [f"{row['F value']:.2f}", fmt_p(row["p value"])]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    return "\n".join(lines)


def means_table():
    mt = pd.read_csv(os.path.join(OUT_ROOT, "three_methods_minitab.csv"))
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (r"\caption{Marginal mean simulated response time (minutes) at each "
         r"factor level, averaged over the other two factors and the 100 "
         r"replications.}"),
        r"\label{tab:marginal_three}",
        r"\renewcommand{\arraystretch}{1.1}",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        "Factor & Level & " + " & ".join(sc(m) for m, _, _ in METHODS) + r" \\",
        r"\midrule",
    ]
    names = {"P": "$P$", "q_p": "$q_p$", "m_p": "$m_p$"}
    for f in ("P", "q_p", "m_p"):
        means = mt.pivot_table(index=f, columns="Method", values="ResponseTime")
        for i, (level, row) in enumerate(means.iterrows()):
            lines.append((names[f] if i == 0 else "") + f" & {level} & "
                         + " & ".join(f"{row[m]:.3f}" for m, _, _ in METHODS)
                         + r" \\")
        if f != "m_p":
            lines.append(r"\midrule")
    overall = mt.groupby("Method").ResponseTime.mean()
    lines += [r"\midrule",
              "Overall & & " + " & ".join(f"{overall[m]:.3f}" for m, _, _ in METHODS)
              + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


MILP_RUNS = [1, 5, 9, 11, 15, 16, 21, 22, 26]
COMPARISON = [("MILP", "Monolithic MILP", "milp", len(MILP_RUNS)),
              ("T", "ESTDH-T", "estdh_t", 27), ("S", "ESTDH-S", "estdh_s", 27),
              ("TS", "ESTDH-TS", "estdh_ts", 27)]


def comparison_table():
    """Monolithic MILP against the three heuristics on MILP_RUNS, in the
    format of the paper's tab:method_scale_comparison."""
    data = {}
    for key, label, tag, n in COMPARISON:
        path = os.path.join(OUT_ROOT, label, f"{tag}_{n}runs_summary.csv")
        if os.path.isfile(path):
            data[key] = pd.read_csv(path).set_index("Run")
    if "MILP" not in data:
        print("[latex] no MILP results yet; comparison table skipped")
        return None
    milp = data["MILP"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (r"\caption{Comparison of the monolithic MILP with \textsc{ESTDH-T}, "
         r"\textsc{ESTDH-S}, and \textsc{ESTDH-TS} on the selected benchmark runs "
         r"(full availability, relocation penalty $\epsilon=0.1$).}"),
        r"\label{tab:method_scale_comparison}",
        r"\renewcommand{\arraystretch}{1.1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccclrrrrrr@{}}",
        r"\toprule",
        (r"\multirow{2}{*}{Run} & \multicolumn{3}{c}{Factor Levels} "
         r"& \multirow{2}{*}{Method} & \multirow{2}{*}{$Z$} "
         r"& \multirow{2}{*}{$\bar{T}$ (min)} "
         r"& \multirow{2}{*}{CPU (s)/speedup$^{\mathrm{a}}$} "
         r"& \multirow{2}{*}{Deviation (\%)$^{\mathrm{b}}$} "
         r"& \multirow{2}{*}{Gap (\%)$^{\mathrm{c}}$} "
         r"& \multirow{2}{*}{Relocations allowed/used} \\"),
        r"\cmidrule(lr){2-4}",
        r" & $P$ & $q_p$ & $m_p$ & & & & & & & \\",
        r"\midrule",
    ]
    for n_run, run in enumerate(MILP_RUNS):
        if run not in milp.index:
            continue
        m = milp.loc[run]
        levels = (m.P_level, m.q_p_level, m.m_p_level)
        for i, (key, label, _, _) in enumerate(COMPARISON):
            r = data[key].loc[run]
            cpu = float(r.SolveRuntime_s)
            if key == "MILP":
                name = "Monolithic MILP"
                cpu_txt = f"{cpu:.2f}" + (r"$^{\dagger}$" if bool(r.TimeLimited) else "") + "/--"
                dev = "--"
            else:
                name = sc(label)
                cpu_txt = f"{cpu:.2f}/{float(m.SolveRuntime_s) / cpu:.2f}"
                dev = f"{100 * (r.Objective - m.Objective) / m.Objective:.2f}"
            first = (rf"\multirow{{4}}{{*}}{{{run}}} & "
                     + " & ".join(rf"\multirow{{4}}{{*}}{{{lv}}}" for lv in levels)
                     if i == 0 else " & & &")
            lines.append(f"{first} & {name} & {r.Objective:.2f} & "
                         f"{r.AvgResponseTime:.3f} & {cpu_txt} & {dev} & "
                         f"{100 * r.MaxMIPGap:.2f} & "
                         f"{int(r.RelocationsBudget)}/{int(r.RelocationsUsed)} \\\\")
        if n_run < len(MILP_RUNS) - 1:
            lines.append(r"\midrule" if run in (9, 16) else r"\cmidrule(lr){1-11}")
    lines += [
        r"\bottomrule", r"\end{tabular}%", r"}",
        r"\par\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\footnotesize",
        (r"$^{\mathrm{a}}$ Total Gurobi solve time; speedup $=T_{\mathrm{MILP}}/T$ of the "
         r"heuristic. All methods were solved with Gurobi 12.0.1 on the same machine "
         r"(Intel Core i9-12900K, four threads per run, four runs at a time). "
         r"$^{\mathrm{b}}$ $100\,(Z-Z_{\mathrm{MILP}})/Z_{\mathrm{MILP}}$; a negative value "
         r"means that the heuristic found a better solution than the MILP incumbent. "
         r"$^{\mathrm{c}}$ Monolithic MILP: terminal MIP gap; heuristics: largest MIP gap "
         r"among their window, zone, or zone-window problems, on the penalized objective. "
         r"$^{\dagger}$ The monolithic MILP reached the 3{,}600~s time limit; $Z$ is its "
         r"best incumbent."),
        r"\end{minipage}",
        r"\end{table}", ""]
    out = os.path.join(OUT_ROOT, "comparison_table.tex")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"-> {out}")
    return out


def interaction_figure():
    """Top row: mean simulated response time against q_p for each P;
    bottom row: change against m_p relative to m_p = 3 for each P.
    One column per method, rows share their y-scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mt = pd.read_csv(os.path.join(OUT_ROOT, "three_methods_minitab.csv"))
    colors = {5: "#2a78d6", 10: "#eb6834", 15: "#1baf7a"}   # reference slots 1-3
    markers = {5: "o", 10: "s", 15: "^"}
    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted, "axes.titlecolor": ink})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey="row")
    for col, (label, _, _) in enumerate(METHODS):
        d = mt[mt.Method == label]
        top = d.pivot_table(index="P", columns="q_p", values="ResponseTime")
        mid = d.pivot_table(index="P", columns="m_p", values="ResponseTime")
        delta = mid.sub(mid[3], axis=0)
        for row, (table, xlabel) in enumerate(((top, "$q_p$"), (delta, "$m_p$"))):
            ax = axes[row, col]
            x = range(len(table.columns))
            labelled = row == 0 and col == 0      # lines well apart only there
            for P in table.index:
                ax.plot(x, table.loc[P].values, color=colors[P], marker=markers[P],
                        markersize=5, linewidth=1.5, label=f"$P={P}$",
                        markeredgecolor="white", markeredgewidth=0.8)
                if labelled:
                    ax.annotate(f"$P={P}$", (len(table.columns) - 1, table.loc[P].values[-1]),
                                xytext=(5, 0), textcoords="offset points",
                                va="center", fontsize=7, color=muted)
            ax.set_xticks(list(x), [str(c) for c in table.columns])
            ax.set_xlim(-0.3, len(table.columns) - 1 + (0.75 if labelled else 0.3))
            ax.set_xlabel(xlabel)
            ax.grid(axis="y", color=grid, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if row == 1:
                ax.axhline(0, color="#898781", linewidth=0.8, zorder=1)
            if row == 0:
                ax.set_title(label, fontsize=9)
        axes[0, 0].set_ylabel("Mean response time (min)")
        axes[1, 0].set_ylabel("Change vs. $m_p=3$ (min)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(OUT_ROOT, "factorial_interaction_three_methods.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print(f"-> {out}")


def main():
    parts = ["% Generated by ESTDH_factorial_latex.py from the results in",
             f"% '{os.path.basename(OUT_ROOT)}'. Needs booktabs, multirow, graphicx.",
             ""]
    parts += [design_table(*m) for m in METHODS]
    parts += [anova_table(), means_table()]
    out = os.path.join(OUT_ROOT, "factorial_tables.tex")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"-> {out}")
    interaction_figure()
    comparison_table()


if __name__ == "__main__":
    main()
