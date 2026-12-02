# -*- coding: utf-8 -*-
"""
Replication analysis for ESTDH_T, the safeguarded look-ahead rolling
horizon without districts -- the temporal counterpart of
"ESTDH replication exogenous.py".

For every DOE run of the 3^3 full factorial (P x q_p x m_p) the script
solves ESTDH_T_Exogeous.py once and fixes its committed system-wide
deployment. It then simulates exactly 100 independent Poisson demand days
under the same global nearest-available dispatch rule used by the reported
ESTDH_T objective.

Per-run outputs, in the folder "{Run} ESTDH_T m(p)={m_p} p={P} qp={nJ} o={o} v={v}"
-----------------------------------------------------------------------------
ESTDH_T reports
    estdh_ambulance_trajectory.csv, estdh_ambulance_base_trajectory.csv,
    estdh_demand_assignments.csv, estdh_relocation_ledger.csv,
    estdh_window_log.csv, estdh_t_run_log.csv, logs/ (written by run_estdh)
estdh_replication_sweep.csv
    Prefix statistics for R=1,...,100: cumulative mean and 95% t interval.
estdh_replication_responses.csv
    One raw simulated response time per replication, with DOE factor columns
    suitable for ANOVA. ANOVA must use ResponseTime, not the cumulative mean.
estdh_replication_summary.csv
    Optimization results and gap check, and the replication at which the
    precision convergence criterion is confirmed.
estdh_replication_convergence.png
    Cumulative-mean and relative-half-width convergence plot.

Full-factorial outputs, next to this script (collect_full_factorial)
--------------------------------------------------------------------
estdh_t_27runs_100replications_minitab.csv
    27 x 100 rows with the columns of estdh_27runs_100replications_minitab.csv.
estdh_t_27runs_summary.csv
    One row per run: factor levels, solve time, max window MIP gap, Z, T-bar,
    simulated mean and 95% CI half-width, relocations budget/used.
estdh_t_anova.csv
    Blocked full-factorial ANOVA of ResponseTime (Replication block +
    P * q_p * m_p), written once all 27 runs are present.

Usage
-----
    python ESTDH_T_Replication.py            # every run in RUNS, then collect
    python ESTDH_T_Replication.py 19 25      # only runs 19 and 25
    python ESTDH_T_Replication.py collect    # only rebuild the combined files
"""
import os
import sys
import traceback
import importlib.util
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")          # 不弹窗,直接存成PNG文件
import matplotlib.pyplot as plt
import gurobipy as gp

# ============================ CONFIG ==================================
ESTDH_FILE       = "ESTDH_T_Exogeous.py"  # 纯 look-ahead rolling horizon(不分 district)
AVAILABILITY_CSV = "availability_A.csv" # 原始外生 availability 矩阵
COMMIT_INTERVALS = 4                     # o: 每轮 commit 的时段数
LOOKAHEAD_INTERVALS = 4                  # v: look-ahead 时段数
SAFEGUARD_EPS    = 0.01                  # eps: safeguard (11) 的容差
RELOCATION_TIME_LIMIT = 3600             # stop rule: 每个 window 最小化 relocation 的时间上限(秒);
                                         # None = 每个window都证明最优
RUNS             = list(range(1, 28))    # 要跑的 DOE Run; 1--27 = 全因子 3^3
GUROBI_THREADS   = 2                     # None = Gurobi 默认(用满所有核); 本机 x86
                                         # (Rosetta)下多进程或机器繁忙时 10 线程会严重变慢

MIP_GAP          = 0.01                  # 求解精度(和正式实验保持一致)
R_MIN, R_MAX     = 1, 100                # 始终生成并记录 replication 1--100
TARGET_REL_HW    = 0.02                  # 目标精度:95%CI半宽 <= 均值的2%
MIN_CONVERGENCE_R = 5                    # R<5只记录，不判断收敛
CONVERGENCE_STREAK = 5                   # 连续5个prefix满足精度才确认收敛
SEED             = 42                    # 随机种子(保证结果可复现)
# ======================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# DOE levels (Low, Medium, High) of Table 4; run = 1 + 9*P_idx + 3*q_idx + m_idx,
# the ordering of Table 10.
P_LEVELS = (5, 10, 15)
QP_LEVELS = (5, 10, 20)
MP_LEVELS = (3, 6, 12)

MINITAB_COLUMNS = ["Run", "Replication", "P", "q_total", "q_p", "m_p",
                   "P_level", "q_p_level", "m_p_level", "ResponseTime"]


def doe_run(run):
    """DOE run number 1..27 -> (P, q_p, m_p)."""
    if not 1 <= run <= 27:
        raise ValueError(f"DOE run must be between 1 and 27, got {run}")
    k = run - 1
    return P_LEVELS[k // 9], QP_LEVELS[(k // 3) % 3], MP_LEVELS[k % 3]


def run_folder(run):
    """Output folder of one DOE run, e.g. '27 ESTDH_T m(p)=12 p=15 qp=300 o=4 v=4'
    (qp = total number of candidate sites P*q_p, as in the spatial folders)."""
    P, q_p, m_p = doe_run(run)
    return (f"{run} ESTDH_T m(p)={m_p} p={P} qp={P * q_p} "
            f"o={COMMIT_INTERVALS} v={LOOKAHEAD_INTERVALS}")


def load_estdh_module():
    """Load ESTDH_T_Exogeous.py by path (it loads its own MILP helpers)."""
    path = ESTDH_FILE if os.path.isabs(ESTDH_FILE) \
        else os.path.join(SCRIPT_DIR, ESTDH_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ESTDH module not found: {path}")
    spec = importlib.util.spec_from_file_location("estdh_t", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load ESTDH module specification: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# "模拟一天": 每格按泊松抽当天电话数，使用固定 ESTDH_T 部署对应的
# global nearest-available travel-time table 计算当日平均响应时间。
# ----------------------------------------------------------------------
def make_simulator(lam, tt, L):
    lam_L = lam[:, :L]

    def simulate_one_day(rng):
        while True:
            N = rng.poisson(lam_L)         # 44x48 independent Poisson counts
            total_calls = int(N.sum())
            if total_calls > 0:            # practically certain, but guard safely
                weighted_time = float((N * tt).sum())
                return {
                    "ResponseTime": weighted_time / total_calls,
                    "SimulatedCalls": total_calls,
                    "SimulatedWeightedTravelTime": weighted_time,
                }

    return simulate_one_day


# ----------------------------------------------------------------------
# Generate every raw replication, then calculate prefix statistics for
# R=1,...,R_max. R=1 has a valid mean but no sample variance/t confidence
# interval. Convergence is confirmed only after `convergence_streak`
# consecutive eligible prefixes satisfy the relative-half-width target.
# ----------------------------------------------------------------------
def select_replications(simulate_one_day, R_min=1, R_max=100,
                        target_rel_halfwidth=0.02, seed=None,
                        min_convergence_R=5, convergence_streak=5):
    if R_min != 1:
        raise ValueError("R_min must be 1 so replications 1 through R_max are recorded")
    if R_max < 2:
        raise ValueError("R_max must be at least 2 to calculate a confidence interval")
    if not 2 <= min_convergence_R <= R_max:
        raise ValueError("min_convergence_R must be between 2 and R_max")
    if convergence_streak < 1:
        raise ValueError("convergence_streak must be positive")

    rng = np.random.default_rng(seed)
    raw_rows = []
    for replication in range(1, R_max + 1):
        draw = simulate_one_day(rng)
        raw_rows.append({"Replication": replication, **draw})
    observations = pd.DataFrame(raw_rows)

    rows = []
    first_target_R = None
    convergence_R = None
    convergence_start_R = None
    consecutive_passes = 0
    for R in range(R_min, R_max + 1):
        arr = observations.loc[:R - 1, "ResponseTime"].to_numpy(dtype=float)
        mean = float(arr.mean())

        if R == 1:
            sample_sd = standard_error = halfwidth = np.nan
            ci_lower = ci_upper = rel_halfwidth_pct = np.nan
            target_met = False
        else:
            sample_sd = float(arr.std(ddof=1))
            standard_error = sample_sd / np.sqrt(R)
            halfwidth = float(stats.t.ppf(0.975, R - 1) * standard_error)
            ci_lower = mean - halfwidth
            ci_upper = mean + halfwidth
            rel_halfwidth_pct = (100.0 * halfwidth / abs(mean)
                                 if mean != 0 else np.inf)
            target_met = bool(
                R >= min_convergence_R
                and rel_halfwidth_pct <= 100.0 * target_rel_halfwidth
            )

        if target_met:
            consecutive_passes += 1
            if first_target_R is None:
                first_target_R = R
        else:
            consecutive_passes = 0

        confirmed_here = False
        if convergence_R is None and consecutive_passes >= convergence_streak:
            convergence_R = R
            convergence_start_R = R - convergence_streak + 1
            confirmed_here = True

        rows.append({
            "R": R,
            "mean": mean,
            "sample_sd": sample_sd,
            "standard_error": standard_error,
            "halfwidth": halfwidth,
            "ci95_lower": ci_lower,
            "ci95_upper": ci_upper,
            "rel_halfwidth_pct": rel_halfwidth_pct,
            "precision_target_met": target_met,
            "consecutive_precision_passes": consecutive_passes,
            "convergence_confirmed_here": confirmed_here,
        })

    sweep = pd.DataFrame(rows)
    sweep["first_target_met_R"] = (first_target_R if first_target_R is not None
                                    else pd.NA)
    sweep["convergence_replication"] = (convergence_R if convergence_R is not None
                                         else pd.NA)
    sweep.attrs["R_star"] = convergence_R
    sweep.attrs["first_target_R"] = first_target_R
    sweep.attrs["convergence_start_R"] = convergence_start_R
    sweep.attrs["target_rel_halfwidth"] = target_rel_halfwidth
    sweep.attrs["convergence_streak"] = convergence_streak
    return sweep, observations


def infer_doe_factors(P, q_total, m_p):
    """Infer the 3^3 DOE labels and run number used by the project tables."""
    if q_total % P != 0:
        raise ValueError(f"q_total={q_total} is not divisible by P={P}")
    q_p = q_total // P

    p_levels = {5: (0, "Low"), 10: (1, "Medium"), 15: (2, "High")}
    q_levels = {5: (0, "Low"), 10: (1, "Medium"), 20: (2, "High")}
    m_levels = {3: (0, "Low"), 6: (1, "Medium"), 12: (2, "High")}
    if P not in p_levels or q_p not in q_levels or m_p not in m_levels:
        raise ValueError(
            "The configured case is outside the DOE levels "
            "P={5,10,15}, q_p={5,10,20}, m_p={3,6,12}"
        )

    p_index, p_label = p_levels[P]
    q_index, q_label = q_levels[q_p]
    m_index, m_label = m_levels[m_p]
    run = 1 + 9 * p_index + 3 * q_index + m_index
    return {
        "Run": run,
        "P": P,
        "q_total": q_total,
        "q_p": q_p,
        "m_p": m_p,
        "P_level": p_label,
        "q_p_level": q_label,
        "m_p_level": m_label,
    }


# ----------------------------------------------------------------------
# 画图: 上=累积均值, 下=CI半宽+目标线
# ----------------------------------------------------------------------
def plot_convergence(result, out_path, title="Replication convergence"):
    R_star = result.attrs.get("R_star")
    target = result.attrs.get("target_rel_halfwidth", 0.02)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    ax1.plot(result.R, result["mean"], marker="o", markersize=3, color="#2b6cb0")
    ax1.set_ylabel("Running mean\n(avg response time, min)")
    ax1.set_title(title)
    ax1.grid(alpha=0.3)

    ax2.plot(result.R, result.rel_halfwidth_pct, marker="o", markersize=3, color="#c05621")
    ax2.axhline(target * 100, color="gray", linestyle="--", linewidth=1,
               label=f"target = {target:.1%}")
    if R_star is not None:
        ax2.axvline(R_star, color="#2f855a", linestyle=":", linewidth=1.5,
                   label=f"convergence confirmed at R = {R_star}")
        ax2.scatter([R_star], [result.loc[result.R == R_star, "rel_halfwidth_pct"].iloc[0]],
                   color="#2f855a", zorder=5)
    ax2.set_xlabel("Number of replications R")
    ax2.set_ylabel("Relative 95% CI\nhalf-width (%)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# 一个 DOE Run: 求解 ESTDH_T -> 固定部署 -> 100 次仿真 -> 输出
# ----------------------------------------------------------------------
def run_one(estdh, run):
    P, q_p, M_P_EACH = doe_run(run)
    nJ = P * q_p
    output_dir = os.path.join(SCRIPT_DIR, run_folder(run))
    os.makedirs(output_dir, exist_ok=True)

    # Keep the optimization outputs, reports, and Gurobi logs in the same
    # experiment folder as the replication outputs.
    estdh.OUTDIR = output_dir
    estdh.milp.LOGDIR = os.path.join(output_dir, "logs")

    m_p = [M_P_EACH] * P
    availability_csv = os.path.join(SCRIPT_DIR, AVAILABILITY_CSV)

    # -- 跑一次完整的 ESTDH_T(逐个 window 求解 + commit + global
    #    re-evaluation), 方案从此固定。这一步本身就会把所有常规输出都写好了
    #    (estdh_t_run_log.csv / estdh_window_log.csv / logs/summary_results.csv /
    #     estdh_ambulance_trajectory.csv 等) --
    result_estdh = estdh.run_estdh(
        P, m_p, availability_csv=availability_csv,
        bases_csv=f"Manhattan Ambulance Bases_nJ{nJ}.csv",
        distance_csv=f"Manhattan_ambulance_to_demand_theoreticaldistance_nJ{nJ}.csv",
        mip_gap=MIP_GAP, commit_intervals=COMMIT_INTERVALS,
        lookahead_intervals=LOOKAHEAD_INTERVALS, safeguard_eps=SAFEGUARD_EPS,
        relocation_time_limit=RELOCATION_TIME_LIMIT)
    sol = result_estdh["sol"]

    print(f"[estdh_t] Run {run}: objective = {result_estdh['global_objective']:.2f}, "
          f"avg response = {result_estdh['global_avg_response_min']:.3f} min")

    # Optimization convergence and replication convergence are different.
    # Every window must first satisfy the requested MIP gap.
    max_window_gap = float(sol["max_window_mip_gap"])
    if max_window_gap > MIP_GAP + 1e-6:
        raise RuntimeError(
            f"ESTDH_T did not reach the requested window MIP gap: "
            f"max gap={max_window_gap:.4%}, target={MIP_GAP:.4%}"
        )
    print(f"[estdh_t] optimization converged: max window gap "
          f"{max_window_gap:.4%} <= {MIP_GAP:.4%}")
    # The relocation count is minimized exactly up to RELOCATION_TIME_LIMIT
    # seconds per window; record, rather than reject, windows that hit it.
    print(f"[estdh_t] relocation count proven minimal in "
          f"{sol['relocation_windows_proven']}/{sol['windows']} windows")

    # -- 固定 ESTDH_T 的部署方案, 用和 run_estdh() 算 objective 完全
    #    同一套"global dispatch"规则, 算出每格(需求点,时段)的行驶时间表 --
    lam = result_estdh["lam"]
    gamma = result_estdh["gamma"]
    delta_ff = result_estdh["delta_ff"]
    site_ids = result_estdh["site_ids"]
    L = result_estdh["L"]
    tt = estdh.compute_global_tt_table(
        result_estdh["trajectory"], gamma, delta_ff, site_ids, L)

    # 一致性检查: 这张tt表跟 run_estdh() 自己报的 objective 应该完全对得上
    check_wtt = float((lam[:, :L] * tt).sum())
    assert abs(check_wtt - result_estdh["global_objective"]) < 1e-6, (
        f"tt表算出的目标值({check_wtt:.4f})和run_estdh()报的objective"
        f"({result_estdh['global_objective']:.4f})对不上, 请检查")

    # -- 仿真器 + R扫描 --
    sim = make_simulator(lam, tt, L)
    sweep, observations = select_replications(
        sim, R_min=R_MIN, R_max=R_MAX,
        target_rel_halfwidth=TARGET_REL_HW, seed=SEED,
        min_convergence_R=MIN_CONVERGENCE_R,
        convergence_streak=CONVERGENCE_STREAK,
    )

    # Add the DOE factors to every raw replication so this file can be used
    # directly as the response table for ANOVA.
    factors = infer_doe_factors(P, len(site_ids), M_P_EACH)
    if factors["Run"] != run:
        raise RuntimeError(f"DOE run {run} labelled as Run {factors['Run']}")
    responses = pd.DataFrame({
        "Run": factors["Run"],
        "Replication": observations["Replication"],
        "P": factors["P"],
        "q_total": factors["q_total"],
        "q_p": factors["q_p"],
        "m_p": factors["m_p"],
        "P_level": factors["P_level"],
        "q_p_level": factors["q_p_level"],
        "m_p_level": factors["m_p_level"],
        "ResponseTime": observations["ResponseTime"],
        "SimulatedCalls": observations["SimulatedCalls"],
        "SimulatedWeightedTravelTime": observations["SimulatedWeightedTravelTime"],
        "BaseSeed": SEED,
        "ESTDHRunID": result_estdh["run_id"],
        "AvailabilityFile": os.path.basename(availability_csv),
        "CommitIntervals": COMMIT_INTERVALS,
        "LookaheadIntervals": LOOKAHEAD_INTERVALS,
        "SafeguardEps": SAFEGUARD_EPS,
    })

    # -- 输出 --
    sweep_path = os.path.join(output_dir, "estdh_replication_sweep.csv")
    responses_path = os.path.join(output_dir, "estdh_replication_responses.csv")
    summary_path = os.path.join(output_dir, "estdh_replication_summary.csv")
    png_path = os.path.join(output_dir, "estdh_replication_convergence.png")
    sweep.to_csv(sweep_path, index=False)
    responses.to_csv(responses_path, index=False)

    R_star = sweep.attrs["R_star"]
    first_target_R = sweep.attrs["first_target_R"]
    convergence_start_R = sweep.attrs["convergence_start_R"]
    final = sweep.iloc[-1]
    maintained_after_confirmation = bool(
        R_star is not None
        and sweep.loc[sweep["R"] >= R_star, "precision_target_met"].all()
    )
    summary = pd.DataFrame([{
        **factors,
        "ESTDHRunID": result_estdh["run_id"],
        "AvailabilityFile": os.path.basename(availability_csv),
        "CommitIntervals": COMMIT_INTERVALS,
        "LookaheadIntervals": LOOKAHEAD_INTERVALS,
        "SafeguardEps": SAFEGUARD_EPS,
        "Windows": sol["windows"],
        "GurobiThreads": GUROBI_THREADS if GUROBI_THREADS is not None else "default",
        "Objective": result_estdh["global_objective"],
        "AvgResponseTime": result_estdh["global_avg_response_min"],
        "SolveRuntime_s": sol["runtime_s"],
        "RelocationsBudget": sum(m_p),
        "RelocationsUsed": sol["total_relocations"],
        "OptimizationMIPGapTarget": MIP_GAP,
        "MaxWindowMIPGap": max_window_gap,
        "OptimizationConverged": True,
        "RelocationTimeLimit_s": (RELOCATION_TIME_LIMIT
                                if RELOCATION_TIME_LIMIT is not None else "none"),
        "WindowsRelocationProven": sol["relocation_windows_proven"],
        "RelocationCountProvenMinimum": sol["relocation_optimal"],
        "ReplicationsGenerated": R_MAX,
        "RelativeHalfwidthTarget": TARGET_REL_HW,
        "MinimumRForConvergence": MIN_CONVERGENCE_R,
        "RequiredConsecutivePasses": CONVERGENCE_STREAK,
        "FirstPrecisionTargetMetR": (first_target_R
                                      if first_target_R is not None else pd.NA),
        "ConvergenceStreakStartR": (convergence_start_R
                                     if convergence_start_R is not None else pd.NA),
        "ConvergenceReplication": (R_star if R_star is not None else pd.NA),
        "ReplicationConvergedByRMax": R_star is not None,
        "TargetMaintainedAfterConfirmation": maintained_after_confirmation,
        "FinalMeanResponseTime": float(final["mean"]),
        "FinalCI95Halfwidth": float(final["halfwidth"]),
        "FinalRelativeHalfwidthPct": float(final["rel_halfwidth_pct"]),
        "BaseSeed": SEED,
    }])
    summary.to_csv(summary_path, index=False)

    plot_convergence(
        sweep, png_path,
        title=(f"ESTDH_T replication convergence "
               f"(Run {factors['Run']}, P={P}, q_p={factors['q_p']}, "
               f"m={M_P_EACH}, o={COMMIT_INTERVALS}, v={LOOKAHEAD_INTERVALS})"),
    )

    print()
    print("=" * 60)
    print(f"  Run {run}: {run_folder(run)}")
    if R_star is not None:
        row = sweep.loc[sweep.R == R_star].iloc[0]
        print(f"  首次达到单次精度要求: R = {first_target_R}")
        print(f"  收敛确认 replication: R* = {R_star}")
        print(f"  (R={convergence_start_R}--{R_star}连续"
              f"{CONVERGENCE_STREAK}次满足95% CI相对半宽 <= "
              f"{TARGET_REL_HW:.0%}; R*处为{row.rel_halfwidth_pct:.2f}%)")
        if not maintained_after_confirmation:
            print(f"  注意: R*之后曾再次超过{TARGET_REL_HW:.0%}阈值，"
                  "请查看sweep CSV中的precision_target_met列")
    else:
        print(f"  警告: R扫到{R_MAX}仍未达到{TARGET_REL_HW:.0%}目标精度,")
        print("  请把CONFIG里的R_MAX调大到100以上后重跑")
    print(f"  收敛图:   {png_path}")
    print(f"  累积统计(1--{R_MAX}): {sweep_path}")
    print(f"  ANOVA逐次结果(1--{R_MAX}): {responses_path}")
    print(f"  收敛摘要: {summary_path}")
    print("=" * 60)


# ----------------------------------------------------------------------
# 全因子汇总: Minitab 表 + 每个 Run 一行的结果表 + blocked ANOVA
# ----------------------------------------------------------------------
def collect_full_factorial(runs=range(1, 28)):
    responses, summaries, missing = [], [], []
    for run in runs:
        folder = os.path.join(SCRIPT_DIR, run_folder(run))
        responses_path = os.path.join(folder, "estdh_replication_responses.csv")
        summary_path = os.path.join(folder, "estdh_replication_summary.csv")
        if not (os.path.isfile(responses_path) and os.path.isfile(summary_path)):
            missing.append(run)
            continue
        responses.append(pd.read_csv(responses_path))
        summaries.append(pd.read_csv(summary_path))
    if missing:
        print(f"[collect] no replication results yet for runs {missing}")
    if not responses:
        return

    minitab = (pd.concat(responses, ignore_index=True)[MINITAB_COLUMNS]
               .sort_values(["Run", "Replication"]))
    minitab_path = os.path.join(
        SCRIPT_DIR, "estdh_t_27runs_100replications_minitab.csv")
    minitab.to_csv(minitab_path, index=False)

    summary = pd.concat(summaries, ignore_index=True).sort_values("Run")
    table = summary[["Run", "P_level", "q_p_level", "m_p_level", "P", "q_p",
                     "m_p", "SolveRuntime_s", "MaxWindowMIPGap", "Objective",
                     "AvgResponseTime", "FinalMeanResponseTime",
                     "FinalCI95Halfwidth", "RelocationsBudget",
                     "RelocationsUsed", "WindowsRelocationProven", "Windows",
                     "ConvergenceReplication", "CommitIntervals",
                     "LookaheadIntervals", "SafeguardEps",
                     "RelocationTimeLimit_s", "GurobiThreads"]]
    summary_path = os.path.join(SCRIPT_DIR, "estdh_t_27runs_summary.csv")
    table.to_csv(summary_path, index=False)
    print(f"[collect] {len(summaries)} runs -> {minitab_path}")
    print(f"[collect] run summary -> {summary_path}")

    if missing:
        print("[collect] ANOVA skipped until all 27 runs are present")
        return
    # Blocked full-factorial ANOVA (the model of paper eq. (18)): the same
    # replication index reuses the same Poisson demand day in every run
    # (common random numbers), so Replication enters as a block. The design
    # is balanced, so these sequential sums of squares equal Minitab's
    # adjusted ones.
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    fit = ols("ResponseTime ~ C(Replication) + C(P) * C(q_p) * C(m_p)",
              data=minitab).fit()
    anova = anova_lm(fit, typ=1)
    anova.index = [name.replace("C(", "").replace(")", "").replace(":", " x ")
                   .replace("Residual", "Error") for name in anova.index]
    anova = anova.rename(columns={"df": "DF", "sum_sq": "Adj SS",
                                  "mean_sq": "Adj MS", "F": "F value",
                                  "PR(>F)": "p value"})
    anova.loc["Total"] = [anova["DF"].sum(), anova["Adj SS"].sum(),
                          np.nan, np.nan, np.nan]
    anova.index.name = "Source"
    anova_path = os.path.join(SCRIPT_DIR, "estdh_t_anova.csv")
    anova.to_csv(anova_path)
    print(f"[collect] blocked ANOVA -> {anova_path}")
    print(anova.round(4).to_string())


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main(argv):
    if argv == ["collect"]:
        collect_full_factorial()
        return
    runs = [int(a) for a in argv] if argv else RUNS
    if GUROBI_THREADS is not None:
        # Default environment: every window model created afterwards
        # inherits it.
        gp.setParam("Threads", GUROBI_THREADS)
    estdh = load_estdh_module()

    failed = []
    for run in runs:
        try:
            run_one(estdh, run)
        except Exception:
            failed.append(run)
            print(f"[error] Run {run} failed:")
            traceback.print_exc()

    # Explicit run lists may run as parallel processes; let a single
    # "collect" call combine them afterwards.
    if not argv:
        collect_full_factorial()
    if failed:
        print(f"[error] failed runs: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
