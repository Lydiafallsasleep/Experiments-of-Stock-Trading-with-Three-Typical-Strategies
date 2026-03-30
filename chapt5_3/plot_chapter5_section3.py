# -*- coding: utf-8 -*-
"""
Plot all available figures for Chapter 5 Section 3.

Figure numbering style:
Figure 5-3-1, Figure 5-3-2, ...

Current supported outputs:
1. Grouped return profile figure (if grouped data exists in the future)
2. IC and RankIC time-series for representative factors
3. Net value curves of representative single-factor strategies and benchmark
4. Drawdown curves of representative single-factor strategies
5. Annualized return comparison across single factors
6. Sharpe ratio comparison across single factors

All titles, labels, legends, and table headers are in English.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# =========================
# Global configuration
# =========================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

# ===== Modify this path if needed =====
BASE_DIR = r"E:\Users\yogurt\PycharmProjects\importData\single_factor_backtest_output"

# Output directories
FIG_DIR = os.path.join(BASE_DIR, "chapter5_section3_figures")
TABLE_DIR = os.path.join(BASE_DIR, "chapter5_section3_tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# Representative factors used in Chapter 5 Section 3
# You can adjust this list later.
REPRESENTATIVE_FACTORS = [
    "roe",
    "profit_growth",
    "revenue_growth",
    "ep",
    "bp",
    "momentum_3m"
]

# Optional nicer display names for legends/titles
FACTOR_DISPLAY_NAMES = {
    "roe": "ROE",
    "profit_growth": "Profit Growth",
    "revenue_growth": "Revenue Growth",
    "ep": "EP",
    "bp": "BP",
    "sp": "SP",
    "momentum_3m": "Momentum (3M)",
    "volatility_20d": "Volatility (20D)",
    "max_drawdown": "Max Drawdown",
    "cash_flow_per_share": "Cash Flow per Share",
    "dividend_yield_ratio": "Dividend Yield Ratio",
    "debt_to_assets": "Debt to Assets",
    "downside_volatility_ratio": "Downside Volatility Ratio",
    "undistributed_profit_per_share": "Undistributed Profit per Share",
}

# Figure numbering
FIGURE_INDEX = {
    "grouped_profile": "Figure 5-3-1",
    "ic_rankic": "Figure 5-3-2",
    "nav_curve": "Figure 5-3-3",
    "drawdown_curve": "Figure 5-3-4",
    "annual_return_bar": "Figure 5-3-5",
    "sharpe_bar": "Figure 5-3-6",
}

# Table numbering
TABLE_INDEX = {
    "representative_perf": "Table 5-3-1",
    "representative_ic": "Table 5-3-2",
    "grouped_return": "Table 5-3-3",   # reserved for future grouped analysis
}


# =========================
# Utility functions
# =========================
def safe_read_csv(path):
    if not os.path.exists(path):
        print(f"[Warning] File not found: {path}")
        return None
    return pd.read_csv(path)


def factor_label(factor_name):
    return FACTOR_DISPLAY_NAMES.get(factor_name, factor_name)


def calc_drawdown(nav_series: pd.Series) -> pd.Series:
    rolling_max = nav_series.cummax()
    drawdown = nav_series / rolling_max - 1.0
    return drawdown


def ensure_datetime(df, col):
    if col in df.columns:
        df[col] = pd.to_datetime(df[col])
    return df


def save_current_figure(filename):
    out_path = os.path.join(FIG_DIR, filename)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out_path}")


def get_factor_period_file(factor):
    return os.path.join(BASE_DIR, factor, f"{factor}_period_returns.csv")


def get_factor_ic_file(factor):
    return os.path.join(BASE_DIR, factor, f"{factor}_ic_timeseries.csv")


def export_representative_tables():
    """
    Export English-only tables for representative factors.
    """
    perf_path = os.path.join(BASE_DIR, "Table_5_2_Single_Factor_Performance.csv")
    ic_path = os.path.join(BASE_DIR, "Table_5_3_Single_Factor_IC.csv")

    perf_df = safe_read_csv(perf_path)
    ic_df = safe_read_csv(ic_path)

    if perf_df is not None:
        rep_perf = perf_df[perf_df["Factor"].isin(REPRESENTATIVE_FACTORS)].copy()
        rep_perf["Factor"] = rep_perf["Factor"].map(lambda x: factor_label(x))
        rep_perf = rep_perf.sort_values(by="Annualized Return", ascending=False)
        out_path = os.path.join(TABLE_DIR, f"{TABLE_INDEX['representative_perf']}_Performance_Comparison_of_Representative_Single_Factors.csv")
        rep_perf.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[Saved] {out_path}")

    if ic_df is not None:
        rep_ic = ic_df[ic_df["Factor"].isin(REPRESENTATIVE_FACTORS)].copy()
        rep_ic["Factor"] = rep_ic["Factor"].map(lambda x: factor_label(x))
        rep_ic = rep_ic.sort_values(by="Mean IC", ascending=False)
        out_path = os.path.join(TABLE_DIR, f"{TABLE_INDEX['representative_ic']}_IC_Summary_of_Representative_Single_Factors.csv")
        rep_ic.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[Saved] {out_path}")


# =========================
# Figure 5-3-1
# Grouped return profiles
# =========================
def plot_grouped_return_profiles_if_available():
    """
    Reserved for future grouped-return analysis.

    Expected optional file example:
    BASE_DIR/grouped/grouped_return_profiles.csv

    Suggested columns:
    factor, group, avg_return
    or
    factor, quantile, mean_return

    If the file does not exist, this figure is skipped.
    """
    candidate_paths = [
        os.path.join(BASE_DIR, "grouped", "grouped_return_profiles.csv"),
        os.path.join(BASE_DIR, "grouped_return_profiles.csv"),
    ]

    grouped_path = None
    for path in candidate_paths:
        if os.path.exists(path):
            grouped_path = path
            break

    if grouped_path is None:
        print("[Skip] Figure 5-3-1 skipped because grouped return profile data is not available yet.")
        return

    df = pd.read_csv(grouped_path)

    # Try to normalize column names
    cols = set(df.columns.str.lower())
    if "factor" not in [c.lower() for c in df.columns]:
        print("[Skip] Figure 5-3-1 skipped because no 'factor' column is found.")
        return

    # Guess group column
    group_col = None
    for c in df.columns:
        if c.lower() in ["group", "quantile", "bucket", "group_id"]:
            group_col = c
            break

    # Guess return column
    ret_col = None
    for c in df.columns:
        if c.lower() in ["avg_return", "mean_return", "group_return", "return"]:
            ret_col = c
            break

    if group_col is None or ret_col is None:
        print("[Skip] Figure 5-3-1 skipped because required grouped return columns are missing.")
        return

    plt.figure(figsize=(10, 6))
    for factor in REPRESENTATIVE_FACTORS:
        sub = df[df["factor"] == factor].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(by=group_col)
        plt.plot(sub[group_col], sub[ret_col], marker="o", label=factor_label(factor))

    plt.title(f"{FIGURE_INDEX['grouped_profile']}. Grouped Return Profiles of Representative Factors", fontsize=14)
    plt.xlabel("Group")
    plt.ylabel("Average Forward Return")
    plt.legend()
    plt.grid(alpha=0.3)
    save_current_figure(f"{FIGURE_INDEX['grouped_profile']}_Grouped_Return_Profiles_of_Representative_Factors.png")


# =========================
# Figure 5-3-2
# IC / RankIC time-series
# =========================
def plot_ic_rankic_timeseries():
    valid_factors = []
    for factor in REPRESENTATIVE_FACTORS:
        path = get_factor_ic_file(factor)
        if os.path.exists(path):
            valid_factors.append(factor)

    if not valid_factors:
        print("[Skip] Figure 5-3-2 skipped because no representative IC files are found.")
        return

    # Create one figure with sub-lines for all representative factors
    n = len(valid_factors)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3.6 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, factor in zip(axes, valid_factors):
        df = safe_read_csv(get_factor_ic_file(factor))
        if df is None:
            continue
        df = ensure_datetime(df, "rebalance_date")
        df = df.sort_values("rebalance_date")

        ax.plot(df["rebalance_date"], df["ic"], label="IC")
        ax.plot(df["rebalance_date"], df["rank_ic"], label="RankIC")
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.set_ylabel("Coefficient")
        ax.set_title(factor_label(factor))
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Rebalance Date")
    fig.suptitle(f"{FIGURE_INDEX['ic_rankic']}. Time-Series of IC and RankIC for Representative Factors", fontsize=15, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_path = os.path.join(FIG_DIR, f"{FIGURE_INDEX['ic_rankic']}_Time_Series_of_IC_and_RankIC_for_Representative_Factors.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out_path}")


# =========================
# Figure 5-3-3
# NAV curves
# =========================
def plot_nav_curves():
    plt.figure(figsize=(12, 6))
    benchmark_plotted = False

    for factor in REPRESENTATIVE_FACTORS:
        path = get_factor_period_file(factor)
        df = safe_read_csv(path)
        if df is None:
            continue

        df = ensure_datetime(df, "rebalance_date")
        df = df.sort_values("rebalance_date")

        if "portfolio_nav" in df.columns:
            plt.plot(df["rebalance_date"], df["portfolio_nav"], label=factor_label(factor))

        if ("benchmark_nav" in df.columns) and (not benchmark_plotted):
            plt.plot(df["rebalance_date"], df["benchmark_nav"], label="Benchmark")
            benchmark_plotted = True

    plt.title(f"{FIGURE_INDEX['nav_curve']}. Net Value Curves of Representative Single-Factor Strategies and Benchmark", fontsize=14)
    plt.xlabel("Rebalance Date")
    plt.ylabel("Net Value")
    plt.legend()
    plt.grid(alpha=0.3)
    save_current_figure(f"{FIGURE_INDEX['nav_curve']}_Net_Value_Curves_of_Representative_Single_Factor_Strategies_and_Benchmark.png")


# =========================
# Figure 5-3-4
# Drawdown curves
# =========================
def plot_drawdown_curves():
    plt.figure(figsize=(12, 6))

    for factor in REPRESENTATIVE_FACTORS:
        path = get_factor_period_file(factor)
        df = safe_read_csv(path)
        if df is None:
            continue

        df = ensure_datetime(df, "rebalance_date")
        df = df.sort_values("rebalance_date")

        if "portfolio_nav" not in df.columns:
            continue

        df["drawdown"] = calc_drawdown(df["portfolio_nav"])
        plt.plot(df["rebalance_date"], df["drawdown"], label=factor_label(factor))

    plt.title(f"{FIGURE_INDEX['drawdown_curve']}. Drawdown Curves of Representative Single-Factor Strategies", fontsize=14)
    plt.xlabel("Rebalance Date")
    plt.ylabel("Drawdown")
    plt.legend()
    plt.grid(alpha=0.3)
    save_current_figure(f"{FIGURE_INDEX['drawdown_curve']}_Drawdown_Curves_of_Representative_Single_Factor_Strategies.png")


# =========================
# Figure 5-3-5
# Annualized return comparison
# =========================
def plot_annualized_return_bar():
    perf_path = os.path.join(BASE_DIR, "Table_5_2_Single_Factor_Performance.csv")
    df = safe_read_csv(perf_path)
    if df is None:
        print("[Skip] Figure 5-3-5 skipped because performance summary file is missing.")
        return

    df = df.copy()
    df["Factor_Display"] = df["Factor"].map(lambda x: factor_label(x))
    df = df.sort_values(by="Annualized Return", ascending=False)

    plt.figure(figsize=(12, 6))
    plt.bar(df["Factor_Display"], df["Annualized Return"])
    plt.title(f"{FIGURE_INDEX['annual_return_bar']}. Annualized Return Comparison Across Single Factors", fontsize=14)
    plt.xlabel("Factor")
    plt.ylabel("Annualized Return")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    save_current_figure(f"{FIGURE_INDEX['annual_return_bar']}_Annualized_Return_Comparison_Across_Single_Factors.png")


# =========================
# Figure 5-3-6
# Sharpe ratio comparison
# =========================
def plot_sharpe_ratio_bar():
    perf_path = os.path.join(BASE_DIR, "Table_5_2_Single_Factor_Performance.csv")
    df = safe_read_csv(perf_path)
    if df is None:
        print("[Skip] Figure 5-3-6 skipped because performance summary file is missing.")
        return

    df = df.copy()
    df["Factor_Display"] = df["Factor"].map(lambda x: factor_label(x))
    df = df.sort_values(by="Sharpe Ratio", ascending=False)

    plt.figure(figsize=(12, 6))
    plt.bar(df["Factor_Display"], df["Sharpe Ratio"])
    plt.title(f"{FIGURE_INDEX['sharpe_bar']}. Sharpe Ratio Comparison Across Single Factors", fontsize=14)
    plt.xlabel("Factor")
    plt.ylabel("Sharpe Ratio")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    save_current_figure(f"{FIGURE_INDEX['sharpe_bar']}_Sharpe_Ratio_Comparison_Across_Single_Factors.png")


# =========================
# Main
# =========================
def main():
    print("====================================")
    print("Plotting Chapter 5 Section 3 Figures")
    print("====================================")
    print(f"Base directory: {BASE_DIR}")
    print(f"Figure output directory: {FIG_DIR}")
    print(f"Table output directory: {TABLE_DIR}")
    print()

    # Export English tables for representative factors
    export_representative_tables()

    # Figures
    plot_grouped_return_profiles_if_available()   # Figure 5-3-1 (future-ready)
    plot_ic_rankic_timeseries()                   # Figure 5-3-2
    plot_nav_curves()                             # Figure 5-3-3
    plot_drawdown_curves()                        # Figure 5-3-4
    plot_annualized_return_bar()                  # Figure 5-3-5
    plot_sharpe_ratio_bar()                       # Figure 5-3-6

    print()
    print("All available figures have been generated.")


if __name__ == "__main__":
    main()