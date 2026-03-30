# -*- coding: utf-8 -*-

import os
import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


# =========================================================
# 1. Configuration
# =========================================================
@dataclass
class BacktestConfig:
    db_user: str = "root"
    db_password: str = "123456"
    db_host: str = "127.0.0.1"
    db_port: int = 3307
    db_name: str = "stock_analysis"

    start_date: str = "2015-01-01"
    end_date: str = "2025-12-31"

    benchmark_code: str = "000300.SH"
    output_dir: str = "E:/Users/yogurt/PycharmProjects/importData/single_factor_backtest_output"

    use_st_filter: bool = True
    use_suspend_filter: bool = True

    n_groups: int = 5


FACTOR_DIRECTIONS: Dict[str, str] = {
    "ep": "desc",
    "bp": "desc",
    "sp": "desc",
    "dividend_yield_ratio": "desc",
    "roe": "desc",
    "undistributed_profit_per_share": "desc",
    "debt_to_assets": "asc",
    "cash_flow_per_share": "desc",
    "momentum_3m": "desc",
    "revenue_growth": "desc",
    "profit_growth": "desc",
    "volatility_20d": "asc",
    "max_drawdown": "asc",
    "downside_volatility_ratio": "asc",
}

REPRESENTATIVE_FACTORS = [
    "roe",
    "profit_growth",
    "revenue_growth",
    "ep",
    "bp"
]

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


# =========================================================
# 2. Basic utilities
# =========================================================
def make_engine(config: BacktestConfig):
    db_url = (
        f"mysql+pymysql://{config.db_user}:{config.db_password}"
        f"@{config.db_host}:{config.db_port}/{config.db_name}"
        f"?charset=utf8mb4"
    )
    return create_engine(
        db_url,
        future=True,
        pool_pre_ping=True,
        connect_args={"charset": "utf8mb4"}
    )


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def factor_label(factor_name: str) -> str:
    return FACTOR_DISPLAY_NAMES.get(factor_name, factor_name)


# =========================================================
# 3. Data loading
# =========================================================
def load_trading_dates(engine, start_date: str, end_date: str) -> pd.DataFrame:
    sql = text("""
        SELECT DISTINCT trade_date
        FROM stock_daily_kline_raw
        WHERE trade_date BETWEEN :start_date AND :end_date
        ORDER BY trade_date
    """)
    df = pd.read_sql(
        sql, engine,
        params={"start_date": start_date, "end_date": end_date},
        parse_dates=["trade_date"]
    )
    if df.empty:
        raise ValueError("No trading dates found in stock_daily_kline_raw.")
    return df


def get_month_end_dates(trading_dates_df: pd.DataFrame) -> pd.DatetimeIndex:
    df = trading_dates_df.copy()
    df["ym"] = df["trade_date"].dt.to_period("M")
    month_end_dates = df.groupby("ym")["trade_date"].max().sort_values()
    return pd.DatetimeIndex(month_end_dates.tolist())


def load_price_data(engine, start_date: str, end_date: str) -> pd.DataFrame:
    sql = text("""
        SELECT stock_code, trade_date, close_price
        FROM stock_daily_kline_raw
        WHERE trade_date BETWEEN :start_date AND :end_date
        ORDER BY trade_date, stock_code
    """)
    df = pd.read_sql(
        sql, engine,
        params={"start_date": start_date, "end_date": end_date},
        parse_dates=["trade_date"]
    )
    if df.empty:
        raise ValueError("No price data found in stock_daily_kline_raw.")
    return df


def load_factor_data(engine, factor_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    sql = text(f"""
        SELECT stock_code, trade_date, {factor_name} AS factor_value
        FROM stock_factors
        WHERE trade_date BETWEEN :start_date AND :end_date
        ORDER BY trade_date, stock_code
    """)
    df = pd.read_sql(
        sql, engine,
        params={"start_date": start_date, "end_date": end_date},
        parse_dates=["trade_date"]
    )
    if df.empty:
        raise ValueError(f"No factor data found for {factor_name}.")
    return df


def load_hs300_constituents(engine, end_date: str) -> pd.DataFrame:
    sql = text("""
        SELECT trade_date, stock_code, weight
        FROM hs300_constituents
        WHERE trade_date <= :end_date
        ORDER BY trade_date, stock_code
    """)
    df = pd.read_sql(
        sql, engine,
        params={"end_date": end_date},
        parse_dates=["trade_date"]
    )
    if df.empty:
        raise ValueError("No data found in hs300_constituents.")
    return df


def load_st_status(engine, end_date: str) -> pd.DataFrame:
    sql = text("""
        SELECT stock_code, start_date, end_date, st_type
        FROM stock_st_status
        WHERE start_date <= :end_date
        ORDER BY stock_code, start_date
    """)
    df = pd.read_sql(
        sql, engine,
        params={"end_date": end_date},
        parse_dates=["start_date", "end_date"]
    )
    return df


def load_suspend_status(engine, start_date: str, end_date: str) -> pd.DataFrame:
    sql = text("""
        SELECT stock_code, trade_date, suspend_type
        FROM stock_suspend_status
        WHERE trade_date BETWEEN :start_date AND :end_date
        ORDER BY trade_date, stock_code
    """)
    df = pd.read_sql(
        sql, engine,
        params={"start_date": start_date, "end_date": end_date},
        parse_dates=["trade_date"]
    )
    return df


# =========================================================
# 4. Universe mapping
# =========================================================
def build_rebalance_universe_map(
    constituents_df: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex
) -> Tuple[Dict[pd.Timestamp, pd.Timestamp], Dict[pd.Timestamp, List[str]]]:
    constituent_dates = pd.DatetimeIndex(sorted(constituents_df["trade_date"].drop_duplicates().tolist()))

    rebalance_to_constituent_date = {}
    rebalance_to_universe = {}

    for rebalance_date in rebalance_dates:
        valid_dates = constituent_dates[constituent_dates <= rebalance_date]
        if len(valid_dates) == 0:
            continue

        latest_constituent_date = valid_dates.max()
        rebalance_to_constituent_date[rebalance_date] = latest_constituent_date

        codes = constituents_df.loc[
            constituents_df["trade_date"] == latest_constituent_date, "stock_code"
        ].drop_duplicates().tolist()

        rebalance_to_universe[rebalance_date] = codes

    return rebalance_to_constituent_date, rebalance_to_universe


# =========================================================
# 5. ST / suspension filter
# =========================================================
def get_st_stock_set_on_date(st_df: pd.DataFrame, rebalance_date: pd.Timestamp) -> set:
    if st_df.empty:
        return set()

    x = st_df.copy()
    x["effective_end"] = x["end_date"].fillna(pd.Timestamp("2099-12-31"))
    mask = (x["start_date"] <= rebalance_date) & (x["effective_end"] >= rebalance_date)
    return set(x.loc[mask, "stock_code"].drop_duplicates().tolist())


def build_suspend_map(suspend_df: pd.DataFrame) -> Dict[pd.Timestamp, set]:
    if suspend_df.empty:
        return {}

    suspend_df = suspend_df[suspend_df["suspend_type"] == "S"].copy()
    suspend_map = {}
    for d, x in suspend_df.groupby("trade_date"):
        suspend_map[d] = set(x["stock_code"].drop_duplicates().tolist())
    return suspend_map


# =========================================================
# 6. Group assignment
# =========================================================
def assign_groups_by_direction(cross_sec: pd.DataFrame, factor_name: str, n_groups: int) -> pd.DataFrame:
    """
    Group 1 = worst group under the strategy direction
    Group N = best group under the strategy direction

    For desc factors: larger factor_value is better
    For asc factors: smaller factor_value is better
    """
    x = cross_sec.copy()

    if FACTOR_DIRECTIONS[factor_name] == "desc":
        x["effective_score"] = x["factor_value"]
    else:
        x["effective_score"] = -x["factor_value"]

    # rank first to avoid qcut failure caused by duplicated values
    x["score_rank"] = x["effective_score"].rank(method="first", ascending=True)

    # qcut: low rank -> Group 1, high rank -> Group N
    x["group"] = pd.qcut(
        x["score_rank"],
        q=n_groups,
        labels=[f"Group {i}" for i in range(1, n_groups + 1)]
    )

    return x


def is_monotonic_non_decreasing(values: List[float]) -> bool:
    vals = pd.Series(values).dropna().tolist()
    if len(vals) <= 1:
        return False
    return all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))


# =========================================================
# 7. Main grouped analysis
# =========================================================
def run_grouped_factor_analysis(config: BacktestConfig, factor_name: str):
    print(f"[INFO] Start grouped analysis: {factor_name}")
    engine = make_engine(config)

    trading_dates_df = load_trading_dates(engine, config.start_date, config.end_date)
    rebalance_dates = get_month_end_dates(trading_dates_df)

    price_df = load_price_data(engine, config.start_date, config.end_date)
    factor_df = load_factor_data(engine, factor_name, config.start_date, config.end_date)
    constituents_df = load_hs300_constituents(engine, config.end_date)

    st_df = load_st_status(engine, config.end_date) if config.use_st_filter else pd.DataFrame()
    suspend_df = load_suspend_status(engine, config.start_date, config.end_date) if config.use_suspend_filter else pd.DataFrame()
    suspend_map = build_suspend_map(suspend_df)

    rebalance_to_constituent_date, rebalance_to_universe = build_rebalance_universe_map(
        constituents_df, rebalance_dates
    )

    valid_rebalance_dates = [d for d in rebalance_dates if d in rebalance_to_universe]
    if len(valid_rebalance_dates) < 2:
        raise ValueError("Not enough valid rebalance dates for grouped analysis.")

    group_records = []
    monotonic_flags = []

    for i in range(len(valid_rebalance_dates) - 1):
        rebalance_date = valid_rebalance_dates[i]
        next_rebalance_date = valid_rebalance_dates[i + 1]
        constituent_date_used = rebalance_to_constituent_date[rebalance_date]
        universe_codes = rebalance_to_universe[rebalance_date]

        st_stock_set = get_st_stock_set_on_date(st_df, rebalance_date) if config.use_st_filter else set()
        suspend_stock_set = suspend_map.get(rebalance_date, set()) if config.use_suspend_filter else set()

        filtered_universe_codes = [
            code for code in universe_codes
            if code not in st_stock_set and code not in suspend_stock_set
        ]

        if len(filtered_universe_codes) < config.n_groups * 3:
            continue

        factor_slice = factor_df[
            (factor_df["trade_date"] == rebalance_date) &
            (factor_df["stock_code"].isin(filtered_universe_codes))
        ].copy()

        price_slice = price_df[
            price_df["trade_date"] == rebalance_date
        ][["stock_code", "close_price"]].copy()

        next_price_slice = price_df[
            price_df["trade_date"] == next_rebalance_date
        ][["stock_code", "close_price"]].copy().rename(columns={"close_price": "next_close_price"})

        cross_sec = factor_slice.merge(price_slice, on="stock_code", how="inner")
        cross_sec = cross_sec.merge(next_price_slice, on="stock_code", how="inner")
        cross_sec = cross_sec.dropna(subset=["factor_value", "close_price", "next_close_price"]).copy()
        cross_sec = cross_sec[(cross_sec["close_price"] > 0) & (cross_sec["next_close_price"] > 0)].copy()

        if len(cross_sec) < config.n_groups * 3:
            continue

        cross_sec["forward_return"] = cross_sec["next_close_price"] / cross_sec["close_price"] - 1.0
        cross_sec = assign_groups_by_direction(cross_sec, factor_name, config.n_groups)

        group_ret = (
            cross_sec.groupby("group", observed=False)["forward_return"]
            .mean()
            .reindex([f"Group {i}" for i in range(1, config.n_groups + 1)])
        )

        long_short = group_ret.iloc[-1] - group_ret.iloc[0]

        row = {
            "factor": factor_name,
            "rebalance_date": rebalance_date,
            "next_rebalance_date": next_rebalance_date,
            "constituent_date_used": constituent_date_used,
            "n_stocks": len(cross_sec),
            "long_short_return": long_short
        }

        for g in range(1, config.n_groups + 1):
            row[f"Group {g}"] = group_ret.loc[f"Group {g}"]

        group_records.append(row)
        monotonic_flags.append(is_monotonic_non_decreasing(group_ret.tolist()))

    if len(group_records) == 0:
        raise ValueError(f"No valid grouped records generated for factor {factor_name}.")

    grouped_ts = pd.DataFrame(group_records)

    summary = {
        "Factor": factor_name,
        "Direction": FACTOR_DIRECTIONS[factor_name],
    }

    for g in range(1, config.n_groups + 1):
        summary[f"Group {g} Avg Return"] = grouped_ts[f"Group {g}"].mean()

    summary["Long-Short Avg Return"] = grouped_ts["long_short_return"].mean()
    summary["Long-Short Std"] = grouped_ts["long_short_return"].std(ddof=1) if len(grouped_ts) > 1 else np.nan
    summary["Long-Short IR"] = (
        summary["Long-Short Avg Return"] / summary["Long-Short Std"]
        if pd.notna(summary["Long-Short Std"]) and summary["Long-Short Std"] != 0
        else np.nan
    )
    summary["Positive Long-Short Ratio"] = (grouped_ts["long_short_return"] > 0).mean()
    summary["Monotonicity Ratio"] = np.mean(monotonic_flags)

    return grouped_ts, pd.DataFrame([summary])


# =========================================================
# 8. Plot and save
# =========================================================
def plot_grouped_return_profiles(summary_df: pd.DataFrame, output_path: str, n_groups: int):
    plt.figure(figsize=(10, 6))

    x = list(range(1, n_groups + 1))
    for _, row in summary_df.iterrows():
        y = [row[f"Group {i} Avg Return"] for i in range(1, n_groups + 1)]
        plt.plot(x, y, marker="o", linewidth=2, label=factor_label(row["Factor"]))

    plt.title("Figure 5-3-1. Grouped Return Profiles of Representative Factors", fontsize=14)
    plt.xlabel("Group")
    plt.ylabel("Average Forward Return")
    plt.xticks(x, [f"Group {i}" for i in x])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {output_path}")


# =========================================================
# 9. Main
# =========================================================
def main():
    config = BacktestConfig()

    base_out = os.path.join(config.output_dir, "chapter5_section3_grouped")
    fig_dir = os.path.join(base_out, "figures")
    table_dir = os.path.join(base_out, "tables")
    ts_dir = os.path.join(base_out, "timeseries")
    ensure_dir(fig_dir)
    ensure_dir(table_dir)
    ensure_dir(ts_dir)

    all_summary = []
    all_ts = []

    for factor in REPRESENTATIVE_FACTORS:
        try:
            grouped_ts, summary_df = run_grouped_factor_analysis(config, factor)

            grouped_ts["Factor"] = factor
            all_ts.append(grouped_ts)
            all_summary.append(summary_df)

            ts_path = os.path.join(
                ts_dir,
                f"{factor}_grouped_returns_timeseries.csv"
            )
            grouped_ts.to_csv(ts_path, index=False, encoding="utf-8-sig")
            print(f"[Saved] {ts_path}")

        except Exception as e:
            print(f"[Warning] {factor} failed: {e}")

    if len(all_summary) == 0:
        raise ValueError("No representative factor completed grouped analysis.")

    summary_all = pd.concat(all_summary, ignore_index=True)
    summary_all["Factor"] = summary_all["Factor"].map(factor_label)

    col_order = (
        ["Factor", "Direction"]
        + [f"Group {i} Avg Return" for i in range(1, config.n_groups + 1)]
        + [
            "Long-Short Avg Return",
            "Long-Short Std",
            "Long-Short IR",
            "Positive Long-Short Ratio",
            "Monotonicity Ratio"
        ]
    )
    summary_all = summary_all[col_order]

    table_path = os.path.join(
        table_dir,
        "Table 5-3-1_Grouped_Return_and_Monotonicity_Test_of_Representative_Single_Factors.csv"
    )
    summary_all.to_csv(table_path, index=False, encoding="utf-8-sig")
    print(f"[Saved] {table_path}")

    if len(all_ts) > 0:
        ts_all = pd.concat(all_ts, ignore_index=True)
        ts_all.to_csv(
            os.path.join(table_dir, "Grouped_Return_Timeseries_All_Factors.csv"),
            index=False,
            encoding="utf-8-sig"
        )

    fig_path = os.path.join(
        fig_dir,
        "Figure 5-3-1_Grouped_Return_Profiles_of_Representative_Factors.png"
    )
    plot_grouped_return_profiles(summary_all, fig_path, config.n_groups)

    print("\nDone: Figure 5-3-1 and Table 5-3-1 have been generated.")


if __name__ == "__main__":
    main()