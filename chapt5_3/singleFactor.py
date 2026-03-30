# _*_coding:utf-8_*_

import os
import sys
import math
import traceback
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass


# =========================================================
# 1. 配置区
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
    top_k: int = 20
    one_way_cost: float = 0.002      # 单边 2‰
    risk_free_rate: float = 0.03
    output_dir: str = "./single_factor_backtest_output"

    # 是否启用过滤
    use_st_filter: bool = True
    use_suspend_filter: bool = True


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


# =========================================================
# 2. 工具函数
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


def calc_max_drawdown(nav_series: pd.Series) -> float:
    if nav_series.empty:
        return np.nan
    cummax = nav_series.cummax()
    drawdown = nav_series / cummax - 1.0
    return drawdown.min()


def calc_sharpe(ret_series: pd.Series, risk_free_rate: float, periods_per_year: int = 12) -> float:
    ret_series = ret_series.dropna()
    if len(ret_series) < 2:
        return np.nan
    ann_ret = ret_series.mean() * periods_per_year
    ann_vol = ret_series.std(ddof=1) * math.sqrt(periods_per_year)
    if ann_vol == 0 or pd.isna(ann_vol):
        return np.nan
    return (ann_ret - risk_free_rate) / ann_vol


def calc_calmar(annual_return: float, max_drawdown: float) -> float:
    if pd.isna(annual_return) or pd.isna(max_drawdown) or max_drawdown >= 0:
        return np.nan
    return annual_return / abs(max_drawdown)


def calc_annual_return(nav_end: float, n_periods: int, periods_per_year: int = 12) -> float:
    if n_periods <= 0 or nav_end <= 0:
        return np.nan
    return nav_end ** (periods_per_year / n_periods) - 1.0


# =========================================================
# 3. 数据加载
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


def load_benchmark_data(engine, benchmark_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    sql = text("""
        SELECT index_code, trade_date, close_price
        FROM index_daily_data
        WHERE index_code = :benchmark_code
          AND trade_date BETWEEN :start_date AND :end_date
        ORDER BY trade_date
    """)
    df = pd.read_sql(
        sql, engine,
        params={
            "benchmark_code": benchmark_code,
            "start_date": start_date,
            "end_date": end_date
        },
        parse_dates=["trade_date"]
    )
    if df.empty:
        raise ValueError(f"No benchmark data found for {benchmark_code}.")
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
# 4. 成分股映射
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
# 5. ST / 停牌过滤辅助
# =========================================================

def get_st_stock_set_on_date(st_df: pd.DataFrame, rebalance_date: pd.Timestamp) -> set:
    """
    返回某个调仓日处于 ST 状态的股票集合
    条件：start_date <= rebalance_date <= end_date
    若 end_date 为空，视为一直有效到当前
    """
    if st_df.empty:
        return set()

    x = st_df.copy()
    x["effective_end"] = x["end_date"].fillna(pd.Timestamp("2099-12-31"))
    mask = (x["start_date"] <= rebalance_date) & (x["effective_end"] >= rebalance_date)
    return set(x.loc[mask, "stock_code"].drop_duplicates().tolist())


def build_suspend_map(suspend_df: pd.DataFrame) -> Dict[pd.Timestamp, set]:
    """
    构建 trade_date -> suspended stock set
    只将 suspend_type='S' 视为停牌
    """
    if suspend_df.empty:
        return {}

    suspend_df = suspend_df[suspend_df["suspend_type"] == "S"].copy()
    suspend_map = {}
    for d, x in suspend_df.groupby("trade_date"):
        suspend_map[d] = set(x["stock_code"].drop_duplicates().tolist())
    return suspend_map


# =========================================================
# 6. 单因子回测主函数
# =========================================================

def run_single_factor_backtest(config: BacktestConfig, factor_name: str):
    if factor_name not in FACTOR_DIRECTIONS:
        raise ValueError(f"Unknown factor: {factor_name}")

    print(f"[INFO] Start factor={factor_name}")
    engine = make_engine(config)

    print("[INFO] Step 1: loading trading dates")
    trading_dates_df = load_trading_dates(engine, config.start_date, config.end_date)
    rebalance_dates = get_month_end_dates(trading_dates_df)

    print("[INFO] Step 2: loading price / factor / constituents / benchmark")
    price_df = load_price_data(engine, config.start_date, config.end_date)
    factor_df = load_factor_data(engine, factor_name, config.start_date, config.end_date)
    constituents_df = load_hs300_constituents(engine, config.end_date)
    benchmark_df = load_benchmark_data(engine, config.benchmark_code, config.start_date, config.end_date)

    print("[INFO] Step 3: loading ST / suspend filters")
    st_df = load_st_status(engine, config.end_date) if config.use_st_filter else pd.DataFrame()
    suspend_df = load_suspend_status(engine, config.start_date, config.end_date) if config.use_suspend_filter else pd.DataFrame()

    suspend_map = build_suspend_map(suspend_df)

    print("[INFO] Step 4: building dynamic universe map")
    rebalance_to_constituent_date, rebalance_to_universe = build_rebalance_universe_map(
        constituents_df, rebalance_dates
    )

    valid_rebalance_dates = [d for d in rebalance_dates if d in rebalance_to_universe]
    if len(valid_rebalance_dates) < 2:
        raise ValueError("Not enough valid rebalance dates for backtest.")

    benchmark_px = benchmark_df.set_index("trade_date")["close_price"]
    ascending = True if FACTOR_DIRECTIONS[factor_name] == "asc" else False

    holdings_records = []
    period_records = []
    ic_records = []

    prev_holdings = set()
    nav = 1.0

    for i in range(len(valid_rebalance_dates) - 1):
        rebalance_date = valid_rebalance_dates[i]
        next_rebalance_date = valid_rebalance_dates[i + 1]

        constituent_date_used = rebalance_to_constituent_date[rebalance_date]
        universe_codes = rebalance_to_universe[rebalance_date]

        # 当天 ST / 停牌集合
        st_stock_set = get_st_stock_set_on_date(st_df, rebalance_date) if config.use_st_filter else set()
        suspend_stock_set = suspend_map.get(rebalance_date, set()) if config.use_suspend_filter else set()

        # 动态成分股票池基础上再过滤 ST / 停牌
        filtered_universe_codes = [
            code for code in universe_codes
            if code not in st_stock_set and code not in suspend_stock_set
        ]

        if len(filtered_universe_codes) == 0:
            continue

        # 当期因子
        factor_slice = factor_df[
            (factor_df["trade_date"] == rebalance_date) &
            (factor_df["stock_code"].isin(filtered_universe_codes))
        ].copy()

        # 当期价格
        price_slice = price_df[
            (price_df["trade_date"] == rebalance_date)
        ][["stock_code", "close_price"]].copy()

        # 下期价格
        next_price_slice = price_df[
            (price_df["trade_date"] == next_rebalance_date)
        ][["stock_code", "close_price"]].copy()
        next_price_slice = next_price_slice.rename(columns={"close_price": "next_close_price"})

        # 合并截面
        cross_sec = factor_slice.merge(price_slice, on="stock_code", how="inner")
        cross_sec = cross_sec.merge(next_price_slice, on="stock_code", how="inner")

        cross_sec = cross_sec.dropna(subset=["factor_value", "close_price", "next_close_price"]).copy()
        cross_sec = cross_sec[(cross_sec["close_price"] > 0) & (cross_sec["next_close_price"] > 0)].copy()

        if cross_sec.empty:
            continue

        cross_sec["forward_return"] = cross_sec["next_close_price"] / cross_sec["close_price"] - 1.0

        # IC / RankIC 用全过滤后股票池
        if len(cross_sec) >= 5:
            ic = cross_sec["factor_value"].corr(cross_sec["forward_return"], method="pearson")
            rank_ic = cross_sec["factor_value"].corr(cross_sec["forward_return"], method="spearman")
        else:
            ic = np.nan
            rank_ic = np.nan

        ic_records.append({
            "rebalance_date": rebalance_date,
            "next_rebalance_date": next_rebalance_date,
            "constituent_date_used": constituent_date_used,
            "n_stocks_ic": len(cross_sec),
            "n_st_excluded": len(set(universe_codes).intersection(st_stock_set)),
            "n_suspend_excluded": len(set(universe_codes).intersection(suspend_stock_set)),
            "ic": ic,
            "rank_ic": rank_ic
        })

        # 排序选股
        selected = cross_sec.sort_values(
            by=["factor_value", "stock_code"],
            ascending=[ascending, True]
        ).head(config.top_k).copy()

        if selected.empty:
            continue

        selected["weight"] = 1.0 / len(selected)
        current_holdings = set(selected["stock_code"].tolist())

        # 换手率
        if len(prev_holdings) == 0:
            turnover = 1.0
        else:
            overlap = len(prev_holdings.intersection(current_holdings))
            turnover = 1.0 - overlap / config.top_k

        # 组合收益
        gross_return = (selected["weight"] * selected["forward_return"]).sum()
        net_return = gross_return - config.one_way_cost * turnover
        nav = nav * (1.0 + net_return)

        # 基准收益
        if rebalance_date in benchmark_px.index and next_rebalance_date in benchmark_px.index:
            benchmark_return = benchmark_px.loc[next_rebalance_date] / benchmark_px.loc[rebalance_date] - 1.0
        else:
            benchmark_return = np.nan

        # 持仓记录
        tmp_holdings = selected[[
            "stock_code", "factor_value", "close_price", "next_close_price",
            "forward_return", "weight"
        ]].copy()
        tmp_holdings["rebalance_date"] = rebalance_date
        tmp_holdings["next_rebalance_date"] = next_rebalance_date
        tmp_holdings["constituent_date_used"] = constituent_date_used
        tmp_holdings["n_st_excluded"] = len(set(universe_codes).intersection(st_stock_set))
        tmp_holdings["n_suspend_excluded"] = len(set(universe_codes).intersection(suspend_stock_set))
        holdings_records.append(tmp_holdings)

        # 区间记录
        period_records.append({
            "rebalance_date": rebalance_date,
            "next_rebalance_date": next_rebalance_date,
            "constituent_date_used": constituent_date_used,
            "n_universe_before_filter": len(universe_codes),
            "n_universe_after_filter": len(filtered_universe_codes),
            "n_selected": len(selected),
            "n_st_excluded": len(set(universe_codes).intersection(st_stock_set)),
            "n_suspend_excluded": len(set(universe_codes).intersection(suspend_stock_set)),
            "turnover": turnover,
            "gross_return": gross_return,
            "net_return": net_return,
            "portfolio_nav": nav,
            "benchmark_return": benchmark_return
        })

        prev_holdings = current_holdings

    if len(period_records) == 0:
        raise ValueError(f"No valid backtest periods generated for factor {factor_name}.")

    holdings_df = pd.concat(holdings_records, ignore_index=True) if len(holdings_records) > 0 else pd.DataFrame()
    period_df = pd.DataFrame(period_records)
    ic_df = pd.DataFrame(ic_records)

    # 基准净值
    period_df["benchmark_return"] = period_df["benchmark_return"].fillna(0.0)
    period_df["benchmark_nav"] = (1.0 + period_df["benchmark_return"]).cumprod()

    # 绩效指标
    annual_return = calc_annual_return(period_df["portfolio_nav"].iloc[-1], len(period_df), 12)
    annual_volatility = period_df["net_return"].std(ddof=1) * math.sqrt(12) if len(period_df) > 1 else np.nan
    sharpe_ratio = calc_sharpe(period_df["net_return"], config.risk_free_rate, 12)
    max_drawdown = calc_max_drawdown(period_df["portfolio_nav"])
    calmar_ratio = calc_calmar(annual_return, max_drawdown)
    avg_turnover = period_df["turnover"].mean()
    return_after_cost = period_df["portfolio_nav"].iloc[-1] - 1.0
    benchmark_return_total = period_df["benchmark_nav"].iloc[-1] - 1.0
    excess_return = return_after_cost - benchmark_return_total

    perf_summary = {
        "Factor": factor_name,
        "Direction": FACTOR_DIRECTIONS[factor_name],
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown": max_drawdown,
        "Calmar Ratio": calmar_ratio,
        "Average Turnover": avg_turnover,
        "Return After Cost": return_after_cost,
        "Benchmark Return": benchmark_return_total,
        "Excess Return": excess_return
    }

    # IC 汇总
    mean_ic = ic_df["ic"].mean() if not ic_df.empty else np.nan
    ic_std = ic_df["ic"].std(ddof=1) if len(ic_df) > 1 else np.nan
    icir = mean_ic / ic_std if pd.notna(ic_std) and ic_std != 0 else np.nan
    positive_ic_ratio = (ic_df["ic"] > 0).mean() if not ic_df.empty else np.nan

    mean_rank_ic = ic_df["rank_ic"].mean() if not ic_df.empty else np.nan
    rank_ic_std = ic_df["rank_ic"].std(ddof=1) if len(ic_df) > 1 else np.nan
    rank_ic_ir = mean_rank_ic / rank_ic_std if pd.notna(rank_ic_std) and rank_ic_std != 0 else np.nan

    ic_summary = {
        "Factor": factor_name,
        "Direction": FACTOR_DIRECTIONS[factor_name],
        "Mean IC": mean_ic,
        "IC Standard Deviation": ic_std,
        "ICIR": icir,
        "Positive IC Ratio": positive_ic_ratio,
        "Mean RankIC": mean_rank_ic,
        "RankIC Standard Deviation": rank_ic_std,
        "RankIC IR": rank_ic_ir
    }

    return holdings_df, period_df, ic_df, perf_summary, ic_summary


# =========================================================
# 7. 保存结果
# =========================================================

def save_factor_result(
    config: BacktestConfig,
    factor_name: str,
    holdings_df: pd.DataFrame,
    period_df: pd.DataFrame,
    ic_df: pd.DataFrame,
    perf_summary: Dict,
    ic_summary: Dict
):
    ensure_dir(config.output_dir)

    factor_dir = os.path.join(config.output_dir, factor_name)
    ensure_dir(factor_dir)

    holdings_df.to_csv(os.path.join(factor_dir, f"{factor_name}_holdings.csv"), index=False, encoding="utf-8-sig")
    period_df.to_csv(os.path.join(factor_dir, f"{factor_name}_period_returns.csv"), index=False, encoding="utf-8-sig")
    ic_df.to_csv(os.path.join(factor_dir, f"{factor_name}_ic_timeseries.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame([perf_summary]).to_csv(
        os.path.join(factor_dir, f"{factor_name}_performance_summary.csv"),
        index=False, encoding="utf-8-sig"
    )

    pd.DataFrame([ic_summary]).to_csv(
        os.path.join(factor_dir, f"{factor_name}_ic_summary.csv"),
        index=False, encoding="utf-8-sig"
    )


def run_batch_backtest(config: BacktestConfig, factor_list: Optional[List[str]] = None):
    ensure_dir(config.output_dir)

    if factor_list is None:
        factor_list = list(FACTOR_DIRECTIONS.keys())

    perf_rows = []
    ic_rows = []

    for factor_name in factor_list:
        print(f"\n========== Running factor: {factor_name} ==========")
        try:
            holdings_df, period_df, ic_df, perf_summary, ic_summary = run_single_factor_backtest(config, factor_name)

            save_factor_result(
                config, factor_name, holdings_df, period_df, ic_df, perf_summary, ic_summary
            )

            perf_rows.append(perf_summary)
            ic_rows.append(ic_summary)

            print("[OK] completed:", factor_name)
            print("Annualized Return:", perf_summary["Annualized Return"])
            print("Sharpe Ratio:", perf_summary["Sharpe Ratio"])
            print("Mean IC:", ic_summary["Mean IC"])

        except Exception as e:
            print(f"[ERROR] factor={factor_name}")
            print("Exception type:", type(e).__name__)
            print("Exception repr:", repr(e))
            traceback.print_exc()

    perf_df = pd.DataFrame(perf_rows)
    ic_summary_df = pd.DataFrame(ic_rows)

    perf_df.to_csv(
        os.path.join(config.output_dir, "Table_5_2_Single_Factor_Performance.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    ic_summary_df.to_csv(
        os.path.join(config.output_dir, "Table_5_3_Single_Factor_IC.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== Batch finished =====")
    print(os.path.join(config.output_dir, "Table_5_2_Single_Factor_Performance.csv"))
    print(os.path.join(config.output_dir, "Table_5_3_Single_Factor_IC.csv"))

    return perf_df, ic_summary_df


# =========================================================
# 8. 主程序
# =========================================================

if __name__ == "__main__":
    config = BacktestConfig(
        db_user="root",
        db_password="123456",
        db_host="127.0.0.1",
        db_port=3307,
        db_name="stock_analysis",
        start_date="2015-01-01",
        end_date="2025-12-31",
        benchmark_code="000300.SH",
        top_k=20,
        one_way_cost=0.002,
        output_dir="./single_factor_backtest_output",
        use_st_filter=True,
        use_suspend_filter=True
    )

    # 先测试三个因子
    test_factors = None

    # 如果测试通过，再改成 None 跑全因子
    # test_factors = None

    perf_df, ic_df = run_batch_backtest(config, factor_list=test_factors)

    print("\nPerformance Summary:")
    print(perf_df)

    print("\nIC Summary:")
    print(ic_df)