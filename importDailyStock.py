# -*- coding: utf-8 -*-
import pandas as pd
from sqlalchemy import create_engine

# ===== 1. 导入你自己的函数 =====
from a2_个股列表 import get_所有个股列表
from a5_个股多因子 import get_收集多维数据   # 这里就是你前面那份代码所在文件

# ===== 2. MySQL 连接 =====
engine = create_engine(
    "mysql+pymysql://root:123456@127.0.0.1:3307/stock_analysis?charset=utf8mb4"
)

# ===== 3. 字段映射：中文列 -> 数据库英文列 =====
column_mapping = {
    "_date": "trade_date",
    "开盘价": "open_price",
    "最高价": "high_price",
    "最低价": "low_price",
    "收盘价": "close_price",
    "换手率(自)": "turnover_rate",
    "市盈率": "pe",
    "市净率": "pb",
    "市销率": "ps",
    "股息率": "dividend_yield",
    "总股本(万股)": "total_shares",
    "净资产收益率": "roe",
    "资产负债率": "debt_to_assets",
    "营业收入同比增长率": "revenue_growth",
    "净利润同比增长率": "profit_growth",
    "每股未分配利润": "undistributed_profit_per_share",
    "每股现金流量净额": "cash_flow_per_share",
    "营业成本(减)": "operating_cost",
    "营业总收入": "total_revenue",
    "利润总额": "total_profit",
    "营业总成本": "total_cost",
    "经营活动产生的现金流量净额": "net_operating_cash_flow"
}

def main():
    base_date = "20250930"

    # 取股票列表
    df_stocks = get_所有个股列表(base_date)[["stock_code"]]
    stock_codes = df_stocks["stock_code"].dropna().unique().tolist()

    success_count = 0
    fail_count = 0
    total_rows = 0

    for i, stock_code in enumerate(stock_codes, start=1):
        try:
            df = get_收集多维数据(stock_code)

            if df is None or df.empty:
                continue

            # 增加股票代码
            df.insert(0, "stock_code", stock_code)

            # 列名映射
            df = df.rename(columns=column_mapping)

            # 日期转换
            df["trade_date"] = pd.to_datetime(
                df["trade_date"].astype(str), format="%Y%m%d", errors="coerce"
            ).dt.date

            # 删除无效日期
            df = df.dropna(subset=["trade_date"])

            # 只保留数据库里存在的列
            db_columns = [
                "stock_code", "trade_date", "open_price", "high_price", "low_price", "close_price",
                "turnover_rate", "pe", "pb", "ps", "dividend_yield", "total_shares",
                "roe", "debt_to_assets", "revenue_growth", "profit_growth",
                "undistributed_profit_per_share", "cash_flow_per_share",
                "operating_cost", "total_revenue", "total_profit", "total_cost",
                "net_operating_cash_flow"
            ]
            df = df[[col for col in db_columns if col in df.columns]]

            # 写入数据库
            df.to_sql("daily_stock_data", con=engine, if_exists="append", index=False)

            success_count += 1
            total_rows += len(df)

            if success_count % 200 == 0:
                print(f"Imported {success_count} stocks, total rows: {total_rows}")

        except Exception as e:
            fail_count += 1
            print(f"[FAILED] {stock_code}: {e}")

    print("===== IMPORT FINISHED =====")
    print("Success stocks:", success_count)
    print("Failed stocks:", fail_count)
    print("Total rows:", total_rows)

if __name__ == "__main__":
    main()