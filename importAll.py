# -*- coding: utf-8 -*-
import os
import pandas as pd
from sqlalchemy import create_engine

# ===== 1. MySQL connection =====
engine = create_engine(
    "mysql+pymysql://root:123456@127.0.0.1:3307/stock_analysis?charset=utf8mb4"
)

# ===== 2. Factor folder path =====
factor_folder = r"E:\学习\Homework\毕设\code\database\a_基础数据\a5_个股多因子"   # 改成你的 a5_个股多因子 文件夹路径

# ===== 3. Column mapping =====
columns = [
    "trade_date", "ep", "bp", "sp", "dividend_yield_ratio", "roe",
    "undistributed_profit_per_share", "debt_to_assets", "cash_flow_per_share",
    "momentum_3m", "revenue_growth", "profit_growth", "volatility_20d",
    "max_drawdown", "downside_volatility_ratio",
    "ep_z", "bp_z", "sp_z", "dividend_yield_ratio_z", "roe_z",
    "undistributed_profit_per_share_z", "debt_to_assets_z", "cash_flow_per_share_z",
    "momentum_3m_z", "revenue_growth_z", "profit_growth_z", "volatility_20d_z",
    "max_drawdown_z", "downside_volatility_ratio_z"
]

success_count = 0
fail_count = 0
total_rows = 0

for filename in os.listdir(factor_folder):
    if not filename.endswith(".txt"):
        continue

    stock_code = filename.replace(".txt", "")
    file_path = os.path.join(factor_folder, filename)

    try:
        df = pd.read_csv(file_path, header=None, names=columns)

        # 补股票代码
        df.insert(0, "stock_code", stock_code)

        # 日期转换
        df["trade_date"] = pd.to_datetime(
            df["trade_date"].astype(str), format="%Y%m%d", errors="coerce"
        ).dt.date

        # 删除无效日期
        df = df.dropna(subset=["trade_date"])

        # 可选：删除完全空行
        df = df.dropna(how="all")

        # 写入数据库
        df.to_sql("stock_factors", con=engine, if_exists="append", index=False)

        success_count += 1
        total_rows += len(df)

        if success_count % 200 == 0:
            print(f"Imported files: {success_count}, total rows: {total_rows}")

    except Exception as e:
        fail_count += 1
        print(f"[FAILED] {stock_code}: {e}")

print("==== Import Finished ====")
print("Success files:", success_count)
print("Failed files:", fail_count)
print("Total rows:", total_rows)
