# -*- coding: utf-8 -*-
import os
import pandas as pd
from sqlalchemy import create_engine

# ===== 1. MySQL connection =====
engine = create_engine(
    "mysql+pymysql://root:123456@127.0.0.1:3307/stock_analysis?charset=utf8mb4"
)

# ===== 2. a4c folder path =====
financial_folder = r"E:\学习\Homework\毕设\code\database\a_基础数据\a4c_个股财务"  # 改成你的 a4c_个股财务 文件夹路径

# ===== 3. source columns =====
source_columns = [
    "_date", "roe", "debt_to_assets", "revenue_growth", "profit_growth_rate",
    "undistributed_profit_per_share", "cash_flow_per_share"
]

success_count = 0
fail_count = 0
total_rows = 0

for filename in os.listdir(financial_folder):
    if not filename.endswith(".txt"):
        continue

    stock_code = filename.replace(".txt", "")
    file_path = os.path.join(financial_folder, filename)

    try:
        df = pd.read_csv(
            file_path,
            header=None,
            names=source_columns,
            dtype={"_date": str},
            encoding="utf8",
            engine="python"
        )

        if df.empty:
            continue

        # 增加股票代码
        df.insert(0, "stock_code", stock_code)

        # 列名映射
        df = df.rename(columns={"_date": "report_date"})

        # 日期转换
        df["report_date"] = pd.to_datetime(
            df["report_date"].astype(str),
            format="%Y%m%d",
            errors="coerce"
        ).dt.date

        # 删除无效日期
        df = df.dropna(subset=["report_date"])

        # 只保留目标表字段
        df = df[
            ["stock_code", "report_date", "roe", "debt_to_assets", "revenue_growth", "profit_growth_rate", "undistributed_profit_per_share", "cash_flow_per_share"]
        ]

        # 写入数据库
        df.to_sql("stock_financial_raw", con=engine, if_exists="append", index=False)

        success_count += 1
        total_rows += len(df)

        if success_count % 200 == 0:
            print(f"Imported files: {success_count}, total rows: {total_rows}")

    except Exception as e:
        fail_count += 1
        print(f"[FAILED] {stock_code}: {e}")

print("===== IMPORT FINISHED =====")
print("Success files:", success_count)
print("Failed files:", fail_count)
print("Total rows:", total_rows)