# -*- coding: utf-8 -*-
import os
import pandas as pd
from sqlalchemy import create_engine, MetaData, Table
from sqlalchemy.dialects.mysql import insert

# ===== 1. 数据库连接 =====
engine = create_engine(
    "mysql+pymysql://root:123456@127.0.0.1:3307/stock_analysis?charset=utf8mb4"
)

# ===== 2. 日K线文件夹路径 =====
financial_folder = r"E:\学习\Homework\毕设\code\database\a_基础数据\a4a_个股日K"   # 改成你的实际路径

# ===== 3. 源文件列名 =====
source_columns = [
    "_date",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "pct_change",
    "turnover_rate_float",
    "turnover_rate_free_float"
]

# ===== 4. 目标表名 =====
target_table_name = "stock_daily_kline_raw"

metadata = MetaData()
target_table = Table(target_table_name, metadata, autoload_with=engine)

success_count = 0
fail_count = 0
total_rows = 0

for filename in os.listdir(financial_folder):
    if not filename.lower().endswith(".txt"):
        continue

    stock_code = os.path.splitext(filename)[0].strip()
    file_path = os.path.join(financial_folder, filename)

    try:
        df = pd.read_csv(
            file_path,
            header=None,
            names=source_columns,
            dtype=str,
            encoding="utf-8",
            sep=",",
            engine="python"
        )

        # 删除全空行
        df = df.dropna(how="all")
        if df.empty:
            continue

        # 去除空格
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()

        # 增加股票代码
        df.insert(0, "stock_code", stock_code)

        # 重命名日期列
        df = df.rename(columns={"_date": "trade_date"})

        # 日期转换：20211231 -> 2021-12-31
        df["trade_date"] = pd.to_datetime(
            df["trade_date"],
            format="%Y%m%d",
            errors="coerce"
        ).dt.date

        # 删除日期为空的行
        df = df.dropna(subset=["trade_date"])
        if df.empty:
            continue

        # 数值列转换
        numeric_cols = [
            "open_price",
            "high_price",
            "low_price",
            "close_price",
            "pct_change",
            "turnover_rate_float",
            "turnover_rate_free_float"
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # 只保留与数据库一致的字段
        df = df[
            [
                "stock_code",
                "trade_date",
                "open_price",
                "high_price",
                "low_price",
                "close_price",
                "pct_change",
                "turnover_rate_float",
                "turnover_rate_free_float"
            ]
        ]

        rows = df.to_dict(orient="records")
        if not rows:
            continue

        # 插入数据库；若重复则更新
        with engine.begin() as conn:
            for row in rows:
                stmt = insert(target_table).values(**row)
                stmt = stmt.on_duplicate_key_update(
                    open_price=stmt.inserted.open_price,
                    high_price=stmt.inserted.high_price,
                    low_price=stmt.inserted.low_price,
                    close_price=stmt.inserted.close_price,
                    pct_change=stmt.inserted.pct_change,
                    turnover_rate_float=stmt.inserted.turnover_rate_float,
                    turnover_rate_free_float=stmt.inserted.turnover_rate_free_float
                )
                conn.execute(stmt)

        success_count += 1
        total_rows += len(df)

        if success_count % 200 == 0:
            print(f"Imported files: {success_count}, total rows: {total_rows}")

    except Exception as e:
        fail_count += 1
        print(f"[FAILED] {filename}: {e}")

print("===== IMPORT FINISHED =====")
print(f"Success files: {success_count}")
print(f"Failed files: {fail_count}")
print(f"Total rows: {total_rows}")