# -*- coding: utf-8 -*-
import os
import pandas as pd
from sqlalchemy import create_engine, MetaData, Table
from sqlalchemy.dialects.mysql import insert

# ===== 1. 数据库连接 =====
engine = create_engine(
    "mysql+pymysql://root:123456@127.0.0.1:3307/stock_analysis?charset=utf8mb4"
)

# ===== 2. a4d 文件夹路径 =====
financial_folder = r"E:\学习\Homework\毕设\code\database\a_基础数据\a4d_个股利润"   # 改成你的实际路径

# ===== 3. 源文件列名（按 txt 中列顺序） =====
source_columns = [
    "_date",
    "operating_cost",
    "total_revenue",
    "total_profit",
    "total_cost"
]

# ===== 4. 目标表 =====
target_table_name = "stock_income_raw"

success_count = 0
fail_count = 0
total_rows = 0

metadata = MetaData()
target_table = Table(target_table_name, metadata, autoload_with=engine)

for filename in os.listdir(financial_folder):
    if not filename.endswith(".txt"):
        continue

    stock_code = filename.replace(".txt", "").strip()
    file_path = os.path.join(financial_folder, filename)

    try:
        # 读取 txt
        df = pd.read_csv(
            file_path,
            header=None,
            names=source_columns,
            dtype={"_date": str},
            encoding="utf8",
            sep=",",
            engine="python"
        )

        if df.empty:
            continue

        # 删除全空行
        df = df.dropna(how="all")

        # 增加股票代码
        df.insert(0, "stock_code", stock_code)

        # 重命名列
        df = df.rename(columns={"_date": "report_date"})

        # 日期转换：20211231 -> 2021-12-31
        df["report_date"] = pd.to_datetime(
            df["report_date"].astype(str),
            format="%Y%m%d",
            errors="coerce"
        ).dt.date

        # 删除日期为空的异常行
        df = df.dropna(subset=["report_date"])

        # 数值列转换
        numeric_cols = [
            "operating_cost",
            "total_revenue",
            "total_profit",
            "total_cost"
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # 源文件没有的字段补空
        df["revenue_growth"] = None
        df["profit_growth"] = None

        # 只保留与数据库一致的字段
        df = df[
            [
                "stock_code",
                "report_date",
                "revenue_growth",
                "profit_growth",
                "operating_cost",
                "total_revenue",
                "total_profit",
                "total_cost"
            ]
        ]

        if df.empty:
            continue

        rows = df.to_dict(orient="records")

        # 插入数据库，若 (stock_code, report_date) 已存在则更新
        with engine.begin() as conn:
            for row in rows:
                stmt = insert(target_table).values(**row)
                stmt = stmt.on_duplicate_key_update(
                    revenue_growth=stmt.inserted.revenue_growth,
                    profit_growth=stmt.inserted.profit_growth,
                    operating_cost=stmt.inserted.operating_cost,
                    total_revenue=stmt.inserted.total_revenue,
                    total_profit=stmt.inserted.total_profit,
                    total_cost=stmt.inserted.total_cost
                )
                conn.execute(stmt)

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