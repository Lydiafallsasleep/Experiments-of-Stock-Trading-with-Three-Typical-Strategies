import pandas as pd
from sqlalchemy import create_engine

# 1. MySQL connection
engine = create_engine("mysql+pymysql://root:123456@127.0.0.1:3307/stock_analysis?charset=utf8mb4")

# 2. File path
file_path = r"E:\学习\Homework\毕设\code\database\a_基础数据\a5_个股多因子\000001.SZ.txt"
stock_code = "000001.SZ"

# 3. Column names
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

# 4. Read txt
df = pd.read_csv(file_path, header=None, names=columns)

# 5. Add stock_code
df.insert(0, "stock_code", stock_code)

# 6. Convert date
df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str), format="%Y%m%d").dt.date

# 7. Write to MySQL
df.to_sql("stock_factors", con=engine, if_exists="append", index=False)

print("Import completed:", stock_code, len(df))