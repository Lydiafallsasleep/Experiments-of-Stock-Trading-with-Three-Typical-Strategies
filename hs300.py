# _*_coding:utf-8_*_
# author: zude

import pandas as pd
import pymysql
from sqlalchemy import create_engine
from a1_交易日历 import *

# -----------------------------
# 配置数据库连接
# -----------------------------
DB_USER = 'root'
DB_PASSWORD = '你的密码'
DB_HOST = '127.0.0.1'
DB_PORT = 3306
DB_NAME = 'stock_analysis'

engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
)

L_HS300 = ['trade_date', 'stock_code', 'weight', 'index_code', 'index_name']


def get_沪深300成分_按区间(start_date='20211201', end_date='20250930'):
    """
    从Tushare获取沪深300历史成分
    Tushare接口: index_weight
    沪深300指数代码: 399300.SZ
    """
    df = ts_pro_api.index_weight(
        index_code='399300.SZ',
        start_date=start_date,
        end_date=end_date
    )

    if df.empty:
        return pd.DataFrame(columns=L_HS300)

    # Tushare返回字段一般包含:
    # index_code, con_code, trade_date, weight
    df = df[['trade_date', 'con_code', 'weight', 'index_code']].copy()
    df.columns = ['trade_date', 'stock_code', 'weight', 'index_code']
    df['index_name'] = 'CSI 300'

    # 日期格式转换
    df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')

    # 排序去重
    df = df.sort_values(by=['trade_date', 'stock_code']).drop_duplicates()

    return df[L_HS300]


def save_沪深300成分_to_mysql(df):
    """
    将沪深300成分写入MySQL
    """
    if df.empty:
        print('没有可写入的数据')
        return

    # 使用临时表 + 去重插入，也可以直接 append 后依赖唯一键去重
    conn = pymysql.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        port=DB_PORT,
        charset='utf8mb4'
    )

    try:
        with conn.cursor() as cursor:
            for _, row in df.iterrows():
                sql = """
                INSERT INTO hs300_constituents
                (trade_date, stock_code, weight, index_code, index_name)
                VALUES (%s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    weight = VALUES(weight),
                    index_code = VALUES(index_code),
                    index_name = VALUES(index_name)
                """
                cursor.execute(sql, (
                    row['trade_date'].strftime('%Y-%m-%d'),
                    row['stock_code'],
                    None if pd.isna(row['weight']) else float(row['weight']),
                    row['index_code'],
                    row['index_name']
                ))
        conn.commit()
        print(f'成功写入/更新 {len(df)} 条沪深300成分数据')
    except Exception as e:
        conn.rollback()
        print('写入数据库失败:', e)
    finally:
        conn.close()


def a2b_构建_沪深300历史成分_TS(start_date='20211201', end_date='20250930', p前色='cyan'):
    print(prt_字样(f'a2b_构建_沪深300历史成分_TS_{start_date}_{end_date}......', fore=p前色), end='')

    df = get_沪深300成分_按区间(start_date, end_date)

    if df.empty:
        print(prt_字样('获取失败/无数据', fore='red'))
        return

    save_沪深300成分_to_mysql(df)

    print(prt_字样(f'完成/{len(df)} rows', fore=p前色))


if __name__ == '__main__':
    a2b_构建_沪深300历史成分_TS('20211201', '20250930', p前色='blue')