import pandas as pd
import lstm as m

df = pd.read_csv("Gold_Price.csv")          
print(df.head())
print(df.head())          # 默认前5行
print(df.head(10))        # 前10行

# 2) 维度与列名
print(df.shape)           # (行数, 列数)
print(df.columns)         # 列名

# 3) 基本信息与数值概览
print(df.info())          # 列类型、缺失数等
print(df.describe())      # 数值列统计

# 4) 指定列/行
print(df[['Date','Price']].head(3))  # 选几列看
print(df.iloc[:5])                   # 前5行（按位置）


def split_in_windows():
    
    pass


