import pandas as pd
import numpy as np

# 读取Excel文件检查原始数据
file_path = 'data/stock returns.xlsx'
df = pd.read_excel(file_path, header=0, skiprows=1)

print("=" * 70)
print("数据诊断分析")
print("=" * 70)

# 查看数据基本信息
print("\n1. 数据基本信息:")
print(f"   数据形状: {df.shape}")
print(f"   列数: {len(df.columns)}")

# 从第二行开始作为数据
df_data = df.iloc[1:].copy().reset_index(drop=True)

# 第一列是日期
date_col = df_data.iloc[:, 0]
date_col = pd.to_datetime(date_col, errors='coerce')
df_data.iloc[:, 0] = date_col
df_data = df_data.set_index(df_data.columns[0])
df_data = df_data[~df_data.index.isna()]

# 筛选时间范围
start_date = pd.Timestamp('2020-12-01')
end_date = pd.Timestamp('2025-08-31')
df_data = df_data[(df_data.index >= start_date) & (df_data.index <= end_date)]

print(f"   筛选后数据行数: {len(df_data)}")
print(f"   日期范围: {df_data.index.min()} 到 {df_data.index.max()}")

# 计算数据频率
if len(df_data) > 1:
    date_diff = (df_data.index[1] - df_data.index[0]).days
    print(f"\n2. 数据频率分析:")
    print(f"   相邻日期间隔: {date_diff} 天")
    if date_diff <= 7:
        print(f"   → 判断为: 日度数据")
        expected_periods = (df_data.index.max() - df_data.index.min()).days / date_diff
    elif date_diff <= 35:
        print(f"   → 判断为: 月度数据")
        expected_periods = (df_data.index.max() - df_data.index.min()).days / 30
    else:
        print(f"   → 判断为: 可能是不规则数据")
        expected_periods = len(df_data)

# 提取投资组合数据（B-K列，索引1-10）
portfolio_cols = list(range(1, 11))
portfolio_data = df_data.iloc[:, portfolio_cols].copy()

print(f"\n3. 投资组合数据样本（前5行）:")
print(portfolio_data.head())

print(f"\n4. 投资组合数据统计:")
for i, col in enumerate(portfolio_data.columns):
    col_data = pd.to_numeric(portfolio_data.iloc[:, i], errors='coerce')
    if col_data.notna().sum() > 0:
        print(f"   股票{i+1}: 最小值={col_data.min():.2f}, 最大值={col_data.max():.2f}, 均值={col_data.mean():.2f}")

# 检查数据是否是价格还是收益率
print(f"\n5. 数据格式判断:")
sample_col = portfolio_data.iloc[:, 0]
sample_col = pd.to_numeric(sample_col, errors='coerce').dropna()

if len(sample_col) > 1:
    # 检查是否有负值
    has_negative = (sample_col < 0).any()
    # 检查值的大小范围
    value_range = sample_col.max() - sample_col.min()
    value_mean = sample_col.mean()
    
    print(f"   数据范围: {sample_col.min():.2f} 到 {sample_col.max():.2f}")
    print(f"   平均值: {value_mean:.2f}")
    print(f"   是否有负值: {has_negative}")
    
    # 判断标准：
    # - 价格通常是正数，且数值较大（如100-500之间）
    # - 收益率可能是小数（如-0.05到0.05），可能有负值
    if abs(value_mean) < 1 and value_range < 2 and has_negative:
        print(f"   → 判断为: 可能是收益率数据（已经是收益率，不应该再用pct_change）")
    elif value_mean > 10 and not has_negative:
        print(f"   → 判断为: 可能是价格数据（应该用pct_change计算收益率）")
    else:
        print(f"   → 判断为: 数据格式不明确")

# 计算收益率并检查
print(f"\n6. 收益率计算检查:")
portfolio_data_num = portfolio_data.copy()
for col in range(len(portfolio_data_num.columns)):
    portfolio_data_num.iloc[:, col] = pd.to_numeric(portfolio_data_num.iloc[:, col], errors='coerce')

portfolio_returns = portfolio_data_num.pct_change().dropna()
print(f"   收益率序列长度: {len(portfolio_returns)}")

if len(portfolio_returns) > 0:
    print(f"   收益率统计:")
    for col in range(min(5, len(portfolio_returns.columns))):
        ret_col = portfolio_returns.iloc[:, col]
        print(f"   股票{col+1}收益率: 最小值={ret_col.min():.4f}, 最大值={ret_col.max():.4f}, 均值={ret_col.mean():.4f}")
    
    # 检查是否有异常大的收益率
    max_abs_return = portfolio_returns.abs().max().max()
    print(f"\n   最大绝对收益率: {max_abs_return:.4f}")
    if max_abs_return > 0.5:
        print(f"   ⚠️ 警告: 存在异常大的收益率（>50%），可能是数据问题")
    elif max_abs_return > 0.1:
        print(f"   ⚠️ 注意: 存在较大的收益率（>10%），可能是波动较大的股票")

# 检查年化计算
print(f"\n7. 年化计算检查:")
if len(portfolio_returns) > 0:
    # 创建等权重组合
    portfolio_weights = np.array([1/10] * 10)
    portfolio_return = (portfolio_returns * portfolio_weights).sum(axis=1)
    
    print(f"   组合收益率序列长度: {len(portfolio_return)}")
    print(f"   组合收益率统计: 最小值={portfolio_return.min():.4f}, 最大值={portfolio_return.max():.4f}, 均值={portfolio_return.mean():.4f}")
    
    # 计算累积收益率
    cum_return = (1 + portfolio_return).prod() - 1
    print(f"   累积收益率: {cum_return:.4f} ({cum_return*100:.2f}%)")
    
    # 计算年化收益率（不同假设）
    trading_days = 252
    num_periods = len(portfolio_return)
    print(f"\n   年化计算参数:")
    print(f"   实际数据点数: {num_periods}")
    print(f"   假设交易日数: {trading_days}")
    print(f"   年化倍数: {trading_days / num_periods:.4f}")
    
    annual_return_1 = (1 + portfolio_return).prod() ** (trading_days / num_periods) - 1
    print(f"\n   方法1（复合年化）: {annual_return_1:.4f} ({annual_return_1*100:.2f}%)")
    
    # 如果数据频率不是日度，年化倍数会出错
    if num_periods < 50:  # 如果数据点很少，可能是月度或其他频率
        print(f"   ⚠️ 警告: 数据点数量较少，可能不是日度数据")
        print(f"   如果是月度数据，应该用12而不是252")
        
        # 尝试月度年化
        annual_return_monthly = (1 + portfolio_return).prod() ** (12 / num_periods) - 1
        print(f"   月度年化（12倍）: {annual_return_monthly:.4f} ({annual_return_monthly*100:.2f}%)")
    
    # 简单年化（如果数据已经是年收益率）
    if num_periods > 0:
        annual_return_simple = portfolio_return.mean() * trading_days
        print(f"   简单年化（均值*252）: {annual_return_simple:.4f} ({annual_return_simple*100:.2f}%)")

print("\n" + "=" * 70)
print("诊断完成")
print("=" * 70)




