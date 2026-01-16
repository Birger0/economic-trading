"""
使用 PyPortfolioOpt 计算投资组合和基准的性能指标对比表
时间范围：2021年1月 - 2025年8月
投资组合：B-K列10只股票等权重（各1/10）
基准：L列和M列
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(file_path):
    """加载并准备数据"""
    # 读取Excel文件，header=None以保持原始格式
    df = pd.read_excel(file_path, header=0)
    
    print("原始数据形状:", df.shape)
    print("前几行数据:")
    print(df.head(10))
    
    # 第一行是表头，第二行（索引1）可能是股票名称，从第三行（索引2）开始是数据
    # 第一列是日期（A列），B-K列（索引1-10）是10只股票，L-M列（索引11-12）是两个基准
    
    # 从第二行（索引1）开始作为数据，第一列作为日期
    df_data = df.iloc[1:].copy()
    df_data = df_data.reset_index(drop=True)
    
    
    # 第一列是日期
    date_col = df_data.iloc[:, 0]
    date_col = pd.to_datetime(date_col, errors='coerce')
    df_data.iloc[:, 0] = date_col
    
    # 设置日期为索引
    df_data = df_data.set_index(df_data.columns[0])
    df_data.index.name = 'Date'
    
    # 移除日期列中无效的行
    df_data = df_data[~df_data.index.isna()]
    print("处理后数据形状:", df_data.shape)
    print("前几行数据:")
    print(df_data.head(10))
    # B-K列是10只股票（索引1-10，对应Excel的列B-K）
    # L-M列是两个基准（索引11-12，对应Excel的列L-M）
    portfolio_cols = list(range(0, 10))  # B-K列（索引1-10）
    benchmark_cols = [10, 11]  # L-M列（索引11-12）
    
    print(f"数据总列数: {df_data.shape[1]}")
    print(f"尝试访问的列索引: 投资组合{portfolio_cols}, 基准{benchmark_cols}")
    
    # 检查列是否存在
    # 如果df_data有12列（索引0-11），那么索引11是第12列，即L列
    # 如果需要M列（索引12），但df_data只有12列（索引0-11），那么需要调整
    print(f"数据总列数: {df_data.shape[1]}")
        
    # 提取投资组合数据（B-K列，索引1-10）
    portfolio_data = df_data.iloc[:, portfolio_cols].copy()
    
    # 提取基准数据
    if len(benchmark_cols) > 0 and benchmark_cols[0] < df_data.shape[1]:
        benchmark1_data = df_data.iloc[:, benchmark_cols[0]].copy()
    else:
        benchmark1_data = pd.Series(dtype=float, index=df_data.index)
        print("警告: 无法提取基准1数据")
    
    if len(benchmark_cols) > 1 and benchmark_cols[1] < df_data.shape[1]:
        benchmark2_data = df_data.iloc[:, benchmark_cols[1]].copy()
    else:
        benchmark2_data = pd.Series(dtype=float, index=df_data.index)
        print("警告: 无法提取基准2数据，将只使用基准1")
    
    print(f"\n投资组合数据列数: {len(portfolio_cols)}")
    print(f"基准1列索引: {benchmark_cols[0]}")
    print(f"基准2列索引: {benchmark_cols[1]}")
    
    # 转换为数值类型
    for col in range(len(portfolio_data.columns)):
        portfolio_data.iloc[:, col] = pd.to_numeric(portfolio_data.iloc[:, col], errors='coerce')
    
    benchmark1_data = pd.to_numeric(benchmark1_data, errors='coerce')
    benchmark2_data = pd.to_numeric(benchmark2_data, errors='coerce')
    
    # 筛选时间范围：2021年1月 - 2025年8月
    start_date = pd.Timestamp('2020-12-01')
    end_date = pd.Timestamp('2025-08-31')
    
    portfolio_data = portfolio_data[(portfolio_data.index >= start_date) & (portfolio_data.index <= end_date)]
    benchmark1_data = benchmark1_data[(benchmark1_data.index >= start_date) & (benchmark1_data.index <= end_date)]
    benchmark2_data = benchmark2_data[(benchmark2_data.index >= start_date) & (benchmark2_data.index <= end_date)]
    
    # 排序
    portfolio_data = portfolio_data.sort_index()
    benchmark1_data = benchmark1_data.sort_index()
    benchmark2_data = benchmark2_data.sort_index()
    
    print(f"\n筛选后投资组合数据形状: {portfolio_data.shape}")
    print(f"筛选后基准1数据形状: {benchmark1_data.shape}")
    print(f"筛选后基准2数据形状: {benchmark2_data.shape}")
    print(f"时间范围: {portfolio_data.index.min()} 到 {portfolio_data.index.max()}")
    
    # 计算收益率（假设数据是价格）
    portfolio_returns = portfolio_data.pct_change().dropna()
    benchmark1_returns = benchmark1_data.pct_change().dropna()
    benchmark2_returns = benchmark2_data.pct_change().dropna()
    
    # 创建等权重投资组合收益（每只股票权重1/10）
    portfolio_weights = np.array([1/10] * 10)
    # 对齐索引后计算
    portfolio_return = (portfolio_returns * portfolio_weights).sum(axis=1)
    
    print(f"\n投资组合收益率序列长度: {len(portfolio_return)}")
    print(f"基准1收益率序列长度: {len(benchmark1_returns)}")
    print(f"基准2收益率序列长度: {len(benchmark2_returns)}")
    
    return {
        'portfolio_returns': portfolio_return,
        'benchmark1_returns': benchmark1_returns,
        'benchmark2_returns': benchmark2_returns,
        'individual_returns': portfolio_returns,
        'dates': portfolio_return.index
    }

def calculate_annualized_metrics(returns, risk_free_rate=0.0, market_returns=None):
    """
    计算年度化性能指标 (修正版)
    """
    import statsmodels.api as sm
    returns = returns.dropna()
    if len(returns) < 2:
        return {'Annual Return': np.nan, 'Standard Deviation': np.nan,
                'Sharpe Ratio': np.nan, 'Treynor Ratio': np.nan, 'Beta': np.nan}

    # 确认频率（月度）
    periods_per_year = 12
    sqrt_periods = np.sqrt(periods_per_year)

    # === 年化收益率：基于真实时间跨度 ===
    years = (returns.index[-1] - returns.index[0]).days / 365.25
    cumulative_return = (1 + returns).prod() - 1
    annual_return = (1 + cumulative_return) ** (1 / years) - 1

    # === 年化波动率 ===
    annual_std = returns.std(ddof=1) * sqrt_periods

    # === 夏普比率 ===
    sharpe_ratio = (annual_return - risk_free_rate) / annual_std if annual_std > 0 else np.nan

    # === Treynor比率与Beta ===
    treynor_ratio, beta = np.nan, np.nan
    if market_returns is not None:
        aligned = returns.align(market_returns, join='inner')
        r, m = aligned[0], aligned[1]
        if len(m) > 3:
            X = sm.add_constant(m)
            model = sm.OLS(r, X).fit()
            beta = model.params[1]
            treynor_ratio = (annual_return - risk_free_rate) / beta if beta != 0 else np.nan

    return {'Annual Return': annual_return,
            'Standard Deviation': annual_std,
            'Sharpe Ratio': sharpe_ratio,
            'Treynor Ratio': treynor_ratio,
            'Beta': beta}


def main():
    """主函数"""
    file_path = 'data/stock returns.xlsx'
    
    print("=" * 60)
    print("投资组合性能分析")
    print("=" * 60)
    
    # 加载数据
    data = load_and_prepare_data(file_path)
    
    # 假设无风险利率为0（可以根据实际情况调整）
    risk_free_rate = 0.02
    
    # 使用第一个基准作为市场收益来计算特雷诺比率
    market_returns = data['benchmark2_returns']
    
    # 计算投资组合指标
    print("\n" + "=" * 60)
    print("计算投资组合指标...")
    portfolio_metrics = calculate_annualized_metrics(
        data['portfolio_returns'],
        risk_free_rate=risk_free_rate,
        market_returns=market_returns
    )
    
    # 计算基准1指标
    print("计算基准1指标...")
    benchmark1_metrics = calculate_annualized_metrics(
        data['benchmark1_returns'],
        risk_free_rate=risk_free_rate,
        market_returns=market_returns  # 自身作为市场基准
    )
    
    # 计算基准2指标（如果存在）
    if 'benchmark2_returns' in data and len(data['benchmark2_returns'].dropna()) > 0:
        print("计算基准2指标...")
        benchmark2_metrics = calculate_annualized_metrics(
            data['benchmark2_returns'],
            risk_free_rate=risk_free_rate,
            market_returns=market_returns
        )
    else:
        print("基准2数据不存在或为空，跳过基准2计算")
        benchmark2_metrics = {
            'Annual Return': np.nan,
            'Standard Deviation': np.nan,
            'Sharpe Ratio': np.nan,
            'Treynor Ratio': np.nan,
            'Beta': np.nan
        }
    
    # 创建对比表
    summary_table = pd.DataFrame({
        'Portfolio': portfolio_metrics,
        'Benchmark 1': benchmark1_metrics,
        'Benchmark 2': benchmark2_metrics
    })
    
    # 格式化输出
    summary_table['Portfolio'] = summary_table['Portfolio'].apply(
        lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
    )
    summary_table['Benchmark 1'] = summary_table['Benchmark 1'].apply(
        lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
    )
    summary_table['Benchmark 2'] = summary_table['Benchmark 2'].apply(
        lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
    )
    
    print("\n" + "=" * 60)
    print("性能指标对比表 (2021年1月 - 2025年8月)")
    print("=" * 60)
    print(summary_table)
    print("=" * 60)
    
    # 保存到Excel
    output_file = 'portfolio_performance_summary2.xlsx'
    summary_table_raw = pd.DataFrame({
        'Portfolio': portfolio_metrics,
        'Benchmark 1': benchmark1_metrics,
        'Benchmark 2': benchmark2_metrics
    })
    summary_table_raw.to_excel(output_file, float_format='%.4f')
    print(f"\n结果已保存到: {output_file}")
    
    # 显示原始数值（未格式化）
    print("\n原始数值（未格式化）:")
    print(summary_table_raw)
    
    return summary_table_raw

if __name__ == '__main__':
    result = main()

