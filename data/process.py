import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import statsmodels.api as sm

# 1. 定义文件路径
inflation_files = [
    r"D:\工作\算法复现\codes\data\consumer_price.csv",
    r"D:\工作\算法复现\codes\data\producer_price.csv",
]
growth_files = [
    r"D:\工作\算法复现\codes\data\manufacturing.csv",
    r"D:\工作\算法复现\codes\data\employment.csv",
]

# 2. 加载并合并数据（假设所有文件均含 "Date" 列）
def load_and_merge(file_list):
    dfs = []
    for fp in file_list:
        df = pd.read_csv(fp)
        df['Date'] = pd.to_datetime(df['Unnamed: 0'], errors='coerce')  # Set "Unnamed: 0" as the date
        df = df.drop(columns=['Unnamed: 0'])  # Drop the old unnamed column
        df = df.set_index('Date')  # Set Date as the index
        dfs.append(df)
    return pd.concat(dfs, axis=1).sort_index()

inflation_df = load_and_merge(inflation_files)
growth_df    = load_and_merge(growth_files)

# 3. 选择合适的列进行计算（根据数据的含义）
inflation_df = inflation_df[[
    'Consumer Price Index for All Urban Consumers: All Items in U.S. City Average',
    'Producer Price Index by Commodity: All Commodities'
]]

growth_df = growth_df[[
    'Retailers: Inventories to Sales Ratio',
    'Total Business Inventories',
    'All Employees, Total Nonfarm',
    'Unemployment Rate'
]]

# 4. 预处理函数：对数差分→去除NaN→Z‑score标准化→Newey‑West自相关校正
def preprocess(df, nlags=4):
    # 对数差分
    df_log  = np.log(df).diff().dropna()
    # Z‑score
    scaler  = StandardScaler()
    df_z    = pd.DataFrame(scaler.fit_transform(df_log),
                           index=df_log.index,
                           columns=df_log.columns)
    # Newey-West 自相关校正（对每一列做常数回归，调整标准误，示例保留原序列）
    df_adj = pd.DataFrame(index=df_z.index, columns=df_z.columns)
    for col in df_z:
        y = df_z[col].values
        X = np.ones_like(y)
        model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nlags})
        # 这里直接输出原序列，如需按标准误调整可在此处操作
        df_adj[col] = y
    return df_adj

inflation_proc = preprocess(inflation_df)
growth_proc    = preprocess(growth_df)

# 5. 滚动窗口 PCA 提取第一主成分（5年窗口，假设月度数据即 60 期）
def rolling_pca_first_pc(df, window=60):
    idx = df.index[window-1:]
    series_pc = pd.Series(index=idx, dtype=float)
    for end in range(window, len(df)+1):
        window_df = df.iloc[end-window:end]
        pc = PCA(n_components=1).fit_transform(window_df)[:, 0]
        series_pc.iloc[end-window] = pc[-1]
    return series_pc

inflation_index = rolling_pca_first_pc(inflation_proc, window=60)
growth_index    = rolling_pca_first_pc(growth_proc,    window=60)

# 6. 合并结果
result = pd.DataFrame({
    "Inflation_Index": inflation_index,
    "Growth_Index":    growth_index
})

# 查看最终结果
print(result.head()) 
result_file_path = r'D:\工作\算法复现\codes\data\result.csv'
result.to_csv(result_file_path)

