import pandas as pd



# 处理数据集
def prepare_data(data, window=9):
    X = []
    y = []
    
    # 将数据按10个月周期划分
    for i in range(len(data) - window):
        # 选择前9个月的Inflation Index 和 Growth Index
        X.append(data[['Inflation_Index', 'Growth_Index']].iloc[i:i+window].values.flatten())
        # 选择第10个月的商业周期阶段作为目标
        y.append(data['Business_Cycle_Phase'].iloc[i+window])
    
    # 转换为DataFrame
    X = pd.DataFrame(X)
    y = pd.Series(y)
    
    return X, y

if __name__ == '__main__':
    # 读取数据文件
    data = pd.read_csv(r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv")
    # 准备数据集
    X, y = prepare_data(data)

    # 输出划分后的输入特征和目标数据
    print(X.shape, y.shape)
    print(X.head())
    print("="*50)
    print(y.head())
