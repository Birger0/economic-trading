import pandas as pd

# 读取上传的文件
result_file_path = r"D:\工作\算法复现\codes\data\result.csv"
result_data = pd.read_csv(result_file_path)

# 定义函数，根据Growth_Index和Inflation_Index为每个数据点分配商业周期阶段
def assign_business_cycle_phase(row):
    if row['Growth_Index'] > 0 and row['Inflation_Index'] > 0:
        return 0  # 扩张阶段
    elif row['Growth_Index'] < 0 and row['Inflation_Index'] >= 0:
        return 1   # 放缓阶段
    elif row['Growth_Index'] < 0 and row['Inflation_Index'] < 0:
        return 2  # 衰退阶段
    elif row['Growth_Index'] > 0 and row['Inflation_Index'] < 0:
        return 3   # 复苏阶段
    else:
        return -1    # 未知阶段

# 应用函数，给数据添加商业周期阶段
result_data['Business_Cycle_Phase'] = result_data.apply(assign_business_cycle_phase, axis=1)

# 保存更新后的文件
updated_result_file_path = r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv"
result_data.to_csv(updated_result_file_path, index=False)

# 输出文件路径
updated_result_file_path
