import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from corrected_mola import CorrectedMOLA
import matplotlib.pyplot as plt
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def calculate_mape(y_true, y_pred):
    mask = y_true != 0
    if np.sum(mask) == 0:
        return np.inf
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def calculate_smape(y_true, y_pred):
    denominator = np.abs(y_true) + np.abs(y_pred)
    mask = denominator != 0
    if np.sum(mask) == 0:
        return np.inf
    return 100 * np.mean(2 * np.abs(y_pred[mask] - y_true[mask]) / denominator[mask])

def create_multi_objective_function(X_train, y_train, X_val, y_val):
    """
    创建用于回归的多目标函数：
    目标1: 验证集RMSE（越小越好）
    目标2: 模型复杂度（树深*树数 / 1000，越小越好）
    """
    def objective_function(params):
        try:
            lr, max_depth, n_estimators, gamma, subsample, colsample = params
            model = xgb.XGBRegressor(
                objective="reg:squarederror",
                learning_rate=lr,
                max_depth=int(max_depth),
                n_estimators=int(n_estimators),
                gamma=gamma,
                subsample=subsample,
                colsample_bytree=colsample,
                random_state=42
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            # 确保预测值不小于0
            preds = np.clip(preds, 0, None)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            complexity = (int(max_depth) * int(n_estimators)) / 1000
            return np.array([rmse, complexity])
        except Exception as e:
            print(f"目标函数评估出错: {e}")
            return np.array([np.inf, np.inf])
    return objective_function

def grid_search_optimization(X_train, y_train, X_val, y_val):
    """
    使用网格搜索进行超参数优化
    """
    print("开始网格搜索优化...")
    start_time = time.time()
    
    # 定义参数网格
    param_grid = {
        'learning_rate': [0.01, 0.05, 0.1, 0.15],
        'max_depth': [3, 4, 5, 6, 7],
        'n_estimators': [50, 100, 150, 200],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'gamma': [0, 0.1, 0.2]
    }
    
    # 创建基础模型
    base_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42
    )
    
    # 网格搜索 - 使用单线程避免编码问题
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=1,  # 改为单线程
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    # 获取最佳参数
    best_params = grid_search.best_params_
    best_score = -grid_search.best_score_  # 转换为正数
    
    print(f"网格搜索完成，耗时: {time.time() - start_time:.2f}秒")
    print(f"最佳参数: {best_params}")
    print(f"最佳RMSE: {np.sqrt(best_score):.4f}")
    
    return best_params, np.sqrt(best_score)

def random_search_optimization(X_train, y_train, X_val, y_val):
    """
    使用随机搜索进行超参数优化
    """
    print("开始随机搜索优化...")
    start_time = time.time()
    
    # 定义参数分布
    param_distributions = {
        'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        'max_depth': [3, 4, 5, 6, 7, 8, 9, 10],
        'n_estimators': [50, 100, 150, 200, 250, 300],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'gamma': [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    }
    
    # 创建基础模型
    base_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42
    )
    
    # 随机搜索 - 使用单线程避免编码问题
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=50,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=1,  # 改为单线程
        verbose=1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    # 获取最佳参数
    best_params = random_search.best_params_
    best_score = -random_search.best_score_  # 转换为正数
    
    print(f"随机搜索完成，耗时: {time.time() - start_time:.2f}秒")
    print(f"最佳参数: {best_params}")
    print(f"最佳RMSE: {np.sqrt(best_score):.4f}")
    
    return best_params, np.sqrt(best_score)

def mola_optimization(X_train, y_train, X_val, y_val):
    """
    使用MOLA进行多目标超参数优化
    """
    print("开始MOLA多目标优化...")
    start_time = time.time()
    
    objective_func = create_multi_objective_function(X_train, y_train, X_val, y_val)
    param_bounds = [ (0.01,0.3), (3,10), (50,300), (0,1), (0.6,1.0), (0.6,1.0) ]
    
    mola = CorrectedMOLA(
        objective_function=objective_func,
        population_size=20,
        iterations=30,
        ref=0.4,
        Rc=100,
        Np=50,
        S=0.8,
        random_state=42
    )
    
    best_params, best_objs = mola.optimize(param_bounds)
    
    if best_params is None:
        print("MOLA优化失败，使用默认参数")
        best_params = [0.1,6,100,0,0.8,0.8]
        best_objs = [np.inf, np.inf]
    
    print(f"MOLA优化完成，耗时: {time.time() - start_time:.2f}秒")
    print(f"最优参数: lr={best_params[0]:.3f}, depth={int(best_params[1])}, n_est={int(best_params[2])}, gamma={best_params[3]:.3f}, sub={best_params[4]:.3f}, col={best_params[5]:.3f}")
    print(f"最优目标: RMSE={best_objs[0]:.4f}, 复杂度={best_objs[1]:.4f}")
    
    return best_params, best_objs

def visualize_288_steps_predictions(y_true, y_pred, save_path="xgboost_288_steps.png"):
    """
    将测试集按每 672 步分组可视化预测 vs 实际
    """
    plt.rcParams['font.sans-serif'] = ['SimHei','Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    n = len(y_true)
    group_size = 288
    n_groups = n // group_size
    remainder = n % group_size

    print(f"总样本数: {n}, 完整组数: {n_groups}, 剩余步数: {remainder}")

    # 绘制每一组
    for i in range(n_groups):
        start = i * group_size
        end = start + group_size
        ts = np.arange(group_size)
        plt.figure(figsize=(10, 4))
        plt.plot(ts, y_true[start:end], label='实际值', color='blue')
        plt.plot(ts, y_pred[start:end], label='预测值', color='red', linestyle='--')
        plt.xlabel("时间步")
        plt.ylabel("电价 (元/MWh)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        # 保存或展示
        group_path = save_path.replace(".png", f"_group_{i+1}.png")
        # plt.savefig(group_path, dpi=300)
        plt.show()
        # plt.close()

# ---------- 1. 读取并预处理数据 ----------
train_path = r'D:\工作\福建电价\code\dataset\merged_data_with_time_features3.xlsx'
df = pd.read_excel(train_path)

df[['hour','minute']] = df['时点'].str.split(':', expand=True).astype(int)
df_sorted = df.sort_values(by=['year','month','day','hour','minute'])

features = [
    '光伏总出力预测','发电总出力','日前系统间联络线输电曲线预测','日前负荷预测',
    '水电含抽蓄出力','非市场化机组出力','风电总出力预测','hour_of_day',
    'month','day_of_year','光伏能源占比','风电能源占比','统调火电出力',
    '火电能源占比','火电负载率'
]

# features = [
#     '风电总出力预测',
#     '光伏总出力预测',
#     '日前负荷预测',
#     '水电含抽蓄出力',
# ]

target = '日前电价（实际）'

# 丢弃缺失值
df_sorted = df_sorted.dropna(subset=features + [target])
X_full = df_sorted[features].values
y_full = df_sorted[target].values

print(f"原始数据形状: X={X_full.shape}, y={y_full.shape}")

# ---------- 2. 数据分割 ----------
print("数据分割...")
# 首先分割出测试集
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_full, y_full, test_size=0.2, random_state=42
)

# 然后从剩余数据中分割出训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.2, random_state=42
)

print(f"训练集形状: X={X_train.shape}, y={y_train.shape}")
print(f"验证集形状: X={X_val.shape}, y={y_val.shape}")
print(f"测试集形状: X={X_test.shape}, y={y_test.shape}")

# ---------- 3. 特征标准化 ----------
print("特征标准化...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# 特征标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print(f"训练集形状: X={X_train.shape}, y={y_train.shape}")
print(f"验证集形状: X={X_val.shape}, y={y_val.shape}")
print(f"测试集形状: X={X_test.shape}, y={y_test.shape}")

# ---------- 4. 选择调参方法 ----------
print("\n" + "="*50)
print("请选择调参方法:")
print("1. 网格搜索 (GridSearchCV)")
print("2. 随机搜索 (RandomizedSearchCV)")
print("3. MOLA多目标优化")
print("4. 不使用调参 (使用默认参数)")
print("="*50)

# 默认使用随机搜索优化
optimization_method = 2  # 可以修改这个数字来选择不同的方法

if optimization_method == 1:
    # 网格搜索
    best_params, best_score = grid_search_optimization(X_train, y_train, X_val, y_val)
    # 转换参数格式
    model_params = {
        'learning_rate': best_params['learning_rate'],
        'max_depth': best_params['max_depth'],
        'n_estimators': best_params['n_estimators'],
        'subsample': best_params['subsample'],
        'colsample_bytree': best_params['colsample_bytree'],
        'gamma': best_params['gamma']
    }
    
elif optimization_method == 2:
    # 随机搜索
    best_params, best_score = random_search_optimization(X_train, y_train, X_val, y_val)
    # 转换参数格式
    model_params = {
        'learning_rate': best_params['learning_rate'],
        'max_depth': best_params['max_depth'],
        'n_estimators': best_params['n_estimators'],
        'subsample': best_params['subsample'],
        'colsample_bytree': best_params['colsample_bytree'],
        'gamma': best_params['gamma']
    }
    
elif optimization_method == 3:
    # MOLA多目标优化
    best_params, best_objs = mola_optimization(X_train, y_train, X_val, y_val)
    # 转换参数格式
    model_params = {
        'learning_rate': best_params[0],
        'max_depth': int(best_params[1]),
        'n_estimators': int(best_params[2]),
        'gamma': best_params[3],
        'subsample': best_params[4],
        'colsample_bytree': best_params[5]
    }
    
else:
    # 使用默认参数
    print("使用默认参数...")
    model_params = {
        'learning_rate': 0.1,
        'max_depth': 6,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0
    }

# ---------- 5. 使用优化后的参数训练最终模型 ----------
print("\n训练最终模型...")
X_combined = np.vstack([X_train, X_val])
y_combined = np.concatenate([y_train, y_val])

model = xgb.XGBRegressor(
    objective="reg:squarederror",
    random_state=42,
    **model_params
)
model.fit(X_combined, y_combined)
y_pred = model.predict(X_test)
# 确保预测值不小于0
y_pred = np.clip(y_pred, 0, None)
y_pred = np.where(y_pred < 140, 0, y_pred)

# ---------- 6. 评估指标 ----------
mae   = mean_absolute_error(y_test, y_pred)
rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
mape  = calculate_mape(y_test, y_pred)
smape = calculate_smape(y_test, y_pred)

print(f"\n最终评估结果:")
print(f"MAE   = {mae:.4f}")
print(f"RMSE  = {rmse:.4f}")
print(f"MAPE  = {mape:.2f}%")
print(f"SMAPE = {smape:.2f}%")

import joblib

model_filename = r"D:\工作\福建电价\code\checkpoint\xgboost_trained_model1.pkl"
scaler_filename = r"D:\工作\福建电价\code\checkpoint\xgboost_scaler1.pkl"
joblib.dump(model, model_filename)
joblib.dump(scaler, scaler_filename)

# ---------- 5. 可视化 ----------
visualize_288_steps_predictions(y_test, y_pred, save_path=r"D:\工作\福建电价\code\results")
print("可视化图表已保存至 ./results/")

print("\nXGBoost优化预测完成！")
