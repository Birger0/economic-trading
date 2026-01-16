import xgboost as xgb
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from MOLA import MOLA  # MOLA优化算法（假设有现成的MOLA实现）

# 示例数据集
X, y = make_classification(n_samples=1000, n_features=10, n_classes=3, random_state=42)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 定义MOLA的优化目标函数
def objective_function(params):
    """
    该函数将由MOLA优化，用于确定XGBoost模型的超参数。
    :param params: MOLA提供的超参数。
    :return: 预测误差，用于优化。
    """
    learning_rate = params[0]  # 学习率
    max_depth = int(params[1])  # 树的最大深度
    n_estimators = int(params[2])  # 树的数量
    gamma = params[3]  # XGBoost的gamma值

    # 使用提供的超参数初始化XGBoost
    model = xgb.XGBClassifier(
        learning_rate=learning_rate,
        max_depth=max_depth,
        n_estimators=n_estimators,
        gamma=gamma,
        objective='multi:softmax',  # 多分类问题
        eval_metric='mlogloss',     # 多分类对数损失
        n_jobs=1,                   # 设置为1避免并行处理问题
        tree_method='gpu_hist',     # 使用GPU加速训练
        device='cuda'               # 使用GPU
    )

    # 训练模型
    model.fit(X_train, y_train)
    
    # 预测并计算准确率
    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    
    # 目标函数返回误差，通常返回1 - 准确率，因为MOLA是最小化问题
    return 1 - accuracy

# 使用MOLA进行XGBoost超参数的优化
mola = MOLA(objective_function)  # 假设MOLA有一个初始化方法
optimal_params = mola.optimize()

# 输出优化后的超参数
print(f"Optimized Parameters: {optimal_params}")

# 使用优化后的超参数训练最终模型
final_model = xgb.XGBClassifier(
    learning_rate=optimal_params[0],
    max_depth=int(optimal_params[1]),
    n_estimators=int(optimal_params[2]),
    gamma=optimal_params[3],
    objective='multi:softmax',
    eval_metric='mlogloss',
    n_jobs=1,
    tree_method='gpu_hist',
    device='cuda'
)

# 训练最终模型
final_model.fit(X_train, y_train)

# 预测结果
y_pred_final = final_model.predict(X_test)

# 计算最终模型的准确率
accuracy_final = np.mean(y_pred_final == y_test)
print(f"Final Model Accuracy: {accuracy_final:.4f}")

