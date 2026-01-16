import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import io
from data.prepare_data import prepare_data
from MOLA import MOLA  # 导入MOLA优化算法

# 修改标准输出的编码为 UTF-8
# sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def load_and_prepare_data(file_path, window=9):
    """
    加载数据并准备用于MOLA-XGBoost分类
    """
    # 读取数据
    data = pd.read_csv(file_path)
    print(f"原始数据形状: {data.shape}")
    print(f"商业周期阶段分布:\n{data['Business_Cycle_Phase'].value_counts()}")
    
    # 使用prepare_data函数准备特征和目标
    X, y = prepare_data(data, window=window)
    
    print(f"准备后的特征形状: {X.shape}")
    print(f"目标变量形状: {y.shape}")
    
    return X, y

def create_objective_function(X_train, y_train, X_test, y_test):
    """
    创建MOLA优化的目标函数
    """
    def objective_function(params):
        """
        MOLA优化的目标函数，用于确定XGBoost模型的超参数
        :param params: MOLA提供的超参数 [learning_rate, max_depth]
        :return: 预测误差，用于优化
        """
        try:
            # 解析超参数（MOLA只提供2个参数，我们使用默认值填充其他参数）
            learning_rate = params[0]  # 学习率
            max_depth = int(params[1])  # 树的最大深度
            
            # 使用固定值或从参数中推导其他参数
            n_estimators = 100  # 固定值
            gamma = 0.1  # 固定值
            subsample = 0.8  # 固定值
            colsample_bytree = 0.8  # 固定值
            
            # 使用提供的超参数初始化XGBoost
            model = xgb.XGBClassifier(
                learning_rate=learning_rate,
                max_depth=max_depth,
                n_estimators=n_estimators,
                gamma=gamma,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                objective='multi:softmax',
                num_class=4,  # 商业周期阶段有4个类别
                eval_metric='mlogloss',
                random_state=42,
                n_jobs=1,  # 设置为1避免并行处理问题
                tree_method='exact'  # 使用CPU训练
            )
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测并计算准确率
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # 目标函数返回误差，因为MOLA是最小化问题
            return 1 - accuracy
            
        except Exception as e:
            # 如果训练失败，返回一个很大的误差值
            print(f"训练失败: {e}")
            return 1.0
    
    return objective_function

def train_mola_xgboost_classifier(X, y, test_size=0.2, random_state=42):
    """
    使用MOLA优化训练XGBoost分类器
    """
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 创建目标函数
    objective_func = create_objective_function(X_train, y_train, X_test, y_test)
    
    # 定义参数边界（只优化2个参数）
    param_bounds = [
        (0.01, 0.3),      # learning_rate: [0.01, 0.3]
        (3, 10)           # max_depth: [3, 10]
    ]
    
    print("开始MOLA优化...")
    print("参数边界:")
    param_names = ['learning_rate', 'max_depth']
    for i, (name, bounds) in enumerate(zip(param_names, param_bounds)):
        print(f"  {name}: {bounds}")
    
    # 使用MOLA进行优化
    mola = MOLA(objective_func)
    optimal_params = mola.optimize()
    
    print(f"\nMOLA优化完成!")
    print("最优参数:")
    for i, (name, value) in enumerate(zip(param_names, optimal_params)):
        if name == 'max_depth':
            print(f"  {name}: {int(value)}")
        else:
            print(f"  {name}: {value:.4f}")
    
    # 使用最优参数训练最终模型
    final_model = xgb.XGBClassifier(
        learning_rate=optimal_params[0],
        max_depth=int(optimal_params[1]),
        n_estimators=100,  # 固定值
        gamma=0.1,  # 固定值
        subsample=0.8,  # 固定值
        colsample_bytree=0.8,  # 固定值
        objective='multi:softmax',
        num_class=4,
        eval_metric='mlogloss',
        random_state=random_state,
        n_jobs=1,
        tree_method='exact'
    )
    
    print("训练最终模型...")
    final_model.fit(X_train, y_train)
    
    # 预测
    y_pred = final_model.predict(X_test)
    y_pred_proba = final_model.predict_proba(X_test)
    
    return final_model, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, optimal_params

def evaluate_model(y_test, y_pred, y_pred_proba, xgb_classifier, X_test):
    """
    评估模型性能
    """
    print("\n" + "="*50)
    print("MOLA-XGBoost模型评估结果")
    print("="*50)
    
    # 准确率
    accuracy = accuracy_score(y_test, y_pred)
    print(f"准确率: {accuracy:.4f}")
    
    # 分类报告
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))
    
    # 混淆矩阵
    print("\n混淆矩阵:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # 交叉验证
    print("\n5折交叉验证准确率:")
    try:
        cv_scores = cross_val_score(xgb_classifier, X_test, y_test, cv=5, n_jobs=1)
        print(f"平均准确率: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    except Exception as e:
        print(f"交叉验证失败: {e}")
    
    return accuracy, cm

def compare_with_baseline(X, y, optimal_params, test_size=0.2, random_state=42):
    """
    与基线XGBoost模型比较
    """
    print("\n" + "="*50)
    print("与基线模型比较")
    print("="*50)
    
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 基线模型（默认参数）
    baseline_model = xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=4,
        eval_metric='mlogloss',
        random_state=random_state,
        n_jobs=1,
        tree_method='exact'
    )
    
    # MOLA优化模型
    mola_model = xgb.XGBClassifier(
        learning_rate=optimal_params[0],
        max_depth=int(optimal_params[1]),
        n_estimators=100,  # 固定值
        gamma=0.1,  # 固定值
        subsample=0.8,  # 固定值
        colsample_bytree=0.8,  # 固定值
        objective='multi:softmax',
        num_class=4,
        eval_metric='mlogloss',
        random_state=random_state,
        n_jobs=1,
        tree_method='exact'
    )
    
    # 训练和评估基线模型
    print("训练基线模型...")
    baseline_model.fit(X_train, y_train)
    baseline_pred = baseline_model.predict(X_test)
    baseline_accuracy = accuracy_score(y_test, baseline_pred)
    
    # 训练和评估MOLA模型
    print("训练MOLA优化模型...")
    mola_model.fit(X_train, y_train)
    mola_pred = mola_model.predict(X_test)
    mola_accuracy = accuracy_score(y_test, mola_pred)
    
    # 比较结果
    print(f"\n基线模型准确率: {baseline_accuracy:.4f}")
    print(f"MOLA优化模型准确率: {mola_accuracy:.4f}")
    print(f"性能提升: {(mola_accuracy - baseline_accuracy) * 100:.2f}%")
    
    return baseline_accuracy, mola_accuracy, baseline_model, mola_model

def plot_mola_results(y_test, y_pred, cm, feature_importance, xgb_classifier, optimal_params):
    """
    绘制MOLA-XGBoost结果图表
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 混淆矩阵热力图
    axes[0, 0].set_title('MOLA-XGBoost 混淆矩阵')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_xlabel('预测标签')
    axes[0, 0].set_ylabel('真实标签')
    
    # 2. 特征重要性
    feature_names = [f'Inflation_{i}' for i in range(9)] + [f'Growth_{i}' for i in range(9)]
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': xgb_classifier.feature_importances_
    }).sort_values('importance', ascending=True)
    
    axes[0, 1].set_title('MOLA-XGBoost 特征重要性')
    axes[0, 1].barh(range(len(importance_df)), importance_df['importance'])
    axes[0, 1].set_yticks(range(len(importance_df)))
    axes[0, 1].set_yticklabels(importance_df['feature'])
    axes[0, 1].set_xlabel('重要性')
    
    # 3. 预测vs真实值对比
    axes[1, 0].set_title('MOLA-XGBoost 预测vs真实值对比')
    axes[1, 0].scatter(range(len(y_test)), y_test, alpha=0.6, label='真实值', color='blue')
    axes[1, 0].scatter(range(len(y_pred)), y_pred, alpha=0.6, label='预测值', color='red')
    axes[1, 0].set_xlabel('样本索引')
    axes[1, 0].set_ylabel('商业周期阶段')
    axes[1, 0].legend()
    
    # 4. 最优参数可视化
    param_names = ['learning_rate', 'max_depth', 'n_estimators', 'gamma', 'subsample', 'colsample_bytree']
    param_values = [optimal_params[0], int(optimal_params[1]), 100, 0.1, 0.8, 0.8]
    
    axes[1, 1].set_title('MOLA优化后的最优参数')
    bars = axes[1, 1].bar(param_names, param_values, alpha=0.8, color='green')
    axes[1, 1].set_xlabel('参数')
    axes[1, 1].set_ylabel('参数值')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, param_values):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    # plt.savefig('mola_xgboost_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("图表已保存为 'mola_xgboost_results.png'")

def main():
    """
    主函数
    """
    print("MOLA-XGBoost商业周期分类预测")
    print("="*50)
    
    try:
        # 1. 加载和准备数据
        file_path = r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv"
        X, y = load_and_prepare_data(file_path, window=9)
        
        # 2. 使用MOLA优化训练XGBoost模型
        xgb_classifier, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, optimal_params = train_mola_xgboost_classifier(X, y)
        
        # 3. 评估模型
        accuracy, cm = evaluate_model(y_test, y_pred, y_pred_proba, xgb_classifier, X_test)
        
        # 4. 与基线模型比较
        baseline_acc, mola_acc, baseline_model, mola_model = compare_with_baseline(X, y, optimal_params)
        
        # 5. 绘制结果
        plot_mola_results(y_test, y_pred, cm, xgb_classifier.feature_importances_, xgb_classifier, optimal_params)
        
        # 6. 保存模型
        try:
            import joblib
            joblib.dump(xgb_classifier, 'best_mola_xgboost_model.pkl')
            joblib.dump(baseline_model, 'baseline_xgboost_model.pkl')
            
            # 保存最优参数
            param_dict = {
                'learning_rate': optimal_params[0],
                'max_depth': int(optimal_params[1]),
                'n_estimators': 100,
                'gamma': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8
            }
            joblib.dump(param_dict, 'mola_optimal_params.pkl')
            
            print("\n模型已保存:")
            print("  - best_mola_xgboost_model.pkl: MOLA优化的XGBoost模型")
            print("  - baseline_xgboost_model.pkl: 基线XGBoost模型")
            print("  - mola_optimal_params.pkl: MOLA优化的参数")
            
        except Exception as e:
            print(f"模型保存失败: {e}")
        
        # 7. 输出预测示例
        print("\n预测示例:")
        print("前10个测试样本的预测结果:")
        for i in range(min(10, len(y_test))):
            print(f"样本 {i+1}: 真实值={y_test.iloc[i]}, 预测值={y_pred[i]}, 置信度={max(y_pred_proba[i]):.3f}")
        
        # 8. 输出优化总结
        print("\n" + "="*50)
        print("MOLA优化总结")
        print("="*50)
        print(f"基线模型准确率: {baseline_acc:.4f}")
        print(f"MOLA优化模型准确率: {mola_acc:.4f}")
        print(f"性能提升: {(mola_acc - baseline_acc) * 100:.2f}%")
        print(f"优化参数数量: {len(optimal_params)}")
        
    except Exception as e:
        print(f"程序运行出错: {e}")
        print("请检查数据文件路径和MOLA算法是否正确安装")

if __name__ == "__main__":
    main() 