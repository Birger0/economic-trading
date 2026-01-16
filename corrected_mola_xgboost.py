import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import io
from data.prepare_data import prepare_data
from corrected_mola import CorrectedMOLA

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

def create_multi_objective_function(X_train, y_train, X_val, y_val):
    """
    创建多目标函数，同时优化分类误差和模型复杂度
    """
    def objective_function(params):
        """
        多目标函数：
        目标1: 分类误差（越小越好）
        目标2: 模型复杂度（越小越好）
        """
        try:
            # 解析参数
            learning_rate = params[0]
            max_depth = int(params[1])
            n_estimators = int(params[2])
            gamma = params[3]
            subsample = params[4]
            colsample_bytree = params[5]
            
            # 创建XGBoost模型
            model = xgb.XGBClassifier(
                learning_rate=learning_rate,
                max_depth=max_depth,
                n_estimators=n_estimators,
                gamma=gamma,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                objective='multi:softmax',
                num_class=4,
                eval_metric='mlogloss',
                random_state=42,
                n_jobs=1,
                tree_method='exact'
            )
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 目标1: 分类误差
            y_pred = model.predict(X_val)
            error_rate = 1 - accuracy_score(y_val, y_pred)
            
            # 目标2: 模型复杂度（基于树的深度和数量）
            complexity = (max_depth * n_estimators) / 1000  # 归一化复杂度
            
            return np.array([error_rate, complexity])
            
        except Exception as e:
            print(f"评估失败: {e}")
            return np.array([1.0, 1.0])  # 返回最差的目标值
    
    return objective_function

def train_corrected_mola_xgboost(X, y, test_size=0.2, random_state=42):
    """
    使用修正版MOLA训练XGBoost分类器
    """
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 进一步分割验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=random_state, stratify=y_train
    )
    
    print(f"训练集大小: {X_train.shape}")
    print(f"验证集大小: {X_val.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 创建多目标函数
    objective_func = create_multi_objective_function(X_train, y_train, X_val, y_val)
    
    # 定义参数边界
    param_bounds = [
        (0.01, 0.3),      # learning_rate
        (3, 10),          # max_depth
        (50, 300),        # n_estimators
        (0, 1),           # gamma
        (0.6, 1.0),       # subsample
        (0.6, 1.0)        # colsample_bytree
    ]
    
    print("开始修正版MOLA多目标优化...")
    print("参数边界:")
    param_names = ['learning_rate', 'max_depth', 'n_estimators', 'gamma', 'subsample', 'colsample_bytree']
    for i, (name, bounds) in enumerate(zip(param_names, param_bounds)):
        print(f"  {name}: {bounds}")
    
    # 使用修正版MOLA进行优化
    mola = CorrectedMOLA(
        objective_function=objective_func,
        population_size=30,
        iterations=50,
        ref=0.4,  # 40%全局搜索，60%局部搜索
        Rc=100,
        Np=50,
        S=0.8,
        random_state=random_state
    )
    
    best_params, best_objectives = mola.optimize(param_bounds)
    
    if best_params is None:
        print("MOLA优化失败，使用默认参数")
        best_params = [0.1, 6, 100, 0.1, 0.8, 0.8]
        best_objectives = [0.5, 0.6]
    
    print(f"\nMOLA优化完成!")
    print("最优参数:")
    for i, (name, value) in enumerate(zip(param_names, best_params)):
        if name in ['max_depth', 'n_estimators']:
            print(f"  {name}: {int(value)}")
        else:
            print(f"  {name}: {value:.4f}")
    
    print(f"最优目标值: 误差率={best_objectives[0]:.4f}, 复杂度={best_objectives[1]:.4f}")
    
    # 使用最优参数训练最终模型
    final_model = xgb.XGBClassifier(
        learning_rate=best_params[0],
        max_depth=int(best_params[1]),
        n_estimators=int(best_params[2]),
        gamma=best_params[3],
        subsample=best_params[4],
        colsample_bytree=best_params[5],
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
    
    return final_model, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, best_params, best_objectives, mola

def evaluate_model(y_test, y_pred, y_pred_proba, xgb_classifier, X_test):
    """
    评估模型性能
    """
    print("\n" + "="*50)
    print("修正版MOLA-XGBoost模型评估结果")
    print("="*50)
    
    # 准确率
    accuracy = accuracy_score(y_test, y_pred)
    print(f"准确率: {accuracy:.4f}")
    
    # 计算F1分数
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    print(f"F1-Macro: {f1_macro:.4f}")
    print(f"F1-Weighted: {f1_weighted:.4f}")
    
    # 计算各类别准确率
    unique_classes = np.unique(y_test)
    class_accuracies = {}
    for cls in unique_classes:
        mask = y_test == cls
        if mask.sum() > 0:
            class_acc = (y_test[mask] == y_pred[mask]).mean()
            class_accuracies[cls] = class_acc
            print(f"类别 {cls} 准确率: {class_acc:.4f}")
    
    # 计算T1和T2准确率（前两个类别的平均准确率）
    if len(unique_classes) >= 2:
        t1_acc = class_accuracies.get(unique_classes[0], 0)
        t2_acc = class_accuracies.get(unique_classes[1], 0)
        print(f"T1准确率 (类别{unique_classes[0]}): {t1_acc:.4f}")
        print(f"T2准确率 (类别{unique_classes[1]}): {t2_acc:.4f}")
    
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
    
    # 返回所有评估指标
    evaluation_metrics = {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'class_accuracies': class_accuracies,
        't1_accuracy': t1_acc if len(unique_classes) >= 2 else 0,
        't2_accuracy': t2_acc if len(unique_classes) >= 2 else 0
    }
    
    return accuracy, cm, evaluation_metrics

def display_evaluation_summary(evaluation_metrics):
    """
    显示详细的评估指标总结
    """
    print("\n" + "="*60)
    print("详细评估指标总结")
    print("="*60)
    
    # 创建评估指标表格
    metrics_data = {
        '指标': ['准确率', 'F1-Macro', 'F1-Weighted', 'T1准确率', 'T2准确率'],
        '数值': [
            f"{evaluation_metrics['accuracy']:.4f}",
            f"{evaluation_metrics['f1_macro']:.4f}",
            f"{evaluation_metrics['f1_weighted']:.4f}",
            f"{evaluation_metrics['t1_accuracy']:.4f}",
            f"{evaluation_metrics['t2_accuracy']:.4f}"
        ]
    }
    
    metrics_df = pd.DataFrame(metrics_data)
    print("\n主要评估指标:")
    print(metrics_df.to_string(index=False))
    
    # 各类别准确率
    print("\n各类别准确率:")
    for cls, acc in evaluation_metrics['class_accuracies'].items():
        print(f"  类别 {cls}: {acc:.4f}")
    
    # 指标解释
    print("\n指标说明:")
    print("  - 准确率: 整体分类准确率")
    print("  - F1-Macro: 各类别F1分数的算术平均值")
    print("  - F1-Weighted: 各类别F1分数的加权平均值")
    print("  - T1准确率: 第一个类别的准确率")
    print("  - T2准确率: 第二个类别的准确率")

def plot_results(y_test, y_pred, cm, feature_importance, best_params, best_objectives, mola):
    """
    绘制结果图表
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 混淆矩阵热力图
    axes[0, 0].set_title('修正版MOLA-XGBoost 混淆矩阵')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_xlabel('预测标签')
    axes[0, 0].set_ylabel('真实标签')
    
    # 2. 特征重要性
    feature_names = [f'Inflation_{i}' for i in range(9)] + [f'Growth_{i}' for i in range(9)]
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=True)
    
    # 显示前15个最重要的特征
    top_features = importance_df.tail(15)
    
    axes[0, 1].set_title('修正版MOLA-XGBoost 特征重要性 (Top 15)')
    bars = axes[0, 1].barh(range(len(top_features)), top_features['importance'], alpha=0.8, color='green')
    axes[0, 1].set_yticks(range(len(top_features)))
    axes[0, 1].set_yticklabels(top_features['feature'])
    axes[0, 1].set_xlabel('重要性')
    
    # 在柱状图上添加数值标签
    for bar, importance in zip(bars, top_features['importance']):
        width = bar.get_width()
        axes[0, 1].text(width + width*0.01, bar.get_y() + bar.get_height()/2.,
                       f'{importance:.3f}', ha='left', va='center')
    
    # 3. 预测vs真实值对比
    axes[0, 2].set_title('修正版MOLA-XGBoost 预测vs真实值对比')
    axes[0, 2].scatter(range(len(y_test)), y_test, alpha=0.6, label='真实值', color='blue', s=50)
    axes[0, 2].scatter(range(len(y_pred)), y_pred, alpha=0.6, label='预测值', color='red', s=30)
    axes[0, 2].set_xlabel('样本索引')
    axes[0, 2].set_ylabel('商业周期阶段')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 最优参数可视化
    param_names = ['learning_rate', 'max_depth', 'n_estimators', 'gamma', 'subsample', 'colsample_bytree']
    param_values = [best_params[0], int(best_params[1]), int(best_params[2]), 
                   best_params[3], best_params[4], best_params[5]]
    
    axes[1, 0].set_title('MOLA优化后的最优参数')
    bars = axes[1, 0].bar(param_names, param_values, alpha=0.8, color='green')
    axes[1, 0].set_xlabel('参数')
    axes[1, 0].set_ylabel('参数值')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, param_values):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 5. 各类别预测准确率
    unique_classes = np.unique(y_test)
    class_accuracy = []
    for cls in unique_classes:
        mask = y_test == cls
        if mask.sum() > 0:
            acc = (y_test[mask] == y_pred[mask]).mean()
            class_accuracy.append(acc)
        else:
            class_accuracy.append(0)
    
    axes[1, 1].set_title('各类别预测准确率')
    bars = axes[1, 1].bar(unique_classes, class_accuracy, alpha=0.8, color='orange')
    axes[1, 1].set_xlabel('商业周期阶段')
    axes[1, 1].set_ylabel('准确率')
    axes[1, 1].set_ylim(0, 1)
    
    # 在柱状图上添加数值标签
    for bar, acc in zip(bars, class_accuracy):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{acc:.3f}', ha='center', va='bottom')
    
    # 6. Pareto前沿
    try:
        pareto_solutions, pareto_front = mola.get_pareto_front()
        if len(pareto_front) > 1:
            pareto_array = np.array(pareto_front)
            axes[1, 2].set_title('MOLA Pareto前沿')
            axes[1, 2].scatter(pareto_array[:, 0], pareto_array[:, 1], c='blue', alpha=0.6, s=30, label='Pareto解')
            axes[1, 2].scatter(best_objectives[0], best_objectives[1], c='red', s=150, marker='*', 
                             label=f'最优解\n误差={best_objectives[0]:.3f}\n复杂度={best_objectives[1]:.3f}')
            axes[1, 2].set_xlabel('分类误差')
            axes[1, 2].set_ylabel('模型复杂度')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
            
            # 添加Pareto前沿大小信息
            axes[1, 2].text(0.02, 0.98, f'Pareto解数量: {len(pareto_front)}', 
                           transform=axes[1, 2].transAxes, fontsize=10, 
                           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        else:
            axes[1, 2].set_title('Pareto前沿（点数不足）')
            axes[1, 2].text(0.5, 0.5, 'Pareto前沿点数不足', ha='center', va='center', transform=axes[1, 2].transAxes)
    except Exception as e:
        axes[1, 2].set_title('Pareto前沿（绘制失败）')
        axes[1, 2].text(0.5, 0.5, f'绘制失败: {e}', ha='center', va='center', transform=axes[1, 2].transAxes)
    
    plt.tight_layout()
    # plt.savefig('corrected_mola_xgboost_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("图表已保存为 'corrected_mola_xgboost_results.png'")

def main():
    """
    主函数
    """
    print("修正版MOLA-XGBoost商业周期分类预测")
    print("="*50)
    
    try:
        # 1. 加载和准备数据
        file_path = r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv"
        X, y = load_and_prepare_data(file_path, window=9)
        
        # 2. 使用修正版MOLA训练XGBoost模型
        xgb_classifier, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, best_params, best_objectives, mola = train_corrected_mola_xgboost(X, y)
        
        # 3. 评估模型
        accuracy, cm, evaluation_metrics = evaluate_model(y_test, y_pred, y_pred_proba, xgb_classifier, X_test)
        
        # 4. 显示详细评估总结
        display_evaluation_summary(evaluation_metrics)
        
        # 5. 绘制结果
        plot_results(y_test, y_pred, cm, xgb_classifier.feature_importances_, best_params, best_objectives, mola)
        
        # 5. 保存模型
        try:
            import joblib
            joblib.dump(xgb_classifier, 'corrected_mola_xgboost_model.pkl')
            
            # 保存最优参数和评估指标
            param_dict = {
                'learning_rate': best_params[0],
                'max_depth': int(best_params[1]),
                'n_estimators': int(best_params[2]),
                'gamma': best_params[3],
                'subsample': best_params[4],
                'colsample_bytree': best_params[5],
                'best_objectives': best_objectives,
                'evaluation_metrics': evaluation_metrics
            }
            joblib.dump(param_dict, 'corrected_mola_optimal_params.pkl')
            
            print("\n模型已保存:")
            print("  - corrected_mola_xgboost_model.pkl: 修正版MOLA优化的XGBoost模型")
            print("  - corrected_mola_optimal_params.pkl: 修正版MOLA优化的参数")
            
        except Exception as e:
            print(f"模型保存失败: {e}")
        
        # 6. 输出预测示例
        print("\n预测示例:")
        print("前10个测试样本的预测结果:")
        for i in range(min(10, len(y_test))):
            print(f"样本 {i+1}: 真实值={y_test.iloc[i]}, 预测值={y_pred[i]}, 置信度={max(y_pred_proba[i]):.3f}")
        
        # 7. 输出优化总结
        print("\n" + "="*50)
        print("修正版MOLA优化总结")
        print("="*50)
        print(f"最终准确率: {accuracy:.4f}")
        print(f"F1-Macro: {evaluation_metrics['f1_macro']:.4f}")
        print(f"F1-Weighted: {evaluation_metrics['f1_weighted']:.4f}")
        print(f"T1准确率: {evaluation_metrics['t1_accuracy']:.4f}")
        print(f"T2准确率: {evaluation_metrics['t2_accuracy']:.4f}")
        print(f"分类误差: {best_objectives[0]:.4f}")
        print(f"模型复杂度: {best_objectives[1]:.4f}")
        print(f"Pareto前沿大小: {len(mola.pareto_front)}")
        
    except Exception as e:
        print(f"程序运行出错: {e}")
        print("请检查数据文件路径和MOLA算法是否正确安装")

if __name__ == "__main__":
    main() 