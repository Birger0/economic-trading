import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import io
import time
import joblib
from data.prepare_data import prepare_data
from corrected_mola import CorrectedMOLA

# 修改标准输出的编码为 UTF-8
# sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def create_multi_objective_function(X_train, y_train, X_val, y_val):
    """
    创建用于分类的多目标函数：
    目标1: 验证集准确率（越大越好，需要转换为最小化）
    目标2: 模型复杂度（树深*树数 / 1000，越小越好）
    """
    def objective_function(params):
        try:
            lr, max_depth, n_estimators, gamma, subsample, colsample = params
            model = xgb.XGBClassifier(
                objective='multi:softprob',
                eval_metric='mlogloss',
                learning_rate=lr,
                max_depth=int(max_depth),
                n_estimators=int(n_estimators),
                gamma=gamma,
                subsample=subsample,
                colsample_bytree=colsample,
                random_state=42,
                n_jobs=1
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            accuracy = accuracy_score(y_val, preds)
            # 转换为最小化问题：1 - accuracy
            error_rate = 1 - accuracy
            complexity = (int(max_depth) * int(n_estimators)) / 1000
            return np.array([error_rate, complexity])
        except Exception as e:
            print(f"目标函数评估出错: {e}")
            return np.array([np.inf, np.inf])
    return objective_function

def load_and_prepare_data(file_path, window=9):
    """
    加载数据并准备用于XGBoost分类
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

def train_xgboost_classifier(X, y, test_size=0.2, random_state=42):
    """
    训练XGBoost分类器，增加验证集分割
    """
    # 首先分割出测试集
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 然后从剩余数据中分割出训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=random_state, stratify=y_train_val
    )
    
    print(f"训练集大小: {X_train.shape}")
    print(f"验证集大小: {X_val.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 初始化XGBoost分类器
    xgb_classifier = xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=4,
        eval_metric='mlogloss',
        random_state=random_state,
        tree_method='exact',
        # device='cuda', 
        n_jobs=1  # 设置为1避免并行处理问题
    )
    
    # 训练模型
    print("开始训练XGBoost模型...")
    xgb_classifier.fit(X_train, y_train)
    
    # 预测
    y_pred = xgb_classifier.predict(X_test)
    y_pred_proba = xgb_classifier.predict_proba(X_test)
    
    return xgb_classifier, X_train, X_val, X_test, y_train, y_val, y_test, y_pred, y_pred_proba

def evaluate_model(y_test, y_pred, y_pred_proba, xgb_classifier, X_test):
    """
    评估模型性能
    """
    print("\n" + "="*50)
    print("XGBoost模型评估结果")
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
    cv_scores = cross_val_score(xgb_classifier, X_test, y_test, cv=5)
    print(f"平均准确率: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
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
    base_model = xgb.XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=1
    )
    
    # 网格搜索 - 使用单线程避免编码问题
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring='accuracy',
        n_jobs=1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    # 获取最佳参数
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print(f"网格搜索完成，耗时: {time.time() - start_time:.2f}秒")
    print(f"最佳参数: {best_params}")
    print(f"最佳准确率: {best_score:.4f}")
    
    return best_params, best_score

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
    base_model = xgb.XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=1
    )
    
    # 随机搜索 - 使用单线程避免编码问题
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=50,
        cv=3,
        scoring='accuracy',
        n_jobs=1,
        verbose=1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    # 获取最佳参数
    best_params = random_search.best_params_
    best_score = random_search.best_score_
    
    print(f"随机搜索完成，耗时: {time.time() - start_time:.2f}秒")
    print(f"最佳参数: {best_params}")
    print(f"最佳准确率: {best_score:.4f}")
    
    return best_params, best_score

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
    print(f"最优目标: 错误率={best_objs[0]:.4f}, 复杂度={best_objs[1]:.4f}")
    
    return best_params, best_objs

def hyperparameter_tuning(X_train, y_train, X_test, y_test):
    """
    原有的超参数调优（兼容性保留）
    """
    print("\n" + "="*50)
    print("开始超参数调优...")
    print("="*50)
    
    # 定义参数网格
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    
    # 初始化基础模型
    base_model = xgb.XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=1  # 设置为1避免并行处理问题
    )
    
    # 网格搜索 - 使用单线程避免编码问题
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring='accuracy',
        n_jobs=1,  # 设置为1避免并行处理问题
        verbose=1
    )
    
    # 执行网格搜索
    grid_search.fit(X_train, y_train)
    
    print(f"最佳参数: {grid_search.best_params_}")
    print(f"最佳交叉验证分数: {grid_search.best_score_:.4f}")
    
    # 使用最佳模型进行预测
    best_model = grid_search.best_estimator_
    y_pred_best = best_model.predict(X_test)
    accuracy_best = accuracy_score(y_test, y_pred_best)
    print(f"最佳模型测试集准确率: {accuracy_best:.4f}")
    
    return best_model, grid_search.best_params_

def display_xgboost_evaluation_summary(evaluation_metrics):
    """
    显示XGBoost详细评估指标总结
    """
    print("\n" + "="*60)
    print("XGBoost详细评估指标总结")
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

def plot_results(y_test, y_pred, cm, feature_importance, xgb_classifier):
    """
    绘制结果图表
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 混淆矩阵热力图
    axes[0, 0].set_title('混淆矩阵')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_xlabel('预测标签')
    axes[0, 0].set_ylabel('真实标签')
    
    # 2. 特征重要性
    feature_names = [f'Inflation_{i}' for i in range(9)] + [f'Growth_{i}' for i in range(9)]
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': xgb_classifier.feature_importances_
    }).sort_values('importance', ascending=True)
    
    axes[0, 1].set_title('特征重要性')
    axes[0, 1].barh(range(len(importance_df)), importance_df['importance'])
    axes[0, 1].set_yticks(range(len(importance_df)))
    axes[0, 1].set_yticklabels(importance_df['feature'])
    axes[0, 1].set_xlabel('重要性')
    
    # 3. 预测vs真实值对比
    axes[1, 0].set_title('预测vs真实值对比')
    axes[1, 0].scatter(range(len(y_test)), y_test, alpha=0.6, label='真实值')
    axes[1, 0].scatter(range(len(y_pred)), y_pred, alpha=0.6, label='预测值')
    axes[1, 0].set_xlabel('样本索引')
    axes[1, 0].set_ylabel('商业周期阶段')
    axes[1, 0].legend()
    
    # 4. 各类别预测准确率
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
    bars = axes[1, 1].bar(unique_classes, class_accuracy)
    axes[1, 1].set_xlabel('商业周期阶段')
    axes[1, 1].set_ylabel('准确率')
    
    # 在柱状图上添加数值标签
    for bar, acc in zip(bars, class_accuracy):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{acc:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    # plt.savefig('xgboost_classification_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """
    主函数
    """
    print("XGBoost商业周期分类预测")
    print("="*50)
    
    # 1. 加载和准备数据
    file_path = r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv"
    X, y = load_and_prepare_data(file_path, window=9)
    
    # 2. 训练基础模型并获取数据分割
    xgb_classifier, X_train, X_val, X_test, y_train, y_val, y_test, y_pred, y_pred_proba = train_xgboost_classifier(X, y)
    
    # 3. 评估基础模型
    accuracy, cm, evaluation_metrics = evaluate_model(y_test, y_pred, y_pred_proba, xgb_classifier, X_test)
    
    # 4. 显示详细评估总结
    display_xgboost_evaluation_summary(evaluation_metrics)
    
    # 5. 选择优化方法
    print("\n" + "="*50)
    print("请选择超参数优化方法:")
    print("1. 网格搜索 (GridSearchCV)")
    print("2. 随机搜索 (RandomizedSearchCV)")
    print("3. MOLA多目标优化")
    print("4. 原有的简单网格搜索")
    print("5. 不使用优化 (使用当前基础模型)")
    print("="*50)
    
    # 默认使用随机搜索优化
    optimization_method = 2  # 可以修改这个数字来选择不同的方法
    print(f"选择的优化方法: {optimization_method}")
    
    best_model = None
    best_params = None
    
    if optimization_method == 1:
        # 网格搜索
        best_params, best_score = grid_search_optimization(X_train, y_train, X_val, y_val)
        # 使用最佳参数训练模型
        best_model = xgb.XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=1,
            **best_params
        )
        
    elif optimization_method == 2:
        # 随机搜索
        best_params, best_score = random_search_optimization(X_train, y_train, X_val, y_val)
        # 使用最佳参数训练模型
        best_model = xgb.XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=1,
            **best_params
        )
        
    elif optimization_method == 3:
        # MOLA多目标优化
        best_params_list, best_objs = mola_optimization(X_train, y_train, X_val, y_val)
        # 转换参数格式
        best_params = {
            'learning_rate': best_params_list[0],
            'max_depth': int(best_params_list[1]),
            'n_estimators': int(best_params_list[2]),
            'gamma': best_params_list[3],
            'subsample': best_params_list[4],
            'colsample_bytree': best_params_list[5]
        }
        best_model = xgb.XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=1,
            **best_params
        )
        
    elif optimization_method == 4:
        # 原有的简单网格搜索
        best_model, best_params = hyperparameter_tuning(X_train, y_train, X_test, y_test)
        
    else:
        # 使用当前基础模型
        print("使用当前基础模型，不进行额外优化...")
        best_model = xgb_classifier
        best_params = xgb_classifier.get_params()
    
    # 6. 训练最终模型（如果需要）
    if optimization_method in [1, 2, 3]:
        print("\n训练最终优化模型...")
        # 合并训练集和验证集
        X_combined = np.vstack([X_train, X_val])
        y_combined = np.concatenate([y_train, y_val])
        
        best_model.fit(X_combined, y_combined)
        
        # 使用最终模型进行预测
        y_pred_final = best_model.predict(X_test)
        y_pred_proba_final = best_model.predict_proba(X_test)
        
        # 评估最终模型
        final_accuracy, final_cm, final_evaluation_metrics = evaluate_model(
            y_test, y_pred_final, y_pred_proba_final, best_model, X_test
        )
        
        print(f"\n优化后模型性能提升:")
        print(f"基础模型准确率: {accuracy:.4f}")
        print(f"优化后准确率: {final_accuracy:.4f}")
        print(f"性能提升: {(final_accuracy - accuracy) * 100:.2f}%")
        
        # 使用最终结果进行后续分析
        y_pred = y_pred_final
        y_pred_proba = y_pred_proba_final
        evaluation_metrics = final_evaluation_metrics
        cm = final_cm
        
        # 显示最终评估总结
        display_xgboost_evaluation_summary(evaluation_metrics)
    
    # 7. 绘制结果
    plot_results(y_test, y_pred, cm, best_model.feature_importances_, best_model)
    
    # 8. 保存模型和结果
    # 保存到checkpoints目录
    # model_path = 'checkpoints/best_xgboost_model.pkl'
    # params_path = 'checkpoints/xgboost_optimal_params.pkl'
    # metrics_path = 'checkpoints/xgboost_evaluation_metrics.pkl'
    
    # 确保目录存在
    # import os
    # os.makedirs('checkpoints', exist_ok=True)
    
    # joblib.dump(best_model, model_path)
    # joblib.dump(best_params, params_path)
    # joblib.dump(evaluation_metrics, metrics_path)
    
    # print(f"\n模型和结果已保存:")
    # print(f"- 最佳模型: {model_path}")
    # print(f"- 最优参数: {params_path}")
    # print(f"- 评估指标: {metrics_path}")
    
    # 10. 保存日志到results目录
    # results_dir = 'results'
    # os.makedirs(results_dir, exist_ok=True)
    
    # log_filename = f"{results_dir}/logs_xgboost_optimized.txt"
    # with open(log_filename, 'w', encoding='utf-8') as f:
    #     f.write("XGBoost分类优化结果\n")
    #     f.write("="*50 + "\n\n")
    #     f.write(f"优化方法: {optimization_method}\n")
    #     f.write(f"最优参数: {best_params}\n\n")
    #     f.write("评估指标:\n")
    #     f.write(f"准确率: {evaluation_metrics['accuracy']:.4f}\n")
    #     f.write(f"F1-Macro: {evaluation_metrics['f1_macro']:.4f}\n")
    #     f.write(f"F1-Weighted: {evaluation_metrics['f1_weighted']:.4f}\n")
    #     f.write(f"T1准确率: {evaluation_metrics['t1_accuracy']:.4f}\n")
    #     f.write(f"T2准确率: {evaluation_metrics['t2_accuracy']:.4f}\n\n")
    #     f.write("各类别准确率:\n")
    #     for cls, acc in evaluation_metrics['class_accuracies'].items():
    #         f.write(f"  类别 {cls}: {acc:.4f}\n")
    
    # print(f"- 详细日志: {log_filename}")
    
    # 11. 输出预测示例
    # print("\n预测示例:")
    # print("前10个测试样本的预测结果:")
    # for i in range(min(10, len(y_test))):
    #     if hasattr(y_test, 'iloc'):
    #         true_val = y_test.iloc[i]
    #     else:
    #         true_val = y_test[i]
    #     print(f"样本 {i+1}: 真实值={true_val}, 预测值={y_pred[i]}, 置信度={max(y_pred_proba[i]):.3f}")
    
    print("\nXGBoost分类优化完成！")

if __name__ == "__main__":
    main() 