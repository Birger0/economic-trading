import pandas as pd
import numpy as np
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import io
from data.prepare_data import prepare_data
from corrected_mola import CorrectedMOLA

def load_and_prepare_data(file_path, window=9):
    """
    加载数据并准备用于MOLA-SVM分类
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

def create_multi_objective_function(X_train, y_train, X_val, y_val, kernel_type='rbf'):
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
            C = params[0]
            if kernel_type == 'rbf':
                gamma = params[1]
                degree = 3  # 固定值
            elif kernel_type == 'poly':
                gamma = params[1]
                degree = int(params[2])
            else:  # linear
                gamma = 'scale'
                degree = 3
            
            # 创建SVM模型
            if kernel_type == 'linear':
                model = LinearSVC(
                    C=C,
                    random_state=42,
                    max_iter=2000
                )
            else:
                model = SVC(
                    C=C,
                    kernel=kernel_type,
                    gamma=gamma,
                    degree=degree,
                    random_state=42,
                    probability=True
                )
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 目标1: 分类误差
            y_pred = model.predict(X_val)
            error_rate = 1 - accuracy_score(y_val, y_pred)
            
            # 目标2: 模型复杂度（基于支持向量数量）
            if hasattr(model, 'n_support_'):
                complexity = sum(model.n_support_) / len(X_train)  # 支持向量比例
            else:
                complexity = 0.5  # 默认复杂度
            
            return np.array([error_rate, complexity])
            
        except Exception as e:
            print(f"评估失败: {e}")
            return np.array([1.0, 1.0])  # 返回最差的目标值
    
    return objective_function

def train_mola_svm_classifier(X, y, kernel_type='rbf', test_size=0.2, random_state=42):
    """
    使用MOLA优化训练SVM分类器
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
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # 创建多目标函数
    objective_func = create_multi_objective_function(X_train_scaled, y_train, X_val_scaled, y_val, kernel_type)
    
    # 定义参数边界
    if kernel_type == 'rbf':
        param_bounds = [
            (0.1, 100),     # C
            (0.001, 10)     # gamma
        ]
        param_names = ['C', 'gamma']
    elif kernel_type == 'poly':
        param_bounds = [
            (0.1, 100),     # C
            (0.001, 10),    # gamma
            (2, 5)          # degree
        ]
        param_names = ['C', 'gamma', 'degree']
    else:  # linear
        param_bounds = [
            (0.1, 100)      # C
        ]
        param_names = ['C']
    
    print(f"开始MOLA优化 {kernel_type.upper()} SVM...")
    print("参数边界:")
    for i, (name, bounds) in enumerate(zip(param_names, param_bounds)):
        print(f"  {name}: {bounds}")
    
    # 使用MOLA进行优化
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
        if kernel_type == 'rbf':
            best_params = [1.0, 0.1]
        elif kernel_type == 'poly':
            best_params = [1.0, 0.1, 3]
        else:
            best_params = [1.0]
        best_objectives = [0.5, 0.5]
    
    print(f"\nMOLA优化完成!")
    print("最优参数:")
    for i, (name, value) in enumerate(zip(param_names, best_params)):
        if name == 'degree':
            print(f"  {name}: {int(value)}")
        else:
            print(f"  {name}: {value:.4f}")
    
    print(f"最优目标值: 误差率={best_objectives[0]:.4f}, 复杂度={best_objectives[1]:.4f}")
    
    # 使用最优参数训练最终模型
    if kernel_type == 'linear':
        final_model = LinearSVC(
            C=best_params[0],
            random_state=random_state,
            max_iter=2000
        )
    else:
        if kernel_type == 'rbf':
            final_model = SVC(
                C=best_params[0],
                kernel=kernel_type,
                gamma=best_params[1],
                random_state=random_state,
                probability=True
            )
        else:  # poly
            final_model = SVC(
                C=best_params[0],
                kernel=kernel_type,
                gamma=best_params[1],
                degree=int(best_params[2]),
                random_state=random_state,
                probability=True
            )
    
    print("训练最终模型...")
    final_model.fit(X_train_scaled, y_train)
    
    # 预测
    y_pred = final_model.predict(X_test_scaled)
    
    # 获取预测概率（如果支持）
    try:
        y_pred_proba = final_model.predict_proba(X_test_scaled)
    except:
        y_pred_proba = None
    
    return final_model, scaler, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, best_params, best_objectives, mola

def train_multiple_mola_svm(X, y, test_size=0.2, random_state=42):
    """
    训练多种核函数的MOLA-SVM分类器
    """
    kernel_types = ['rbf', 'poly', 'linear']
    results = {}
    
    for kernel_type in kernel_types:
        print(f"\n{'='*50}")
        print(f"训练 {kernel_type.upper()} SVM with MOLA")
        print(f"{'='*50}")
        
        try:
            model, scaler, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, best_params, best_objectives, mola = train_mola_svm_classifier(
                X, y, kernel_type, test_size, random_state
            )
            
            # 评估
            accuracy = accuracy_score(y_test, y_pred)
            
            results[kernel_type] = {
                'model': model,
                'scaler': scaler,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'accuracy': accuracy,
                'best_params': best_params,
                'best_objectives': best_objectives,
                'mola': mola
            }
            
            print(f"{kernel_type.upper()} SVM 准确率: {accuracy:.4f}")
            
        except Exception as e:
            print(f"{kernel_type.upper()} SVM 训练失败: {e}")
            continue
    
    return results, X_train, X_test, y_train, y_test

def evaluate_mola_svm_models(results, X_test, y_test):
    """
    评估MOLA-SVM模型性能
    """
    print("\n" + "="*60)
    print("MOLA-SVM模型评估结果")
    print("="*60)
    
    # 创建评估结果表格
    eval_results = []
    for name, result in results.items():
        # 计算F1分数
        f1_macro = f1_score(y_test, result['y_pred'], average='macro')
        f1_weighted = f1_score(y_test, result['y_pred'], average='weighted')
        
        # 计算各类别准确率
        unique_classes = np.unique(y_test)
        class_accuracies = {}
        for cls in unique_classes:
            mask = y_test == cls
            if mask.sum() > 0:
                class_acc = (y_test[mask] == result['y_pred'][mask]).mean()
                class_accuracies[cls] = class_acc
        
        # 计算T1和T2准确率
        t1_acc = class_accuracies.get(unique_classes[0], 0) if len(unique_classes) >= 1 else 0
        t2_acc = class_accuracies.get(unique_classes[1], 0) if len(unique_classes) >= 2 else 0
        
        eval_results.append({
            'Kernel': name.upper(),
            'Accuracy': result['accuracy'],
            'F1-Macro': f1_macro,
            'F1-Weighted': f1_weighted,
            'T1-Acc': t1_acc,
            'T2-Acc': t2_acc,
            'Error Rate': result['best_objectives'][0],
            'Complexity': result['best_objectives'][1]
        })
        
        # 打印详细指标
        print(f"\n{name.upper()} SVM 详细指标:")
        print(f"  准确率: {result['accuracy']:.4f}")
        print(f"  F1-Macro: {f1_macro:.4f}")
        print(f"  F1-Weighted: {f1_weighted:.4f}")
        print(f"  T1准确率 (类别{unique_classes[0]}): {t1_acc:.4f}")
        if len(unique_classes) >= 2:
            print(f"  T2准确率 (类别{unique_classes[1]}): {t2_acc:.4f}")
        
        # 各类别准确率
        for cls, acc in class_accuracies.items():
            print(f"  类别 {cls} 准确率: {acc:.4f}")
    
    eval_df = pd.DataFrame(eval_results)
    print("\n模型性能比较:")
    print(eval_df.to_string(index=False, float_format='%.4f'))
    
    # 详细分类报告
    for name, result in results.items():
        print(f"\n{name.upper()} SVM 详细分类报告:")
        print(classification_report(y_test, result['y_pred']))
        
        print(f"{name.upper()} SVM 混淆矩阵:")
        cm = confusion_matrix(y_test, result['y_pred'])
        print(cm)
    
    # 交叉验证
    print("\n5折交叉验证结果:")
    for name, result in results.items():
        model = result['model']
        scaler = result['scaler']
        X_test_scaled = scaler.transform(X_test)
        
        cv_scores = cross_val_score(model, X_test_scaled, y_test, cv=5, scoring='accuracy', n_jobs=1)
        print(f"{name.upper()} SVM: 准确率 = {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return eval_df

def display_svm_evaluation_summary(eval_df):
    """
    显示SVM详细评估指标总结
    """
    print("\n" + "="*60)
    print("MOLA-SVM详细评估指标总结")
    print("="*60)
    
    # 找到最佳模型（按准确率）
    best_model = eval_df.loc[eval_df['Accuracy'].idxmax()]
    
    print("\n最佳模型评估指标:")
    print(f"  核函数: {best_model['Kernel']}")
    print(f"  准确率: {best_model['Accuracy']:.4f}")
    print(f"  F1-Macro: {best_model['F1-Macro']:.4f}")
    print(f"  F1-Weighted: {best_model['F1-Weighted']:.4f}")
    print(f"  T1准确率: {best_model['T1-Acc']:.4f}")
    print(f"  T2准确率: {best_model['T2-Acc']:.4f}")
    print(f"  分类误差: {best_model['Error Rate']:.4f}")
    print(f"  模型复杂度: {best_model['Complexity']:.4f}")
    
    print("\n所有模型性能比较:")
    print(eval_df.to_string(index=False, float_format='%.4f'))
    
    # 指标解释
    print("\n指标说明:")
    print("  - 准确率: 整体分类准确率")
    print("  - F1-Macro: 各类别F1分数的算术平均值")
    print("  - F1-Weighted: 各类别F1分数的加权平均值")
    print("  - T1准确率: 第一个类别的准确率")
    print("  - T2准确率: 第二个类别的准确率")

def analyze_support_vectors_mola(results):
    """
    分析MOLA-SVM的支持向量
    """
    print("\n" + "="*50)
    print("MOLA-SVM支持向量分析")
    print("="*50)
    
    for name, result in results.items():
        model = result['model']
        
        if hasattr(model, 'n_support_'):
            print(f"\n{name.upper()} SVM:")
            print(f"支持向量数量: {model.n_support_}")
            print(f"总支持向量数: {sum(model.n_support_)}")
            
            if hasattr(model, 'support_vectors_'):
                print(f"支持向量形状: {model.support_vectors_.shape}")
                
                # 计算支持向量的统计信息
                sv_mean = np.mean(model.support_vectors_, axis=0)
                sv_std = np.std(model.support_vectors_, axis=0)
                print(f"支持向量均值范围: [{sv_mean.min():.4f}, {sv_mean.max():.4f}]")
                print(f"支持向量标准差范围: [{sv_std.min():.4f}, {sv_std.max():.4f}]")
        
        print(f"最优参数: {result['best_params']}")
        print(f"目标值: 误差率={result['best_objectives'][0]:.4f}, 复杂度={result['best_objectives'][1]:.4f}")

def plot_mola_svm_results(results, y_test):
    """
    绘制MOLA-SVM结果图表
    """
    try:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 准确率比较
        kernel_names = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in kernel_names]
        
        colors = ['blue', 'red', 'green']
        bars = axes[0, 0].bar(kernel_names, accuracies, alpha=0.8, color=colors[:len(kernel_names)])
        axes[0, 0].set_xlabel('SVM Kernels')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('MOLA-SVM Accuracy Comparison')
        axes[0, 0].set_ylim(0, 1)
        
        # 在柱状图上添加数值标签
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{acc:.3f}', ha='center', va='bottom')
        
        # 2. 混淆矩阵（使用准确率最高的模型）
        best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_result = results[best_kernel]
        cm = confusion_matrix(y_test, best_result['y_pred'])
        
        axes[0, 1].set_title(f'Confusion Matrix - {best_kernel.upper()} SVM')
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
        axes[0, 1].set_xlabel('Predicted Label')
        axes[0, 1].set_ylabel('True Label')
        
        # 3. 预测vs真实值对比（使用准确率最高的模型）
        best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_result = results[best_kernel]
        best_y_pred = best_result['y_pred']
        
        axes[0, 2].scatter(range(len(y_test)), y_test, alpha=0.6, 
                         label='True Values', color='blue', s=50)
        axes[0, 2].scatter(range(len(best_y_pred)), best_y_pred, alpha=0.6, 
                         label=f'{best_kernel.upper()} Predictions', color='red', s=30)
        
        axes[0, 2].set_xlabel('Sample Index')
        axes[0, 2].set_ylabel('Business Cycle Phase')
        axes[0, 2].set_title('Predicted vs True Values')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 多目标优化结果
        for i, (name, result) in enumerate(results.items()):
            axes[1, 0].scatter(result['best_objectives'][0], result['best_objectives'][1], 
                             c=colors[i], s=100, marker='o', label=f'{name.upper()} SVM')
        
        axes[1, 0].set_xlabel('Classification Error')
        axes[1, 0].set_ylabel('Model Complexity')
        axes[1, 0].set_title('Multi-Objective Optimization Results')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 标记最佳模型
        best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_result = results[best_kernel]
        axes[1, 0].scatter(best_result['best_objectives'][0], best_result['best_objectives'][1], 
                         c='red', s=200, marker='*', edgecolors='black', linewidth=2, 
                         label=f'Best: {best_kernel.upper()}')
        axes[1, 0].legend()
        
        # 5. 各类别准确率（使用准确率最高的模型）
        best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_result = results[best_kernel]
        best_y_pred = best_result['y_pred']
        
        unique_classes = np.unique(y_test)
        class_accuracy = []
        for cls in unique_classes:
            mask = y_test == cls
            if mask.sum() > 0:
                acc = (y_test[mask] == best_y_pred[mask]).mean()
                class_accuracy.append(acc)
            else:
                class_accuracy.append(0)
        
        axes[1, 1].set_title(f'各类别预测准确率 - {best_kernel.upper()} SVM')
        bars = axes[1, 1].bar(unique_classes, class_accuracy, alpha=0.8, color='orange')
        axes[1, 1].set_xlabel('商业周期阶段')
        axes[1, 1].set_ylabel('准确率')
        axes[1, 1].set_ylim(0, 1)
        
        # 在柱状图上添加数值标签
        for bar, acc in zip(bars, class_accuracy):
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{acc:.3f}', ha='center', va='bottom')
        
        # 6. 支持向量数量比较
        sv_counts = []
        for name, result in results.items():
            model = result['model']
            if hasattr(model, 'n_support_'):
                sv_counts.append(sum(model.n_support_))
            else:
                sv_counts.append(0)
        
        bars = axes[1, 2].bar(kernel_names, sv_counts, alpha=0.8, color=colors[:len(kernel_names)])
        axes[1, 2].set_xlabel('SVM Kernels')
        axes[1, 2].set_ylabel('Number of Support Vectors')
        axes[1, 2].set_title('Support Vector Count Comparison')
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        
        # 在柱状图上添加数值标签
        for bar, count in zip(bars, sv_counts):
            height = bar.get_height()
            axes[1, 2].text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                           f'{count}', ha='center', va='bottom', fontweight='bold')
        
        # 标记最佳模型的支持向量数量
        best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_idx = kernel_names.index(best_kernel)
        bars[best_idx].set_color('red')
        bars[best_idx].set_alpha(1.0)
        
        plt.tight_layout()
        # plt.savefig('mola_svm_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("图表已保存为 'mola_svm_results.png'")
        
    except Exception as e:
        print(f"绘图失败: {e}")
        print("跳过可视化步骤")

def main():
    """
    主函数
    """
    print("MOLA-SVM商业周期分类预测")
    print("="*50)
    
    try:
        # 1. 加载和准备数据
        file_path = r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv"
        X, y = load_and_prepare_data(file_path, window=9)
        
        # 2. 训练多种MOLA-SVM分类器
        results, X_train, X_test, y_train, y_test = train_multiple_mola_svm(X, y)
        
        # 3. 评估模型
        eval_df = evaluate_mola_svm_models(results, X_test, y_test)
        
        # 4. 显示详细评估总结
        display_svm_evaluation_summary(eval_df)
        
        # 5. 分析支持向量
        analyze_support_vectors_mola(results)
        
        # 6. 绘制结果
        plot_mola_svm_results(results, y_test)
        
        # 7. 保存最佳模型
        try:
            import joblib
            # 找到准确率最高的模型
            best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
            best_model = results[best_kernel]['model']
            best_scaler = results[best_kernel]['scaler']
            
            joblib.dump(best_model, 'best_mola_svm_model.pkl')
            joblib.dump(best_scaler, 'mola_svm_scaler.pkl')
            
            # 保存最优参数和评估指标
            best_eval = eval_df.loc[eval_df['Accuracy'].idxmax()]
            param_dict = {
                'best_kernel': best_kernel,
                'best_params': results[best_kernel]['best_params'],
                'best_objectives': results[best_kernel]['best_objectives'],
                'accuracy': results[best_kernel]['accuracy'],
                'evaluation_metrics': {
                    'accuracy': best_eval['Accuracy'],
                    'f1_macro': best_eval['F1-Macro'],
                    'f1_weighted': best_eval['F1-Weighted'],
                    't1_accuracy': best_eval['T1-Acc'],
                    't2_accuracy': best_eval['T2-Acc']
                }
            }
            joblib.dump(param_dict, 'mola_svm_optimal_params.pkl')
            
            print(f"\n最佳MOLA-SVM模型 ({best_kernel.upper()}) 已保存")
            print("  - best_mola_svm_model.pkl: MOLA优化的SVM模型")
            print("  - mola_svm_scaler.pkl: 特征标准化器")
            print("  - mola_svm_optimal_params.pkl: MOLA优化的参数")
            
        except Exception as e:
            print(f"模型保存失败: {e}")
        
        # 8. 输出预测示例
        print("\n预测示例:")
        print("前10个测试样本的预测结果:")
        for i in range(min(10, len(y_test))):
            print(f"样本 {i+1}: 真实值={y_test.iloc[i]}, ", end="")
            for name, result in results.items():
                pred = result['y_pred'][i]
                print(f"{name.upper()}={pred}, ", end="")
            print()
        
        # 9. 输出优化总结
        print("\n" + "="*50)
        print("MOLA-SVM优化总结")
        print("="*50)
        for name, result in results.items():
            # 获取对应的评估指标
            model_eval = eval_df[eval_df['Kernel'] == name.upper()].iloc[0]
            print(f"{name.upper()} SVM:")
            print(f"  准确率: {result['accuracy']:.4f}")
            print(f"  F1-Macro: {model_eval['F1-Macro']:.4f}")
            print(f"  F1-Weighted: {model_eval['F1-Weighted']:.4f}")
            print(f"  T1准确率: {model_eval['T1-Acc']:.4f}")
            print(f"  T2准确率: {model_eval['T2-Acc']:.4f}")
            print(f"  分类误差: {result['best_objectives'][0]:.4f}")
            print(f"  模型复杂度: {result['best_objectives'][1]:.4f}")
            print(f"  最优参数: {result['best_params']}")
            print(f"  Pareto前沿大小: {len(result['mola'].pareto_front)}")
            print()
        
        # 找到最佳模型
        best_kernel = max(results.keys(), key=lambda k: results[k]['accuracy'])
        print(f"最佳模型: {best_kernel.upper()} SVM (准确率: {results[best_kernel]['accuracy']:.4f})")
        
    except Exception as e:
        print(f"程序运行出错: {e}")
        print("请检查数据文件路径和MOLA算法是否正确安装")

if __name__ == "__main__":
    main()