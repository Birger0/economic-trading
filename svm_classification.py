import pandas as pd
import numpy as np
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import io
from data.prepare_data import prepare_data

# 修改标准输出的编码为 UTF-8
# sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def load_and_prepare_data(file_path, window=9):
    """
    加载数据并准备用于SVM分类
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

def train_svm_classifiers(X, y, test_size=0.2, random_state=42):
    """
    训练多种SVM分类器
    """
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 标准化特征（SVM对特征缩放很敏感）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 定义SVM分类器
    classifiers = {
        'Linear SVM': LinearSVC(random_state=random_state, max_iter=2000),
        'RBF SVM': SVC(kernel='rbf', random_state=random_state, probability=True),
        'Polynomial SVM': SVC(kernel='poly', degree=2, random_state=random_state, probability=True),
        'Sigmoid SVM': SVC(kernel='sigmoid', random_state=random_state, probability=True),
        'Nu-SVM': NuSVC(random_state=random_state, probability=True)
    }
    
    results = {}
    
    for name, classifier in classifiers.items():
        print(f"\n训练 {name}...")
        
        # 训练模型
        classifier.fit(X_train_scaled, y_train)
        
        # 预测
        y_pred = classifier.predict(X_test_scaled)
        
        # 获取预测概率（如果支持）
        try:
            y_pred_proba = classifier.predict_proba(X_test_scaled)
        except:
            y_pred_proba = None
        
        # 评估
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'classifier': classifier,
            'scaler': scaler,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'accuracy': accuracy
        }
        
        print(f"{name} 准确率: {accuracy:.4f}")
    
    return results, X_train, X_test, y_train, y_test

def evaluate_classifiers(results, X_test, y_test):
    """
    详细评估分类器性能
    """
    print("\n" + "="*60)
    print("SVM分类器详细评估结果")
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
            'Classifier': name,
            'Accuracy': result['accuracy'],
            'F1-Macro': f1_macro,
            'F1-Weighted': f1_weighted,
            'T1-Acc': t1_acc,
            'T2-Acc': t2_acc
        })
        
        # 打印详细指标
        print(f"\n{name} 详细指标:")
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
    print("\n分类器性能比较:")
    print(eval_df.to_string(index=False, float_format='%.4f'))
    
    # 详细分类报告
    for name, result in results.items():
        print(f"\n{name} 详细分类报告:")
        print(classification_report(y_test, result['y_pred']))
        
        print(f"{name} 混淆矩阵:")
        cm = confusion_matrix(y_test, result['y_pred'])
        print(cm)
    
    # 交叉验证
    print("\n5折交叉验证结果:")
    for name, result in results.items():
        classifier = result['classifier']
        cv_scores = cross_val_score(classifier, X_test, y_test, cv=5, scoring='accuracy', n_jobs=1)
        print(f"{name}: 准确率 = {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return eval_df

def display_svm_evaluation_summary(eval_df):
    """
    显示SVM详细评估指标总结
    """
    print("\n" + "="*60)
    print("SVM详细评估指标总结")
    print("="*60)
    
    # 找到最佳模型（按准确率）
    best_model = eval_df.loc[eval_df['Accuracy'].idxmax()]
    
    print("\n最佳模型评估指标:")
    print(f"  分类器: {best_model['Classifier']}")
    print(f"  准确率: {best_model['Accuracy']:.4f}")
    print(f"  F1-Macro: {best_model['F1-Macro']:.4f}")
    print(f"  F1-Weighted: {best_model['F1-Weighted']:.4f}")
    print(f"  T1准确率: {best_model['T1-Acc']:.4f}")
    print(f"  T2准确率: {best_model['T2-Acc']:.4f}")
    
    print("\n所有模型性能比较:")
    print(eval_df.to_string(index=False, float_format='%.4f'))
    
    # 指标解释
    print("\n指标说明:")
    print("  - 准确率: 整体分类准确率")
    print("  - F1-Macro: 各类别F1分数的算术平均值")
    print("  - F1-Weighted: 各类别F1分数的加权平均值")
    print("  - T1准确率: 第一个类别的准确率")
    print("  - T2准确率: 第二个类别的准确率")

def hyperparameter_tuning(X_train, y_train, X_test, y_test):
    """
    SVM超参数调优
    """
    print("\n" + "="*50)
    print("开始SVM超参数调优...")
    print("="*50)
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # RBF SVM超参数调优
    print("RBF SVM超参数调优...")
    rbf_params = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
    }
    
    rbf_grid = GridSearchCV(
        SVC(kernel='rbf', random_state=42, probability=True),
        rbf_params,
        cv=3,
        scoring='accuracy',
        n_jobs=1,
        verbose=1
    )
    
    rbf_grid.fit(X_train_scaled, y_train)
    print(f"最佳RBF SVM参数: {rbf_grid.best_params_}")
    print(f"最佳RBF SVM分数: {rbf_grid.best_score_:.4f}")
    
    # Linear SVM超参数调优
    print("\nLinear SVM超参数调优...")
    linear_params = {
        'C': [0.1, 1, 10, 100],
        'loss': ['hinge', 'squared_hinge']
    }
    
    linear_grid = GridSearchCV(
        LinearSVC(random_state=42, max_iter=2000),
        linear_params,
        cv=3,
        scoring='accuracy',
        n_jobs=1,
        verbose=1
    )
    
    linear_grid.fit(X_train_scaled, y_train)
    print(f"最佳Linear SVM参数: {linear_grid.best_params_}")
    print(f"最佳Linear SVM分数: {linear_grid.best_score_:.4f}")
    
    # 使用最佳模型进行预测
    best_rbf = rbf_grid.best_estimator_
    best_linear = linear_grid.best_estimator_
    
    y_pred_rbf = best_rbf.predict(X_test_scaled)
    y_pred_linear = best_linear.predict(X_test_scaled)
    
    print(f"\n最佳RBF SVM测试集准确率: {accuracy_score(y_test, y_pred_rbf):.4f}")
    print(f"最佳Linear SVM测试集准确率: {accuracy_score(y_test, y_pred_linear):.4f}")
    
    return {
        'best_rbf': best_rbf,
        'best_linear': best_linear,
        'scaler': scaler,
        'rbf_params': rbf_grid.best_params_,
        'linear_params': linear_grid.best_params_
    }

def analyze_support_vectors(results, X_train):
    """
    分析支持向量
    """
    print("\n" + "="*50)
    print("支持向量分析")
    print("="*50)
    
    for name, result in results.items():
        classifier = result['classifier']
        
        if hasattr(classifier, 'n_support_'):
            print(f"\n{name}:")
            print(f"支持向量数量: {classifier.n_support_}")
            print(f"总支持向量数: {sum(classifier.n_support_)}")
            
            if hasattr(classifier, 'support_vectors_'):
                print(f"支持向量形状: {classifier.support_vectors_.shape}")
                
                # 计算支持向量的统计信息
                sv_mean = np.mean(classifier.support_vectors_, axis=0)
                sv_std = np.std(classifier.support_vectors_, axis=0)
                print(f"支持向量均值范围: [{sv_mean.min():.4f}, {sv_mean.max():.4f}]")
                print(f"支持向量标准差范围: [{sv_std.min():.4f}, {sv_std.max():.4f}]")

def plot_svm_results(results, y_test):
    """
    绘制SVM结果图表
    """
    try:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 混淆矩阵热力图（使用第一个分类器）
        first_classifier_name = list(results.keys())[0]
        first_result = results[first_classifier_name]
        cm = confusion_matrix(y_test, first_result['y_pred'])
        
        axes[0, 0].set_title(f'Confusion Matrix - {first_classifier_name}')
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
        axes[0, 0].set_xlabel('Predicted Label')
        axes[0, 0].set_ylabel('True Label')
        
        # 2. 准确率比较
        classifier_names = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in classifier_names]
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        bars = axes[0, 1].bar(classifier_names, accuracies, alpha=0.8, color=colors[:len(classifier_names)])
        axes[0, 1].set_xlabel('SVM Classifiers')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('SVM Classifier Accuracy Comparison')
        axes[0, 1].set_ylim(0, 1)
        
        # 在柱状图上添加数值标签
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{acc:.3f}', ha='center', va='bottom')
        
        # 3. 预测vs真实值对比
        for i, (name, result) in enumerate(results.items()):
            if i == 0:  # 只显示第一个分类器的对比
                axes[1, 0].scatter(range(len(y_test)), y_test, alpha=0.6, 
                                 label='True Values', color='blue', s=50)
                axes[1, 0].scatter(range(len(result['y_pred'])), result['y_pred'], alpha=0.6, 
                                 label=f'{name} Predictions', color='red', s=30)
                break
        
        axes[1, 0].set_xlabel('Sample Index')
        axes[1, 0].set_ylabel('Business Cycle Phase')
        axes[1, 0].set_title('Predicted vs True Values')
        axes[1, 0].legend()
        
        # 4. 各类别准确率
        unique_classes = np.unique(y_test)
        class_accuracy = []
        for cls in unique_classes:
            mask = y_test == cls
            if mask.sum() > 0:
                # 使用第一个分类器的结果
                first_classifier = list(results.values())[0]
                acc = (y_test[mask] == first_classifier['y_pred'][mask]).mean()
                class_accuracy.append(acc)
            else:
                class_accuracy.append(0)
        
        axes[1, 1].bar(unique_classes, class_accuracy, alpha=0.8, color='orange')
        axes[1, 1].set_xlabel('Business Cycle Phase')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Accuracy by Class')
        axes[1, 1].set_ylim(0, 1)
        
        plt.tight_layout()
        # plt.savefig('svm_classification_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("图表已保存为 'svm_classification_results.png'")
        
    except Exception as e:
        print(f"绘图失败: {e}")
        print("跳过可视化步骤")

def main():
    """
    主函数
    """
    print("SVM商业周期分类预测")
    print("="*50)
    
    try:
        # 1. 加载和准备数据
        file_path = r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv"
        X, y = load_and_prepare_data(file_path, window=9)
        
        # 2. 训练SVM分类器
        results, X_train, X_test, y_train, y_test = train_svm_classifiers(X, y)
        
        # 3. 评估分类器
        eval_df = evaluate_classifiers(results, X_test, y_test)
        
        # 4. 显示详细评估总结
        display_svm_evaluation_summary(eval_df)
        
        # 5. 超参数调优
        best_models = hyperparameter_tuning(X_train, y_train, X_test, y_test)
        
        # 6. 分析支持向量
        analyze_support_vectors(results, X_train)
        
        # 7. 绘制结果
        plot_svm_results(results, y_test)
        
        # 8. 保存最佳模型
        try:
            import joblib
            # 找到准确率最高的分类器
            best_classifier_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
            best_classifier = results[best_classifier_name]['classifier']
            best_scaler = results[best_classifier_name]['scaler']
            
            joblib.dump(best_classifier, 'best_svm_classifier.pkl')
            joblib.dump(best_scaler, 'svm_classifier_scaler.pkl')
            
            # 保存评估指标
            best_eval = eval_df.loc[eval_df['Accuracy'].idxmax()]
            evaluation_metrics = {
                'accuracy': best_eval['Accuracy'],
                'f1_macro': best_eval['F1-Macro'],
                'f1_weighted': best_eval['F1-Weighted'],
                't1_accuracy': best_eval['T1-Acc'],
                't2_accuracy': best_eval['T2-Acc']
            }
            joblib.dump(evaluation_metrics, 'svm_evaluation_metrics.pkl')
            
            print(f"\n最佳SVM分类器 ({best_classifier_name}) 已保存")
            print("评估指标已保存为 'svm_evaluation_metrics.pkl'")
        except Exception as e:
            print(f"模型保存失败: {e}")
        
        # 9. 输出预测示例
        print("\n预测示例:")
        print("前10个测试样本的预测结果:")
        for i in range(min(10, len(y_test))):
            print(f"样本 {i+1}: 真实值={y_test.iloc[i]}, ", end="")
            for name, result in results.items():
                pred = result['y_pred'][i]
                print(f"{name}={pred}, ", end="")
            print()
            
    except Exception as e:
        print(f"程序运行出错: {e}")
        print("请检查数据文件路径和依赖包是否正确安装")

if __name__ == "__main__":
    main() 