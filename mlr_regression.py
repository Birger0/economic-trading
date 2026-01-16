import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import io
from data.prepare_data import prepare_data

# 修改标准输出的编码为 UTF-8
# sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def load_and_prepare_data(file_path, window=9):
    """
    加载数据并准备用于MLR回归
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

def train_mlr_models(X, y, test_size=0.2, random_state=42):
    """
    训练多种MLR模型
    """
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 定义模型
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0, random_state=random_state),
        'Lasso Regression': Lasso(alpha=0.1, random_state=random_state),
        'Elastic Net': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=random_state)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n训练 {name}...")
        
        # 训练模型
        model.fit(X_train_scaled, y_train)
        
        # 预测
        y_pred = model.predict(X_test_scaled)
        
        # 评估
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'scaler': scaler,
            'y_pred': y_pred,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        print(f"{name} 结果:")
        print(f"  MSE: {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R²: {r2:.4f}")
    
    return results, X_train, X_test, y_train, y_test

def evaluate_models(results, X_test, y_test):
    """
    详细评估模型性能
    """
    print("\n" + "="*60)
    print("详细模型评估结果")
    print("="*60)
    
    # 创建评估结果表格
    eval_results = []
    for name, result in results.items():
        eval_results.append({
            'Model': name,
            'MSE': result['mse'],
            'RMSE': result['rmse'],
            'MAE': result['mae'],
            'R²': result['r2']
        })
    
    eval_df = pd.DataFrame(eval_results)
    print("\n模型性能比较:")
    print(eval_df.to_string(index=False, float_format='%.4f'))
    
    # 交叉验证
    print("\n5折交叉验证结果:")
    for name, result in results.items():
        model = result['model']
        cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring='r2', n_jobs=1)
        print(f"{name}: R² = {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return eval_df

def hyperparameter_tuning(X_train, y_train, X_test, y_test):
    """
    超参数调优
    """
    print("\n" + "="*50)
    print("开始超参数调优...")
    print("="*50)
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Ridge回归超参数调优
    print("Ridge回归超参数调优...")
    ridge_params = {
        'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    
    ridge_grid = GridSearchCV(
        Ridge(random_state=42),
        ridge_params,
        cv=3,
        scoring='r2',
        n_jobs=1,
        verbose=1
    )
    
    ridge_grid.fit(X_train_scaled, y_train)
    print(f"最佳Ridge参数: {ridge_grid.best_params_}")
    print(f"最佳Ridge分数: {ridge_grid.best_score_:.4f}")
    
    # Lasso回归超参数调优
    print("\nLasso回归超参数调优...")
    lasso_params = {
        'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]
    }
    
    lasso_grid = GridSearchCV(
        Lasso(random_state=42),
        lasso_params,
        cv=3,
        scoring='r2',
        n_jobs=1,
        verbose=1
    )
    
    lasso_grid.fit(X_train_scaled, y_train)
    print(f"最佳Lasso参数: {lasso_grid.best_params_}")
    print(f"最佳Lasso分数: {lasso_grid.best_score_:.4f}")
    
    # 使用最佳模型进行预测
    best_ridge = ridge_grid.best_estimator_
    best_lasso = lasso_grid.best_estimator_
    
    y_pred_ridge = best_ridge.predict(X_test_scaled)
    y_pred_lasso = best_lasso.predict(X_test_scaled)
    
    print(f"\n最佳Ridge测试集R²: {r2_score(y_test, y_pred_ridge):.4f}")
    print(f"最佳Lasso测试集R²: {r2_score(y_test, y_pred_lasso):.4f}")
    
    return {
        'best_ridge': best_ridge,
        'best_lasso': best_lasso,
        'scaler': scaler,
        'ridge_params': ridge_grid.best_params_,
        'lasso_params': lasso_grid.best_params_
    }

def analyze_coefficients(results, X_train):
    """
    分析模型系数
    """
    print("\n" + "="*50)
    print("模型系数分析")
    print("="*50)
    
    feature_names = [f'Inflation_{i}' for i in range(9)] + [f'Growth_{i}' for i in range(9)]
    
    for name, result in results.items():
        if hasattr(result['model'], 'coef_'):
            coef = result['model'].coef_
            intercept = result['model'].intercept_
            
            print(f"\n{name} 系数:")
            print(f"截距: {intercept:.4f}")
            
            # 创建系数DataFrame
            coef_df = pd.DataFrame({
                'Feature': feature_names,
                'Coefficient': coef,
                'Abs_Coefficient': np.abs(coef)
            }).sort_values('Abs_Coefficient', ascending=False)
            
            print("前10个最重要的特征:")
            print(coef_df.head(10).to_string(index=False, float_format='%.4f'))

def plot_results(results, y_test):
    """
    绘制结果图表
    """
    try:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 预测vs真实值对比
        colors = ['blue', 'red', 'green', 'orange']
        for i, (name, result) in enumerate(results.items()):
            axes[0, 0].scatter(y_test, result['y_pred'], alpha=0.6, 
                             label=f"{name} (R²={result['r2']:.3f})", color=colors[i])
        
        # 添加对角线
        min_val = min(y_test.min(), min(r['y_pred'].min() for r in results.values()))
        max_val = max(y_test.max(), max(r['y_pred'].max() for r in results.values()))
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
        
        axes[0, 0].set_xlabel('True Values')
        axes[0, 0].set_ylabel('Predicted Values')
        axes[0, 0].set_title('Predicted vs True Values')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 残差图
        for i, (name, result) in enumerate(results.items()):
            residuals = y_test - result['y_pred']
            axes[0, 1].scatter(result['y_pred'], residuals, alpha=0.6, 
                              label=name, color=colors[i])
        
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 1].set_xlabel('Predicted Values')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residual Plot')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 模型性能比较
        model_names = list(results.keys())
        r2_scores = [results[name]['r2'] for name in model_names]
        rmse_scores = [results[name]['rmse'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, r2_scores, width, label='R² Score', alpha=0.8)
        axes[1, 0].set_xlabel('Models')
        axes[1, 0].set_ylabel('R² Score')
        axes[1, 0].set_title('Model Performance Comparison (R²)')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(model_names, rotation=45)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. RMSE比较
        axes[1, 1].bar(x, rmse_scores, label='RMSE', alpha=0.8, color='orange')
        axes[1, 1].set_xlabel('Models')
        axes[1, 1].set_ylabel('RMSE')
        axes[1, 1].set_title('Model Performance Comparison (RMSE)')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(model_names, rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('mlr_regression_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("图表已保存为 'mlr_regression_results.png'")
        
    except Exception as e:
        print(f"绘图失败: {e}")
        print("跳过可视化步骤")

def main():
    """
    主函数
    """
    print("多元线性回归(MLR)商业周期预测")
    print("="*50)
    
    try:
        # 1. 加载和准备数据
        file_path = r"D:\工作\算法复现\codes\data\result_with_business_cycle.csv"
        X, y = load_and_prepare_data(file_path, window=9)
        
        # 2. 训练多种MLR模型
        results, X_train, X_test, y_train, y_test = train_mlr_models(X, y)
        
        # 3. 评估模型
        eval_df = evaluate_models(results, X_test, y_test)
        
        # 4. 超参数调优
        best_models = hyperparameter_tuning(X_train, y_train, X_test, y_test)
        
        # 5. 分析系数
        analyze_coefficients(results, X_train)
        
        # 6. 绘制结果
        plot_results(results, y_test)
        
        # 7. 保存最佳模型
        try:
            import joblib
            joblib.dump(best_models['best_ridge'], 'best_ridge_model.pkl')
            joblib.dump(best_models['best_lasso'], 'best_lasso_model.pkl')
            joblib.dump(best_models['scaler'], 'mlr_scaler.pkl')
            print("\n最佳模型已保存")
        except Exception as e:
            print(f"模型保存失败: {e}")
        
        # 8. 输出预测示例
        print("\n预测示例:")
        print("前10个测试样本的预测结果:")
        for i in range(min(10, len(y_test))):
            print(f"样本 {i+1}: 真实值={y_test.iloc[i]:.2f}, ", end="")
            for name, result in results.items():
                pred = result['y_pred'][i]
                print(f"{name}={pred:.2f}, ", end="")
            print()
            
    except Exception as e:
        print(f"程序运行出错: {e}")
        print("请检查数据文件路径和依赖包是否正确安装")

if __name__ == "__main__":
    main() 