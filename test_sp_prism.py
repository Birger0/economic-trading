#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SP-PRISM指数测试脚本
用于验证实现的正确性和功能完整性
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def test_data_loading():
    """测试数据加载功能"""
    print("测试数据加载...")
    
    try:
        # 测试加载实际数据
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        
        print("✓ 数据加载成功")
        print(f"  数据形状: {calculator.data.shape}")
        print(f"  列名: {list(calculator.data.columns)}")
        
        return True
        
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return False

def test_returns_calculation():
    """测试收益率计算"""
    print("\n测试收益率计算...")
    
    try:
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        
        returns = calculator.calculate_returns()
        
        print("✓ 收益率计算成功")
        print(f"  收益率形状: {returns.shape}")
        print(f"  收益率范围: {returns.min().min():.4f} 到 {returns.max().max():.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 收益率计算失败: {e}")
        return False

def test_volatility_calculation():
    """测试波动率计算"""
    print("\n测试波动率计算...")
    
    try:
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        
        volatility = calculator.calculate_volatility()
        
        print("✓ 波动率计算成功")
        print(f"  波动率形状: {volatility.shape}")
        print(f"  平均波动率: {volatility.mean().mean():.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 波动率计算失败: {e}")
        return False

def test_weight_calculation():
    """测试权重计算"""
    print("\n测试权重计算...")
    
    try:
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        
        # 测试方法1
        weights1 = calculator.calculate_weights_method1()
        print("✓ 方法1权重计算成功")
        
        # 测试方法2
        weights2 = calculator.calculate_weights_method2()
        print("✓ 方法2权重计算成功")
        
        # 测试方法3
        weights3 = calculator.calculate_weights_method3()
        print("✓ 方法3权重计算成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 权重计算失败: {e}")
        return False

def test_index_building():
    """测试指数构建"""
    print("\n测试指数构建...")
    
    try:
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        
        # 构建指数
        index_values = calculator.build_index(weight_method='method2')
        
        print("✓ 指数构建成功")
        print(f"  指数形状: {index_values.shape}")
        print(f"  起始值: {index_values.iloc[0]:.2f}")
        print(f"  结束值: {index_values.iloc[-1]:.2f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 指数构建失败: {e}")
        return False

def test_metrics_calculation():
    """测试指标计算"""
    print("\n测试指标计算...")
    
    try:
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        calculator.build_index(weight_method='method2')
        
        metrics = calculator.calculate_metrics()
        
        print("✓ 指标计算成功")
        print("  计算出的指标:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"    {key}: {value:.4f}")
            else:
                print(f"    {key}: {value}")
        
        return True
        
    except Exception as e:
        print(f"✗ 指标计算失败: {e}")
        return False

def test_correlation_analysis():
    """测试相关性分析"""
    print("\n测试相关性分析...")
    
    try:
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        
        correlations = calculator.calculate_correlation()
        
        print("✓ 相关性分析成功")
        print(f"  相关性数据形状: {correlations.shape}")
        print(f"  相关性范围: {correlations.min():.4f} 到 {correlations.max():.4f}")
        print(f"  平均相关性: {correlations.mean():.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 相关性分析失败: {e}")
        return False

def test_export_functionality():
    """测试导出功能"""
    print("\n测试导出功能...")
    
    try:
        from economic_sp_prism_demo import EconomicSPPrismIndex
        
        calculator = EconomicSPPrismIndex()
        calculator.load_data('data/result.csv')
        calculator.build_index(weight_method='method2')
        
        # 测试导出
        calculator.export_results('test_results.csv')
        
        print("✓ 导出功能测试成功")
        print("  结果文件已生成")
        
        return True
        
    except Exception as e:
        print(f"✗ 导出功能测试失败: {e}")
        return False

def run_all_tests():
    """运行所有测试"""
    print("SP-PRISM指数实现测试")
    print("=" * 50)
    
    tests = [
        test_data_loading,
        test_returns_calculation,
        test_volatility_calculation,
        test_weight_calculation,
        test_index_building,
        test_metrics_calculation,
        test_correlation_analysis,
        test_export_functionality
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ 测试异常: {e}")
    
    print("\n" + "=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！SP-PRISM指数实现正常。")
    else:
        print("⚠️  部分测试失败，请检查实现。")
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1) 