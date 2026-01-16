#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试SP-PRISM指数计算
"""

try:
    from enhanced_sp_prism_indices import build_prism_tracker
    
    print("开始测试SP-PRISM指数计算...")
    print("=" * 80)
    
    # 运行主流程
    result = build_prism_tracker()
    
    print("\n" + "=" * 80)
    print("计算结果摘要:")
    print(f"数据形状: {result.shape}")
    
    if not result.empty:
        print(f"时间范围: {result.index.min()} 到 {result.index.max()}")
        
        # 显示最新的权重和指数值
        latest = result.iloc[-1]
        print(f"\n最新计算结果:")
        print(f"权重 - 股票: {latest['W_EQ']:.4f}, 固收: {latest['W_FI']:.4f}, 商品: {latest['W_CM']:.4f}")
        print(f"乘数 - 股票: {latest['Mult_EQ']:.2f}, 固收: {latest['Mult_FI']:.2f}, 商品: {latest['Mult_CM']:.2f}")
        print(f"指数 - 参考指数: {latest['Ref_Index_Level']:.2f}, 风险控制指数: {latest['RC_Index_Level']:.2f}")
        print(f"风险控制系数: {latest['K_exposure']:.4f}")
        
        # 显示前3行和后3行
        print(f"\n前3行数据:")
        print(result.head(3))
        
        print(f"\n后3行数据:")
        print(result.tail(3))
    
except Exception as e:
    print(f"运行出错: {e}")
    import traceback
    traceback.print_exc() 