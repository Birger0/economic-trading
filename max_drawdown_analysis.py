#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最大回撤分析工具
计算第二列(Inflation_Index)和第三列(Growth_Index)的最大回撤值并进行可视化
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def calculate_max_drawdown(series):
    """
    计算最大回撤值
    
    参数:
    series: pandas.Series, 价格或指数序列
    
    返回:
    tuple: (最大回撤值, 回撤开始日期, 回撤结束日期, 回撤恢复日期)
    """
    # 计算累积收益
    cumulative = (1 + series).cumprod()
    
    # 计算滚动最大值
    rolling_max = cumulative.expanding().max()
    
    # 计算回撤
    drawdown = (cumulative - rolling_max) / rolling_max
    
    # 找到最大回撤
    max_drawdown = drawdown.min()
    max_drawdown_idx = drawdown.idxmin()
    
    # 找到回撤开始点（滚动最大值点）
    peak_idx = rolling_max.idxmax()
    
    # 找到回撤恢复点（回撤后重新达到之前峰值的点）
    recovery_idx = None
    peak_value = rolling_max.loc[peak_idx]
    
    # 从回撤结束点开始向后查找，找到重新达到峰值的点
    after_drawdown = cumulative.loc[max_drawdown_idx:]
    recovery_mask = after_drawdown >= peak_value
    if recovery_mask.any():
        recovery_idx = after_drawdown[recovery_mask].index[0]
    
    return max_drawdown, peak_idx, max_drawdown_idx, recovery_idx

def find_top_drawdowns(series, top_n=3):
    """
    找到前N个最大回撤
    
    参数:
    series: pandas.Series, 价格或指数序列
    top_n: int, 要找到的回撤数量
    
    返回:
    list: 包含前N个最大回撤信息的列表
    """
    # 计算累积收益
    cumulative = (1 + series).cumprod()
    
    # 找到所有局部峰值
    peaks = []
    for i in range(1, len(cumulative) - 1):
        if cumulative.iloc[i] > cumulative.iloc[i-1] and cumulative.iloc[i] > cumulative.iloc[i+1]:
            peaks.append(i)
    
    # 计算每个峰值后的回撤
    drawdowns = []
    for peak_idx in peaks:
        peak_value = cumulative.iloc[peak_idx]
        peak_date = cumulative.index[peak_idx]
        
        # 计算从峰值到序列末尾的回撤
        after_peak = cumulative.iloc[peak_idx:]
        if len(after_peak) > 1:
            min_value = after_peak.min()
            min_idx = after_peak.idxmin()
            drawdown = (min_value - peak_value) / peak_value
            
            # 找到恢复点
            recovery_mask = after_peak >= peak_value
            recovery_idx = None
            if recovery_mask.any():
                recovery_idx = after_peak[recovery_mask].index[0]
            
            drawdowns.append({
                'peak_date': peak_date,
                'peak_value': peak_value,
                'trough_date': min_idx,
                'trough_value': min_value,
                'recovery_date': recovery_idx,
                'drawdown': drawdown
            })
    
    # 按回撤大小排序，取前N个
    drawdowns.sort(key=lambda x: x['drawdown'])
    return drawdowns[:top_n]

def analyze_drawdowns(file_path):
    """
    分析CSV文件中的最大回撤
    
    参数:
    file_path: str, CSV文件路径
    """
    print("=" * 60)
    print("最大回撤分析工具")
    print("=" * 60)
    
    try:
        # 读取数据
        print(f"正在读取文件: {file_path}")
        
        # 尝试不同的编码格式读取文件
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin1', 'cp1252']
        df = None
        
        for encoding in encodings:
            try:
                print(f"尝试使用 {encoding} 编码读取...")
                df = pd.read_excel(file_path, sheet_name="Performance Graph")
                print(f"成功使用 {encoding} 编码读取文件")
                break
            except UnicodeDecodeError:
                print(f"{encoding} 编码失败，尝试下一个...")
                continue
        
        if df is None:
            print("所有编码格式都无法读取文件，请检查文件格式")
            return None
        
        # 转换日期列
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')
        
        print(f"数据加载完成 - 数据形状: {df.shape}")
        print(f"时间范围: {df.index.min()} 到 {df.index.max()}")
        print(f"列名: {list(df.columns)}")
        
        # 检查列数
        if len(df.columns) < 3:
            print("错误：文件列数不足，需要至少3列数据")
            return
        
        # 获取第二列和第三列（索引为1和2）
        col1_name = df.columns[1]  # 第二列
        col2_name = df.columns[2]  # 第三列
        
        print(f"\n分析列: {col1_name} (第二列) 和 {col2_name} (第三列)")
        
        # 计算最大回撤
        print(f"\n=== {col1_name} 最大回撤分析 ===")
        max_dd1, peak1, trough1, recovery1 = calculate_max_drawdown(df[col1_name])
        print(f"最大回撤: {max_dd1:.4f} ({max_dd1*100:.2f}%)")
        print(f"峰值日期: {peak1}")
        print(f"谷底日期: {trough1}")
        print(f"恢复日期: {recovery1 if recovery1 else '未恢复'}")
        
        print(f"\n=== {col2_name} 最大回撤分析 ===")
        max_dd2, peak2, trough2, recovery2 = calculate_max_drawdown(df[col2_name])
        print(f"最大回撤: {max_dd2:.4f} ({max_dd2*100:.2f}%)")
        print(f"峰值日期: {peak2}")
        print(f"谷底日期: {trough2}")
        print(f"恢复日期: {recovery2 if recovery2 else '未恢复'}")
        
        # 找到前三大回撤
        print(f"\n=== {col1_name} 前三大回撤 ===")
        top_drawdowns1 = find_top_drawdowns(df[col1_name], 3)
        for i, dd in enumerate(top_drawdowns1, 1):
            print(f"第{i}大回撤: {dd['drawdown']:.4f} ({dd['drawdown']*100:.2f}%)")
            print(f"  峰值: {dd['peak_date']} ({dd['peak_value']:.4f})")
            print(f"  谷底: {dd['trough_date']} ({dd['trough_value']:.4f})")
            print(f"  恢复: {dd['recovery_date'] if dd['recovery_date'] else '未恢复'}")
        
        print(f"\n=== {col2_name} 前三大回撤 ===")
        top_drawdowns2 = find_top_drawdowns(df[col2_name], 3)
        for i, dd in enumerate(top_drawdowns2, 1):
            print(f"第{i}大回撤: {dd['drawdown']:.4f} ({dd['drawdown']*100:.2f}%)")
            print(f"  峰值: {dd['peak_date']} ({dd['peak_value']:.4f})")
            print(f"  谷底: {dd['trough_date']} ({dd['trough_value']:.4f})")
            print(f"  恢复: {dd['recovery_date'] if dd['recovery_date'] else '未恢复'}")
        
        # 可视化
        visualize_drawdowns(df, col1_name, col2_name, 
                           max_dd1, peak1, trough1, recovery1,
                           max_dd2, peak2, trough2, recovery2,
                           top_drawdowns1, top_drawdowns2)
        
        return df
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def visualize_drawdowns(df, col1_name, col2_name, 
                       max_dd1, peak1, trough1, recovery1,
                       max_dd2, peak2, trough2, recovery2,
                       top_drawdowns1, top_drawdowns2):
    """
    可视化回撤分析结果
    """
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('最大回撤分析可视化', fontsize=16, fontweight='bold')
    
    # 子图1: 第一列数据及其最大回撤
    ax1 = axes[0, 0]
    cumulative1 = (1 + df[col1_name]).cumprod()
    ax1.plot(cumulative1.index, cumulative1.values, label=col1_name, linewidth=2)
    
    # 标记最大回撤点
    ax1.axvline(x=peak1, color='red', linestyle='--', alpha=0.7, label=f'峰值: {peak1.strftime("%Y-%m")}')
    ax1.axvline(x=trough1, color='green', linestyle='--', alpha=0.7, label=f'谷底: {trough1.strftime("%Y-%m")}')
    if recovery1:
        ax1.axvline(x=recovery1, color='blue', linestyle='--', alpha=0.7, label=f'恢复: {recovery1.strftime("%Y-%m")}')
    
    # 标记前三大回撤
    for i, dd in enumerate(top_drawdowns1):
        ax1.axvline(x=dd['peak_date'], color='orange', linestyle=':', alpha=0.5, 
                    label=f'第{i+1}大回撤峰值' if i == 0 else "")
        ax1.axvline(x=dd['trough_date'], color='purple', linestyle=':', alpha=0.5,
                    label=f'第{i+1}大回撤谷底' if i == 0 else "")
    
    ax1.set_title(f'{col1_name} 累积收益与最大回撤')
    ax1.set_ylabel('累积收益')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 第二列数据及其最大回撤
    ax2 = axes[0, 1]
    cumulative2 = (1 + df[col2_name]).cumprod()
    ax2.plot(cumulative2.index, cumulative2.values, label=col2_name, linewidth=2, color='orange')
    
    # 标记最大回撤点
    ax2.axvline(x=peak2, color='red', linestyle='--', alpha=0.7, label=f'峰值: {peak2.strftime("%Y-%m")}')
    ax2.axvline(x=trough2, color='green', linestyle='--', alpha=0.7, label=f'谷底: {trough2.strftime("%Y-%m")}')
    if recovery2:
        ax2.axvline(x=recovery2, color='blue', linestyle='--', alpha=0.7, label=f'恢复: {recovery2.strftime("%Y-%m")}')
    
    # 标记前三大回撤
    for i, dd in enumerate(top_drawdowns2):
        ax2.axvline(x=dd['peak_date'], color='orange', linestyle=':', alpha=0.5,
                    label=f'第{i+1}大回撤峰值' if i == 0 else "")
        ax2.axvline(x=dd['trough_date'], color='purple', linestyle=':', alpha=0.5,
                    label=f'第{i+1}大回撤谷底' if i == 0 else "")
    
    ax2.set_title(f'{col2_name} 累积收益与最大回撤')
    ax2.set_ylabel('累积收益')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # 子图3: 回撤对比柱状图
    ax3 = axes[1, 0]
    categories = [f'{col1_name}\n最大回撤', f'{col2_name}\n最大回撤']
    values = [abs(max_dd1), abs(max_dd2)]
    colors = ['skyblue', 'lightcoral']
    
    bars = ax3.bar(categories, values, color=colors, alpha=0.7)
    ax3.set_title('最大回撤对比')
    ax3.set_ylabel('回撤幅度')
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{value:.4f}\n({value*100:.2f}%)',
                ha='center', va='bottom', fontweight='bold')
    
    ax3.grid(True, alpha=0.3)
    
    # 子图4: 前三大回撤对比
    ax4 = axes[1, 1]
    
    # 准备数据
    dd1_values = [abs(dd['drawdown']) for dd in top_drawdowns1]
    dd2_values = [abs(dd['drawdown']) for dd in top_drawdowns2]
    
    x = np.arange(3)
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, dd1_values, width, label=col1_name, color='skyblue', alpha=0.7)
    bars2 = ax4.bar(x + width/2, dd2_values, width, label=col2_name, color='lightcoral', alpha=0.7)
    
    ax4.set_title('前三大回撤对比')
    ax4.set_xlabel('回撤排名')
    ax4.set_ylabel('回撤幅度')
    ax4.set_xticks(x)
    ax4.set_xticklabels(['第1大', '第2大', '第3大'])
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.show()
    
    # 保存图片
    output_file = 'max_drawdown_analysis.png'
    # plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n图表已保存为: {output_file}")

def main():
    """主函数"""
    # 默认文件路径
    default_file = r"D:\工作\算法复现\codes\data\PerformanceGraphExport.xlsx"
    
    print("最大回撤分析工具")
    print("=" * 60)
    print(f"默认分析文件: {default_file}")
    
    # 分析数据
    result_df = analyze_drawdowns(default_file)
    
    if result_df is not None:
        print("\n" + "=" * 60)
        print("分析完成！")
        
        # 显示数据摘要
        print(f"\n数据摘要:")
        print(f"总行数: {len(result_df)}")
        print(f"时间跨度: {(result_df.index.max() - result_df.index.min()).days} 天")
        
        # 显示基本统计信息
        print(f"\n基本统计信息:")
        print(result_df.describe())
        
    else:
        print("分析失败，请检查文件路径和数据格式。")

if __name__ == "__main__":
    main()
