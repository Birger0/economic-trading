import pandas as pd
import numpy as np

# 读取Excel文件
df = pd.read_excel('portfolio_performance_summary.xlsx', index_col=0)

print('=' * 70)
print('性能指标对比表分析')
print('=' * 70)
print('\n完整数据表:')
print(df)
print('\n' + '=' * 70)

# 详细分析
print('\n详细指标分析:')
print('=' * 70)

for idx in df.index:
    print(f'\n【{idx}】')
    print('-' * 70)
    for col in df.columns:
        val = df.loc[idx, col]
        if pd.notna(val) and isinstance(val, (int, float)):
            print(f'  {col:20s}: {val:10.4f} ({val*100:.2f}%)' if 'Return' in idx or 'Ratio' in idx else f'  {col:20s}: {val:10.4f}')
        else:
            print(f'  {col:20s}: {val}')

# 对比分析
print('\n' + '=' * 70)
print('Portfolio vs Benchmark 对比分析')
print('=' * 70)

metrics = df.index.tolist()
for metric in metrics:
    print(f'\n{metric}:')
    portfolio_val = df.loc[metric, 'Portfolio']
    bench1_val = df.loc[metric, 'Benchmark 1']
    bench2_val = df.loc[metric, 'Benchmark 2']
    
    if pd.notna(portfolio_val) and pd.notna(bench1_val):
        diff_pct = ((portfolio_val - bench1_val) / bench1_val * 100) if bench1_val != 0 else 0
        print(f'  Portfolio: {portfolio_val:.4f}')
        print(f'  Benchmark 1: {bench1_val:.4f}')
        print(f'  差异: {diff_pct:+.2f}%', end='')
        if diff_pct > 0:
            print(' (Portfolio更好)')
        elif diff_pct < 0:
            print(' (Benchmark 1更好)')
        else:
            print(' (相同)')
        
        if pd.notna(bench2_val):
            diff_pct2 = ((portfolio_val - bench2_val) / bench2_val * 100) if bench2_val != 0 else 0
            print(f'  Benchmark 2: {bench2_val:.4f}')
            print(f'  差异: {diff_pct2:+.2f}%', end='')
            if diff_pct2 > 0:
                print(' (Portfolio更好)')
            elif diff_pct2 < 0:
                print(' (Benchmark 2更好)')
            else:
                print(' (相同)')
    else:
        print(f'  Portfolio: {portfolio_val}')
        print(f'  Benchmark 1: {bench1_val}')
        if pd.notna(bench2_val):
            print(f'  Benchmark 2: {bench2_val}')

print('\n' + '=' * 70)




