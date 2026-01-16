# 再平衡策略用BT框架的逻辑
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SP-PRISM指数真实交易模拟
模拟真实投资过程，包括买卖决策、现金管理、杠杆操作等
"""

import backtrader as bt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings

from pandas.core import series
warnings.filterwarnings('ignore')

XLSX_PATH = r"D:\工作\算法复现\数据\S&P PRISM ETF Tracker Index data2.xlsx"

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DailyPortfolioReturn(bt.Analyzer):
    """
    每日投资组合收益率分析器
    R_t = V_t / V_{t-1} - 1
    其中 V_t = broker.getvalue()
    """

    def start(self):
        # 用于保存结果
        self.rets = []     # 每日收益率
        self.values = []   # 每日组合总价值
        self.dates = []    # 对应日期
        self.last_value = None

    def next(self):
        # 取当前组合总价值（含现金 + 持仓）
        current_value = self.strategy.broker.getvalue()
        current_date = self.strategy.datas[0].datetime.date(0)

        # 计算当日收益率
        if self.last_value is None or self.last_value <= 0:
            # 第一日（或无有效前值）收益率记为 0
            ret = 0.0
        else:
            ret = (current_value / self.last_value) - 1.0

        # 更新“上一日”基准
        self.last_value = current_value

        # 记录历史
        self.values.append(current_value)
        self.rets.append(ret)
        self.dates.append(current_date)

    def get_analysis(self):
        """
        返回一个字典，方便外部统一取数据使用：
        result['dates']    -> [date1, date2, ...]
        result['values']   -> [V1, V2, ...]
        result['returns']  -> [R1, R2, ...]
        """
        return {
            'dates': self.dates,
            'values': self.values,
            'returns': self.rets,
        }

class RealisticSPPrismStrategy(bt.Strategy):
    """
    真实交易SP-PRISM策略
    模拟真实投资过程
    """
    
    params = (
        ('dma_period', 200),      # 200日移动平均
        ('vol_window', 90),       # 波动率计算窗口
        ('rank_window', 200),     # 排名计算窗口
        ('smooth_factor', 0.95),  # 平滑因子
        ('target_vol', 0.15),     # 目标波动率
        ('base_level', 1000.0),   # 基准水平
        ('risk_control', True),   # 是否启用风险控制
        ('rebalance_freq', 1),    # 再平衡频率（天）- 1=每天, 5=每周, 10=每10天
        ('leverage_rate', 0.0),   # 杠杆利率（0表示无利息）
        ('max_leverage', 2.5),    # 最大杠杆倍数
        ('transaction_cost', 0.001), # 交易成本
        ('weight_smooth_factor', 0.95),  # 权重平滑因子（平衡敏感度和稳定性）
        ('ref_weight_lag_days', 0),     # 参考指数权重滞后天数，默认用 t-2
        ('breaker_lag_days', 0),      # 断路器使用的乘数滞后天数，0=当天，2=t-2
    )
    
    def __init__(self):
        """初始化策略"""
        # 数据引用
        self.equity = self.datas[0]      # 股票ETF
        self.fixed_income = self.datas[1] # 债券ETF
        self.commodity = self.datas[2]    # 商品ETF
        self.tbill = self.datas[3]        # 3个月国库券收益率
        self.ust10y = self.datas[4]       # 10年期国债收益率
        self.corp_yield = self.datas[5]   # 公司债收益率
        self.spx_pe = self.datas[6]       # 标普500前瞻PE
        
        # 技术指标
        self.dma_eq = bt.indicators.SMA(self.equity.close, period=self.p.dma_period)
        self.dma_fi = bt.indicators.SMA(self.fixed_income.close, period=self.p.dma_period)
        self.dma_cm = bt.indicators.SMA(self.commodity.close, period=self.p.dma_period)
        
        # 波动率指标 - 使用价格的对数收益率来计算波动率
        self.returns_eq = bt.indicators.PctChange(self.equity.close, period=1)
        self.returns_fi = bt.indicators.PctChange(self.fixed_income.close, period=1)
        self.returns_cm = bt.indicators.PctChange(self.commodity.close, period=1)
        
        self.vol_eq = bt.indicators.StdDev(self.returns_eq, period=self.p.vol_window) * np.sqrt(252)
        self.vol_fi = bt.indicators.StdDev(self.returns_fi, period=self.p.vol_window) * np.sqrt(252)
        self.vol_cm = bt.indicators.StdDev(self.returns_cm, period=self.p.vol_window) * np.sqrt(252)
        
        # 交易状态变量
        self.position_indicators = {'EQ': 0, 'FI': 0, 'CM': 0}
        self.target_weights = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
        self.current_weights = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
        # 修正：乘数初始化为空字典，首次计算时使用InitMult初始化（与Enhanced一致）
        self.multipliers = {}
        self.multipliers_initialized = False  # 标记是否已初始化
        # 原始乘数（未平滑），用于断路器判定
        self.init_multipliers = {'EQ': 1.0, 'FI': 1.0, 'CM': 1.0}
        
        # 持仓跟踪（股数）
        self.asset_positions = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
        self.position_values = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
        self.prev_asset_positions = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}  # 上一次的持仓数量
        
        # 仓位指示器状态跟踪
        self.up_counts = {'EQ': 0, 'FI': 0, 'CM': 0}
        self.down_counts = {'EQ': 0, 'FI': 0, 'CM': 0}
        self.prev_trends = {'EQ': None, 'FI': None, 'CM': None}
        
        # 排名历史（用于5日平均）
        self.ranking_history = {'EQ': [], 'FI': [], 'CM': [], 'CASH': []}
        
        # 参考指数相关
        self.reference_index_level = self.p.base_level
        self.risk_control_index_level = self.p.base_level
        self.excess_returns = []
        self.rc_returns = []
        self.gross_returns = []
        self.krb_history = []  # Krb系数历史
        self.ref_return_history = []  # 参考指数收益率历史
        self.krb_exposure = 1.0  # 当前Krb系数
        
        # 现金和杠杆管理
        self.cash = 1000000.0  # 初始现金100万
        self.leverage = 0.0    # 当前杠杆
        self.borrowed_amount = 0.0  # 借入金额
        self.leverage_cost = 0.0    # 杠杆成本
        self.target_leverage_needed = 1.0  # 目标杠杆倍数
        self.krb_next = 1.0  # 初始化下一个Krb值
        
        # 历史数据存储
        self.returns_history = []
        self.portfolio_value_history = []
        self.cash_history = []
        self.leverage_history = []
        self.weight_history = []
        self.trade_history = []
        self.volatility_history = []  # 波动率历史
        self.realized_volatility_history = []  # 实现波动率历史
        self.date_history = []  # 日期历史
        # 组合价值缓存（用于使用 broker 接口计算收益）
        self.last_portfolio_value = None
        
        # 新增：参考指数历史
        self.reference_index_history = []  # 参考指数水平历史
        self.ref_gross_ret_history = []  # 参考指数总收益历史
        self.ref_excess_ret_history = []  # 参考指数超额收益历史
        
        # 断路器相关历史
        self.breaker_history = []  # 断路器激活历史
        self.breaker_excess_ret_history = []  # 断路器处理前的超额收益历史
        self.breaker_cash_weight_history = []  # 断路器处理前的现金权重历史
        
        # 权重变化详细记录
        self.weight_change_history = []  # 权重变化历史记录
        
        # 计数器
        self.day_count = 0
        self.last_rebalance_day = 0
                       
        # 交易记录
        self.trades = []

        self.vol_history_step6 = []

        # ===== 再平衡状态机：保证 “先卖 → 借钱 → 再买” =====
        self.rebalance_stage = None          # None / 'SELL' / 'BUY'
        self.rebalance_targets = None        # {'EQ': x, 'FI': y, 'CM': z} 目标percent
        self.rebalance_orders = []           # 当前阶段挂单
        self.rebalancing = False             # 是否处于调仓中
        self.pending_orders = []             # 调仓过程中挂出的订单列表

        self.plot_dates = []
        self.plot_eq_weight = []
        self.plot_fi_weight = []
        self.plot_cm_weight = []
        self.plot_cash_weight = []
        self.plot_krb = []

    def _rebalance_submit_sells(self):
        """阶段1：只下“卖出/减仓”单（target < current）。"""
        self.rebalance_orders = []
        self.calculate_current_weights()  # 用 broker 更新 current_weights（你文件里已有）:contentReference[oaicite:2]{index=2}

        targets = self.rebalance_targets
        if targets is None:
            self.log("[REBAL][SELL] rebalance_targets is None，跳过调仓")
            self.rebalance_stage = None
            self.rebalance_orders = []
            return
        mapping = {'EQ': self.equity, 'FI': self.fixed_income, 'CM': self.commodity}

        for tag, data in mapping.items():
            cur = float(self.current_weights.get(tag, 0.0))
            tgt = float(targets.get(tag, 0.0))
            if tgt < cur - 1e-8:
                o = self.order_target_percent(data=data, target=tgt)
                if o is not None:
                    self.rebalance_orders.append(o)

        self.rebalance_stage = 'SELL'

    def _rebalance_borrow_and_submit_buys(self):
        """
        阶段2：卖出完成后，先评估是否需要借钱，再只下“买入/加仓”单（target > current）。
        """
        self.calculate_current_weights()
        targets = self.rebalance_targets
        if targets is None:
            self.log("[REBAL][BUY] rebalance_targets is None，无法生成买单，结束调仓")
            self.rebalance_orders = []
            self.rebalance_stage = 'BUY'
            return
        mapping = {'EQ': self.equity, 'FI': self.fixed_income, 'CM': self.commodity}

        # Krb<1 时不允许新增杠杆（与 v2 逻辑一致）
        if float(getattr(self, 'krb_exposure', 1.0)) < 1.0:
            self.log(f"[REBAL][BORROW] skip (Krb={self.krb_exposure:.2%} < 100%)")
            allow_borrow = False
        else:
            allow_borrow = True

        # --- (A) 估算买入所需现金（粗略即可；成交价/滑点会有误差，但方向对） ---
        port_value = float(self.broker.getvalue())
        cash_now = float(self.broker.getcash())

        # 只统计需要“增仓”的部分
        required_cash = 0.0
        planned_sell_proceeds = 0.0
        for tag, data in mapping.items():
            cur = float(self.current_weights.get(tag, 0.0))
            tgt = float(targets.get(tag, 0.0))
            if tgt > cur + 1e-8:
                delta_value = (tgt - cur) * port_value
                required_cash += max(0.0, delta_value)
            elif cur > tgt + 1e-8:
                planned_sell_proceeds += (cur - tgt) * port_value

        # --- (B) 必要时借钱：用 broker.add_cash 注入保证金，并同步 borrowed_amount ---
        # 最大可借：用你文件里已有 calc_max_borrow()（已经写好）:contentReference[oaicite:3]{index=3}
        effective_cash = cash_now + planned_sell_proceeds
        need = max(0.0, required_cash - effective_cash)
        if allow_borrow and need > 0:
            max_borrow = float(self.calc_max_borrow())
            borrow = min(need, max_borrow)
            if borrow > 0:
                try:
                    self.broker.add_cash(borrow)
                    self.borrowed_amount += borrow
                except Exception:
                    pass
                self.log(f"再平衡借款: +{borrow:.2f}, borrowed_amount={self.borrowed_amount:.2f}")

        # --- (C) 再下买入单（只做 target > current 的） ---
        self.rebalance_orders = []
        for tag, data in mapping.items():
            cur = float(self.current_weights.get(tag, 0.0))
            tgt = float(targets.get(tag, 0.0))
            if tgt > cur + 1e-8:
                o = self.order_target_percent(data=data, target=tgt)
                if o is not None:
                    self.rebalance_orders.append(o)

        self.rebalance_stage = 'BUY'


    def log(self, txt, dt=None):
        """日志函数"""
        dt = dt or self.datas[0].datetime.date(0)
        print(f'{dt.isoformat()}: {txt}')

    def get_lagged_init_multipliers(self, lag_days: int):
        """
        获取滞后的原始乘数（init_multipliers），用于断路器判定。
        约定：lag_days = 0 -> 今天，1 -> 昨天，2 -> 前天 (t-2)，
        索引规则与 calculate_risk_control 中 vol_history_step6 一致。
        """
        # 如果没有历史记录，就用当前的
        if (not hasattr(self, 'weight_change_history') or
                len(self.weight_change_history) == 0):
            return self.init_multipliers

        # 需要的历史位置：-1 是今天，-2 是昨天，-3 是前天
        idx_from_end = lag_days + 1  # 0 -> -1, 1 -> -2, 2 -> -3 ...

        if idx_from_end > len(self.weight_change_history):
            # 历史不够长时，用最早一条（也可以选择直接用当前）
            record = self.weight_change_history[0]
        else:
            record = self.weight_change_history[-idx_from_end]

        return record.get('init_multipliers', self.init_multipliers)
    
    def calculate_position_indicator(self, price, dma, asset):
        """计算仓位指示器 - 完整的连续计数逻辑"""
        if len(price) < 2 or len(dma) < 1:
            return 0
            
        # 当前趋势信号
        current_trend = 1 if price[0] > dma[0] else 0
        
        # 更新连续计数
        if self.prev_trends[asset] is None:
            # 首次初始化
            self.prev_trends[asset] = current_trend
            if current_trend == 1:
                self.up_counts[asset] = 1
                self.down_counts[asset] = 0
            else:
                self.up_counts[asset] = 0
                self.down_counts[asset] = 1
        else:
            # 根据趋势变化更新计数
            if current_trend == 1:
                if self.prev_trends[asset] == 1:
                    # 继续上涨
                    self.up_counts[asset] += 1
                else:
                    # 从下跌转为上涨
                    self.up_counts[asset] = 1
                    self.down_counts[asset] = 0
            else:
                if self.prev_trends[asset] == 0:
                    # 继续下跌
                    self.down_counts[asset] += 1
                else:
                    # 从上涨转为下跌
                    self.down_counts[asset] = 1
                    self.up_counts[asset] = 0
        
        # 更新趋势记录
        self.prev_trends[asset] = current_trend
        
        # 计算仓位指示器
        if self.up_counts[asset] > 4:
            return 1
        elif self.down_counts[asset] > 4:
            return 0
        else:
            # 保持前一个状态
            return self.position_indicators[asset]
    
    def calculate_200d_returns(self):
        """计算200日累积收益"""
        if len(self.equity) < self.p.rank_window:
            return None
            
        ret_eq = (self.equity.close[0] / self.equity.close[-self.p.rank_window]) - 1
        ret_fi = (self.fixed_income.close[0] / self.fixed_income.close[-self.p.rank_window]) - 1
        ret_cm = (self.commodity.close[0] / self.commodity.close[-self.p.rank_window]) - 1
        
        # 现金收益（年化收益率除以252）
        tbill_rate = self.tbill.close[0] / 100 if self.tbill.close[0] > 0 else 0.02
        ret_cash = ((1 + tbill_rate) ** (self.p.rank_window / 252)) - 1
        
        return {'EQ': ret_eq, 'FI': ret_fi, 'CM': ret_cm, 'CASH': ret_cash}
    
    def calculate_rankings(self, returns):
        """计算排名并维护历史记录"""
        if returns is None:
            return None
            
        # 创建排名字典
        rank_dict = {k: v for k, v in returns.items()}
        sorted_returns = sorted(rank_dict.items(), key=lambda x: x[1], reverse=True)
        
        rankings = {}
        for i, (asset, _) in enumerate(sorted_returns):
            rankings[asset] = i + 1
        
        # 更新排名历史（保持最近5日）
        for asset in ['EQ', 'FI', 'CM', 'CASH']:
            if asset in rankings:
                self.ranking_history[asset].append(rankings[asset])
                if len(self.ranking_history[asset]) > 5:
                    self.ranking_history[asset].pop(0)
            
        return rankings
    
    def get_avg_ranking(self, asset, days=5):
        """获取指定天数的平均排名"""
        if len(self.ranking_history[asset]) < days:
            # 如果历史不足，返回当前排名或默认值
            return self.ranking_history[asset][-1] if self.ranking_history[asset] else 4
        
        return sum(self.ranking_history[asset][-days:]) / days
    
    def calculate_multipliers(self, rankings):
        """
        计算波动率乘数 - 修正为严格符合 PDF Step 3
        """
        if rankings is None:
            return {'EQ': 1.0, 'FI': 1.0, 'CM': 1.0}
        
        # 获取当前市场数据
        ust10y_rate = self.ust10y.close[0] / 100 if self.ust10y.close[0] > 0 else 0.04
        tbill_rate = self.tbill.close[0] / 100 if self.tbill.close[0] > 0 else 0.02
        corp_rate = self.corp_yield.close[0] / 100 if self.corp_yield.close[0] > 0 else 0.05
        pe_ratio = self.spx_pe.close[0] if self.spx_pe.close[0] > 0 else 20
        
        # === Step 3A: 收益率曲线乘数 ===
        # 逻辑：滞后120天的60日平均利差
        # 公式索引：t-119-i for i=1 to 60. 即 t-120 到 t-179 (包含端点)
        yield_curve_mult = 1.0
        
        # 我们需要向前回溯至少180天的数据
        if len(self.ust10y) >= 180:
            # 提取 t-179 到 t-120 的数据 (注意Python切片是前闭后开)
            # 这里的索引是负数，-1代表昨天，-120代表120天前
            # 切片范围 [-180 : -120] 刚好是60个数据点，覆盖 t-179...t-120
            past_ust10y = np.array(self.ust10y.close.get(ago=120, size=60))
            past_tbill = np.array(self.tbill.close.get(ago=120, size=60))
            
            # 计算利差
            spreads = (past_ust10y - past_tbill) / 100.0
            
            # 计算平均值
            avg_spread = np.mean(spreads)
            
            # 判定：如果平均值 > 0 则为 1，否则为 5 (PDF Step 3A)
            # 注意PDF写的是: if sum(...) > 0 then 1 else 5. sum>0 等价于 mean>0
            yield_curve_mult = 1.0 if avg_spread > 0 else 5.0
        
        # === Step 3B: 债券趋势指标 ===
        # 10年期 - 3月期
        current_spread = ust10y_rate - tbill_rate
        # 这里的 Position Indicator 需要是 0 或 1
        pos_fi = self.position_indicators['FI']
        
        # Logic: if Pos=1 -> 1; if Pos=0 and Spread<0 -> 10; else 1.
        # PDF Step 3B table logic merged:
        if pos_fi == 1:
            bond_trend_mult = 1.0
        elif pos_fi == 0 and current_spread < 0:
            bond_trend_mult = 10.0
        else:
            bond_trend_mult = 1.0 # "Otherwise" case in 3B

        # === Step 3C & 3D: 辅助指标 ===
        # 10Y vs Earnings Yield (1/PE)
        earnings_yield = 1.0 / pe_ratio
        # 逻辑: 10Y > EY (Scenario 2 condition)
        is_10y_gt_ey = ust10y_rate > earnings_yield
        
        # 公司债估值 (Step 3D)
        # Signal 1: 10Y - Corp < 1.5% -> 10 else 0 (注意公式是 Abs(Rate - Corp) 吗? PDF写的是 Rate - CorpRate，通常CorpRate更高，所以结果是负数？)
        # PDF原文: "10 Year Rate - Corporate Rate < 1.5%"
        # 实际上 Corporate Yield 通常 > 10Y Treasury，所以 (10Y - Corp) 通常是负数，肯定 < 1.5%。
        # 这里通常指的是 Credit Spread (Corp - 10Y) < 1.5% 或者 10Y - Corp (负数) < 1.5% 恒成立?
        # 结合上下文，这里指的是 "Credit Spread过窄" (即估值过高)。
        # 如果原文是 literal 的 "10Y - Corp < 1.5%"，那几乎总是触发。
        # 但标准解释通常是 Spread < 150bps。让我们假设公式为 Corp - 10Y < 1.5%。
        # 或者严格按PDF写: (10Y - Corp) < 1.5%. 举例: 4% - 5% = -1% < 1.5% (True). 
        # 如果这样，Signal1 总是 10。这不太对。
        # 让我们看截图公式: "Signal1 = 10 if (10 Year Rate - Corporate Rate) < 1.5%".
        # 截图Step 3D上方有一行：10Y_t = 10 - Year Yield.
        # 如果 Corp Rate 是 Yield，那差值确实是负的。
        # **为了回测合理性，这里通常指 Spread (Corp - 10Y) < 1.5% 也就是 10Y - Corp > -1.5%**
        # 但如果不加推断，严格按代码: (10Y - Corp) < 0.015. 
        # 让我们按字面意思写，但在注释里标记风险。
        
        val_diff = ust10y_rate - corp_rate
        signal1 = 10.0 if val_diff < 0.015 else 0.0 # 字面意思
        
        signal2 = 10.0 if ust10y_rate < 0.02 else 0.0
        corp_bond_val = max(1.0, float(signal1 + signal2))

        # === Step 3E: 计算初始乘数 (Initial Mult) ===
        
        # 获取平均排名
        avg_rank_eq = self.get_avg_ranking('EQ', 5)
        avg_rank_fi = self.get_avg_ranking('FI', 5)
        pos_eq = self.position_indicators['EQ']

        # --- 股票初始乘数 (依据 Step 3E 表格) ---
        init_mult_eq = 1.0
        
        # 优先级逻辑判定：
        if yield_curve_mult != 1.0: 
            # Scenario 5: Yield Curve <> 1 -> Yield Curve Multiplier (即 5)
            init_mult_eq = yield_curve_mult
        elif avg_rank_eq == 4:
            # Scenario 1: AvgRank = 4 -> 5
            init_mult_eq = 5.0
        elif is_10y_gt_ey:
            # Scenario 2: AvgRank <> 4, 10Y > EY -> 5
            init_mult_eq = 5.0
        else:
            # 此时: YieldCurve=1, Rank<>4, 10Y <= EY
            if pos_eq == 1:
                # Scenario 3: Position=1 -> 1
                init_mult_eq = 1.0
            else:
                # Scenario 4: Position<>1 (即0) -> 5
                init_mult_eq = 5.0

        # --- 固收初始乘数 (依据 Step 3E 表格) ---
        init_mult_fi = 1.0
        
        if avg_rank_fi == 4:
            # Scenario 1: Rank 4 -> 10
            init_mult_fi = 10.0
        elif bond_trend_mult != 1:
            # Scenario 5: Bond Trend <> 1 (即10) -> 10
            # 注意: 表格里Scenario 5写的是 Bond Trend <> 1, Result 10.
            init_mult_fi = 10.0
        else:
            # 此时: Rank<>4, BondTrend=1
            # 结果取决于 Corp Bond Valuation (Scenario 2,3,4)
            # Result = Valuation Indicator (1, 10, or 20)
            init_mult_fi = corp_bond_val

        # --- 商品初始乘数 ---
        # PDF Note: "for commodities, InitialMult(t) = 1 if Trend Indicator == 1 and Rank == 1, 0 otherwise"
        current_rank_cm = rankings.get('CM', 4)
        pos_cm = self.position_indicators['CM']
        
        init_mult_cm = 1.0 if (pos_cm == 1 and current_rank_cm == 1) else 0.0
        
        # CM诊断输出（每50天或初始乘数为1时）
        # if self.day_count % 50 == 0 or init_mult_cm == 1.0:
        #     smooth_cm = self.multipliers.get('CM', 0.0) if self.multipliers_initialized else 'N/A'
        #     self.log(f"[CM诊断] Rank={current_rank_cm}, PI={pos_cm}, InitMult={init_mult_cm:.1f}, SmoothMult={smooth_cm if smooth_cm == 'N/A' else f'{smooth_cm:.4f}'}")
        
        return {'EQ': init_mult_eq, 'FI': init_mult_fi, 'CM': init_mult_cm}
    
    def smooth_multipliers(self, new_multipliers):
        """
        平滑乘数（与Enhanced版本对齐）
        首次调用时直接使用InitMult初始化（不从1.0开始）
        后续调用才进行平滑
        """
        if not self.multipliers_initialized:
            # 首次初始化：直接使用初始乘数（与Enhanced一致）
            self.multipliers = new_multipliers.copy()
            self.multipliers_initialized = True
            
            # 诊断输出
            # if self.day_count <= 5:
            #     self.log(f"[乘数初始化] EQ={self.multipliers['EQ']:.2f}, FI={self.multipliers['FI']:.2f}, CM={self.multipliers['CM']:.2f}")
        else:
            # 后续：平滑更新
            for asset in ['EQ', 'FI', 'CM']:
                old_val = self.multipliers.get(asset, new_multipliers[asset])
                self.multipliers[asset] = (self.p.smooth_factor * self.multipliers[asset] + 
                                         (1 - self.p.smooth_factor) * new_multipliers[asset])
                
                # CM诊断输出（每50天）
                # if asset == 'CM' and self.day_count % 50 == 0:
                #     self.log(f"[CM平滑] 旧值={old_val:.4f}, InitMult={new_multipliers[asset]:.2f}, 平滑后={self.multipliers[asset]:.4f}")
    
    
    def calculate_target_weights(self):
        """计算目标权重 - 完全符合enhanced文件步骤4的逆波动率权重计算"""
        # 获取各资产的实际波动率
        realized_vols = self.calculate_asset_realized_volatilities()
        
        # 使用实际波动率进行缩放 (只对股票和债券)
        scaled_vol_eq = realized_vols['EQ'] * self.multipliers['EQ']
        scaled_vol_fi = realized_vols['FI'] * self.multipliers['FI']
        vol_cm = realized_vols['CM']  # 商品不缩放波动率
        
        # 逆波动率权重 (使用实际波动率)
        inv_eq = self.p.target_vol / scaled_vol_eq if scaled_vol_eq > 0 else 0
        inv_fi = self.p.target_vol / scaled_vol_fi if scaled_vol_fi > 0 else 0
        # 商品：逆权重直接乘以商品乘数，而不是先缩放波动率
        inv_cm = (self.p.target_vol / vol_cm) * self.multipliers['CM'] if vol_cm > 0 else 0
        
        # 计算归一化权重
        total_inv = inv_eq + inv_fi + inv_cm
        
        if total_inv > 0:
            # 计算目标权重 - 完全符合enhanced文件步骤4
            self.target_weights = {
                'EQ': (inv_eq / total_inv),
                'FI': (inv_fi / total_inv),
                'CM': (inv_cm / total_inv)
            }
        else:
            self.target_weights = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
        
        # 记录权重变化详情
        weight_change_record = {
            'date': self.datas[0].datetime.date(0) if len(self.datas) > 0 else None,
            'day_count': self.day_count,
            'realized_vols': realized_vols.copy(),
            'multipliers': self.multipliers.copy(),
            'init_multipliers': self.init_multipliers.copy() if hasattr(self, 'init_multipliers') else {'EQ': 1.0, 'FI': 1.0, 'CM': 1.0},
            'scaled_vols': {'EQ': scaled_vol_eq, 'FI': scaled_vol_fi, 'CM': vol_cm},
            'inverse_weights': {'EQ': inv_eq, 'FI': inv_fi, 'CM': inv_cm},
            'total_inverse': total_inv,
            'target_weights': self.target_weights.copy(),
            'current_weights': self.current_weights.copy() if hasattr(self, 'current_weights') else {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
        }
        self.weight_change_history.append(weight_change_record)
        
        # 调试输出
        if self.day_count % 100 == 0:  # 每100天输出一次
            self.log(f"权重计算详情 (完全符合enhanced文件步骤4):")
            self.log(f"  实际波动率: EQ={realized_vols['EQ']:.4f}, FI={realized_vols['FI']:.4f}, CM={realized_vols['CM']:.4f}")
            self.log(f"  乘数: EQ={self.multipliers['EQ']:.2f}, FI={self.multipliers['FI']:.2f}, CM={self.multipliers['CM']:.2f}")
            self.log(f"  缩放波动率: EQ={scaled_vol_eq:.4f}, FI={scaled_vol_fi:.4f}")
            self.log(f"  逆权重: EQ={inv_eq:.4f}, FI={inv_fi:.4f}, CM={inv_cm:.4f}")
            self.log(f"  逆权重总和: {total_inv:.4f}")
            self.log(f"  目标权重: EQ={self.target_weights['EQ']:.4f}, FI={self.target_weights['FI']:.4f}, CM={self.target_weights['CM']:.4f}")
            total_weight = self.target_weights['EQ'] + self.target_weights['FI'] + self.target_weights['CM']
            self.log(f"  总权重: {total_weight:.4f} (现金权重: {1-total_weight:.4f})")
    
    def get_portfolio_value(self, prices):
        total_value = 0.0
        for asset in ['EQ', 'FI', 'CM']:
            total_value += self.asset_positions[asset] * prices[asset]
        return total_value

    def calculate_current_volatility(self):
        """计算当前投资组合波动率 - 改进版本"""
        # 获取各资产的实际波动率
        realized_vols = self.calculate_asset_realized_volatilities()
        
        # 获取当前权重
        current_weights = self.current_weights
        
        # 计算现金权重
        cash_weight = 1.0 - (current_weights['EQ'] + current_weights['FI'] + current_weights['CM'])
        cash_weight = max(0.0, cash_weight)  # 确保非负
        
        # 现金的波动率（假设为0）
        cash_vol = 0.0
        
        # 计算投资组合波动率（考虑现金权重）
        # 使用简化的相关性假设：股票-债券相关性0.3，其他为0
        portfolio_vol_squared = (
            (current_weights['EQ'] * realized_vols['EQ']) ** 2 +
            (current_weights['FI'] * realized_vols['FI']) ** 2 +
            (current_weights['CM'] * realized_vols['CM']) ** 2 
        )
        
        # 计算投资资产的波动率（不考虑现金稀释）
        investment_weight = current_weights['EQ'] + current_weights['FI'] + current_weights['CM']
        if investment_weight > 0:
            # 归一化投资权重
            norm_eq_weight = current_weights['EQ'] / investment_weight
            norm_fi_weight = current_weights['FI'] / investment_weight
            norm_cm_weight = current_weights['CM'] / investment_weight
            
            # 投资资产组合的波动率
            investment_vol_squared = (
                (norm_eq_weight * realized_vols['EQ']) ** 2 +
                (norm_fi_weight * realized_vols['FI']) ** 2 +
                (norm_cm_weight * realized_vols['CM']) ** 2 
            )
            investment_vol = np.sqrt(investment_vol_squared)
        else:
            investment_vol = 0.0
        
        portfolio_vol = np.sqrt(portfolio_vol_squared)
        
        # 调试输出
        if self.day_count % 100 == 0:
            self.log(f"投资组合波动率计算:")
            self.log(f"  权重: EQ={current_weights['EQ']:.3f}, FI={current_weights['FI']:.3f}, CM={current_weights['CM']:.3f}, 现金={cash_weight:.3f}")
            self.log(f"  资产波动率: EQ={realized_vols['EQ']:.3f}, FI={realized_vols['FI']:.3f}, CM={realized_vols['CM']:.3f}")
            self.log(f"  投资组合波动率(含现金): {portfolio_vol:.3f}")
            self.log(f"  投资资产波动率(不含现金): {investment_vol:.3f}")
            self.log(f"  目标波动率: {self.p.target_vol:.3f}")
            self.log(f"  现金稀释效应: {portfolio_vol/investment_vol:.3f} (投资权重: {investment_weight:.3f})")
        
        return investment_vol
    
    def calculate_realized_volatility_enhanced(self):
        """
        按Enhanced版本的EWMA逻辑计算波动率
        递归更新方式，而非批量加权
        """
        if len(self.ref_return_history) < 2:
            return self.p.target_vol
        
        # 使用参考指数收益率
        ref_ret = pd.Series(self.ref_return_history).fillna(0.0)
        
        # 对数收益率
        log1p_ret = np.log1p(ref_ret)
        r2 = log1p_ret.pow(2)
        
        # EWMA参数（与Enhanced一致）
        lamS = 0.90  # 短期
        lamL = 0.99  # 长期
        N_init = 60  # 与Enhanced一致：使用前60天均值初始化
        
        # 递归EWMA更新
        def _ewma_var(series, lam, N_init):
            if len(series) == 0:
                return 0.0
            
            init = series[:N_init].mean() if len(series) >= N_init else series.mean()
            prev = init
            
            for v in series.values:
                prev = lam * prev + (1 - lam) * v  # ← 递归更新
            
            return prev
        
        varS = _ewma_var(r2, lamS, N_init)
        varL = _ewma_var(r2, lamL, N_init)
        
        # 年化（使用252）
        volS = np.sqrt(varS) * np.sqrt(252)
        volL = np.sqrt(varL) * np.sqrt(252)
        
        return max(volS, volL)

    def calculate_realized_volatility1(self):
        """
        计算实现波动率 Realized Volatility_t
        按 S&P Index Mathematics：
            - 基于 Underlying Index（PRISM = Reference Index）
            - 使用 log return
            - 使用 “短期 EWMA”和“长期 EWMA” 两条序列
            - 使用整个历史序列，而不是固定窗口
            - 最终取 max(vol_short, vol_long)
        """

        # -------------------------------------
        # 1. 确保有足够的历史数据
        # -------------------------------------
        if len(self.gross_returns) < 2: # ref_gross_ret_history/returns_history/gross_returns 目前returns_history效果最好
            # 历史太短 → 返回目标波动率
            return self.p.target_vol

        # -------------------------------------
        # 2. 提取整个历史序列（不再做 N ≤ 250 的截断）
        # -------------------------------------
        simple_returns = np.array(self.gross_returns, dtype=float)

        # log return，与 ln(Index_t / Index_{t-1}) 等价
        log_returns = np.log1p(simple_returns)

        # 历史长度
        N = len(log_returns)

        # 高龄数据序号（与 S&P 定义一致：越新的 idx 越小）
        # S&P 的权重是 (1-λ) * λ^age，这里的 age = 0,1,2,...,N-1
        age = np.arange(N - 1, -1, -1)

        # -------------------------------------
        # 3. EWMA 参数（S&P 实际参数可能不同）
        # -------------------------------------
        lambda_short = 0.90
        lambda_long = 0.99

        # 短期权重
        w_s = (1.0 - lambda_short) * np.power(lambda_short, age)
        w_s /= w_s.sum()

        # 长期权重
        w_l = (1.0 - lambda_long) * np.power(lambda_long, age)
        w_l /= w_l.sum()

        # -------------------------------------
        # 4. EWMA 方差计算
        # -------------------------------------
        var_short = np.sum(w_s * log_returns**2)
        var_long  = np.sum(w_l * log_returns**2)

        # 年化
        ann_factor = np.sqrt(252)
        vol_short = np.sqrt(var_short) * ann_factor
        vol_long  = np.sqrt(var_long) * ann_factor

        # -------------------------------------
        # 5. 按文档：取最大值
        # -------------------------------------
        return max(vol_short, vol_long)

    
    def calculate_asset_realized_volatilities(self):
        """
        计算各资产的实现波动率 - 修正为严格符合 PDF Step 1.E
        公式: 90天窗口的年化标准差 (Sample Standard Deviation)
        """
        def simple_hist_vol(prices):
            # 确保至少有91个数据点来计算90个收益率
            if len(prices) < 91:
                return None # 默认值，防止初期报错
            
            # 1. 计算算术收益率: DailyReturn = Price_t / Price_{t-1} - 1
            # 注意：prices是从旧到新排序的数组
            prices = np.array(prices)
            daily_returns = (prices[1:] / prices[:-1]) - 1
            
            # 2. 取最近90个收益率
            window_returns = daily_returns[-90:]
            
            if len(window_returns) < 90:
                return None
            
            # 3. 计算标准差 (ddof=1 对应公式中的除以 89)
            # Volatility = sqrt( sum((x - mean)^2) / 89 ) * sqrt(252)
            vol = np.std(window_returns, ddof=1) * np.sqrt(252)
            
            return vol

        # 提取足够长的历史价格数据 (取最近100个即可覆盖90个收益率)
        window_size = 100
        
        # 获取价格序列 (注意：self.equity.close 包含了直到当前时刻的所有历史)
        # 我们需要切片取出最近的数据
        eq_prices = self.equity.close.get(size=window_size)
        fi_prices = self.fixed_income.close.get(size=window_size)
        cm_prices = self.commodity.close.get(size=window_size)

        # 如果数据不足，回退到使用所有可用数据
        if len(self.equity) < window_size:
            eq_prices = self.equity.close.get(size=len(self.equity))
            fi_prices = self.fixed_income.close.get(size=len(self.fixed_income))
            cm_prices = self.commodity.close.get(size=len(self.commodity))

        realized_vols = {
            'EQ': simple_hist_vol(eq_prices),
            'FI': simple_hist_vol(fi_prices),
            'CM': simple_hist_vol(cm_prices)
        }
        return realized_vols
    
    def get_current_portfolio_value(self):
        """使用 broker 获取当前组合总价值（现金 + 持仓）"""
        return self.broker.getvalue()
    
    def get_current_prices(self):
        """返回最新的EQ、FI、CM三类资产的价格（dict格式）"""
        return {
            'EQ': self.equity.close[0] if len(self.equity) > 0 else 100,
            'FI': self.fixed_income.close[0] if len(self.fixed_income) > 0 else 100,
            'CM': self.commodity.close[0] if len(self.commodity) > 0 else 100
        }
    
    def calc_max_borrow(self):
        """计算最大可借金额"""
        current_portfolio_value = self.get_current_portfolio_value()
        max_leverage = getattr(self.p, 'max_leverage', 2)
        return max(0, current_portfolio_value * (max_leverage - 1) - self.borrowed_amount)
    
    def calculate_current_weights(self):
        """根据 broker 的持仓计算当前权重"""
        total_value = self.broker.getvalue()

        if total_value <= 0:
            self.current_weights = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
            self.position_values = {'EQ': 0.0, 'FI': 0.0, 'CM': 0.0}
            return

        weights = {}
        pos_values = {}
        mapping = [
            ('EQ', self.equity),
            ('FI', self.fixed_income),
            ('CM', self.commodity),
        ]

        for tag, data in mapping:
            if len(data) == 0:
                pos_size = 0.0
                price = 0.0
            else:
                pos_size = self.getposition(data).size
                price = data.close[0]
            value = pos_size * price
            pos_values[tag] = value
            weights[tag] = value / total_value

        # 更新到原来的字典里，兼容后续代码
        self.position_values.update(pos_values)
        self.current_weights.update(weights)
    
    def update_leverage_ratio(self):
        """更新杠杆倍数 - 基于参考指数水平"""
        # 计算基于指数水平的杠杆倍数
        # 使用参考指数相对于基准水平的比例
        index_ratio = self.reference_index_level / self.p.base_level
        
        # 使用平方根使杠杆变化更平滑（避免过度激进）
        leverage_from_index = np.sqrt(index_ratio)
        
        # 应用上下限
        self.leverage = min(self.p.max_leverage, max(0.1, leverage_from_index))
        
        # 计算实际投资权重总和（不包括现金）
        actual_investment_weight = self.current_weights['EQ'] + self.current_weights['FI'] + self.current_weights['CM']
        
        # 现金权重
        cash_weight = 1.0 - actual_investment_weight

        # V = float(self.broker.getvalue())
        # C = float(self.broker.getcash())
        # B = float(getattr(self, 'borrowed_amount', 0.0))

        # E = V - B
        # real_leverage = np.sqrt((V / E) if E > 0 else float('inf'))

        # invested = V - C
        # pos_leverage = (invested / E) if E > 0 else float('inf')

        # # 任选其一记录，或两者都记录
        # self.leverage = min(self.p.max_leverage, max(0.1, real_leverage))
        
        # 调试输出
        if self.day_count % 100 == 0:
            self.log(f"杠杆率更新(基于参考指数) - 参考指数: {self.reference_index_level:.2f}, 基准: {self.p.base_level:.2f}")
            self.log(f"  指数比例: {index_ratio:.3f}, 平方根: {leverage_from_index:.3f}, 实际杠杆: {self.leverage:.3f}")
            if leverage_from_index != self.leverage:
                self.log(f"  杠杆限制: {leverage_from_index:.3f} → {self.leverage:.3f} (应用了上下限)")
            self.log(f"  投资权重: {actual_investment_weight:.3f}, 现金权重: {cash_weight:.3f}")
            self.log(f"  各资产权重: EQ={self.current_weights['EQ']:.3f}, FI={self.current_weights['FI']:.3f}, CM={self.current_weights['CM']:.3f}")
            self.log(f"  借入金额: {self.borrowed_amount:.2f}")
    
    def calculate_reference_index(self):
        """计算参考指数 - 步骤5：使用今日权重和断路器机制"""
        lag = getattr(self.p, "ref_weight_lag_days", 0)
        if lag and lag > 0:
            # 使用滞后 lag 天的权重（例如 lag=2 对应 Step 5 中的 t-2）
            current_weights = self.get_lagged_weights(lag)
        else:
            # 默认使用当前权重
            current_weights = self.current_weights
        
        # 计算各资产当日收益率
        ret_eq = (self.equity.close[0] / self.equity.close[-1]) - 1 if len(self.equity) > 1 else 0
        ret_fi = (self.fixed_income.close[0] / self.fixed_income.close[-1]) - 1 if len(self.fixed_income) > 1 else 0
        ret_cm = (self.commodity.close[0] / self.commodity.close[-1]) - 1 if len(self.commodity) > 1 else 0
        
        # 现金收益率（基于3个月国库券）
        tbill_rate = self.tbill.close[0] / 100 if self.tbill.close[0] > 0 else 0.02
        ret_cash = (1 + tbill_rate) ** (1/252) - 1
        
        # 计算各资产超额收益（资产日收益 - 现金日利息）
        excess_ret_eq = ret_eq - ret_cash
        excess_ret_fi = ret_fi - ret_cash
        excess_ret_cm = ret_cm - ret_cash
        
        # 计算现金权重
        cash_weight = 1.0 - (current_weights['EQ'] + current_weights['FI'] + current_weights['CM'])
        # cash_weight = self.broker.getcash() / self.broker.getvalue()
        # cash_weight = max(0.0, cash_weight)  # 确保非负
        
        # 做权重加总超额收益
        weighted_excess = (current_weights['EQ'] * excess_ret_eq + 
                          current_weights['FI'] * excess_ret_fi + 
                          current_weights['CM'] * excess_ret_cm)
        
        # 存储断路器处理前的数据
        pre_breaker_excess = weighted_excess
        pre_breaker_cash_weight = cash_weight
        
        # 检查是否触发"断路器"
        breaker_active = self.check_breaker_condition_original()
        
        raw_portfolio_return = weighted_excess + ret_cash
        if breaker_active:
            # 官方逻辑: Reference Index Return is scaled by 75%
            # 这意味着：如果 weighted_excess 是 -10%，变成 -7.5%
            # 同时 25% 放入现金 (产生微小的正收益)
            # 总体效果是：大幅减少了当天的亏损
            
            # 这里的逻辑必须非常小心：
            # Ref Return = 0.75 * (Weighted Excess + Cash_Interest_of_original_cash) + 0.25 * Cash_Interest
            # 简化代码逻辑：
            
            # 1. 原始组合回报 (包含原有现金部分)
            # raw_portfolio_return = weighted_excess + ret_cash # cash_weight * 
            
            # 2. 缩放回报
            final_portfolio_return = weighted_excess * 0.75 + ret_cash # 0.25 * 
            
            self.log(f"断路器触发! 原始回报: {raw_portfolio_return:.4%}, 修正后: {final_portfolio_return:.4%}")
            portfolio_return = final_portfolio_return
            portfolio_return = self.krb_exposure * portfolio_return + (1.0 - self.krb_exposure) * ret_cash
        else:
            # 正常情况
            portfolio_return = raw_portfolio_return # 
            portfolio_return = self.krb_exposure * portfolio_return + (1.0 - self.krb_exposure) * ret_cash# out["K_exposure"] * ref_ret + (1.0 - out["K_exposure"]) * rcash
        # 存储断路器状态和数据
        self.breaker_history.append(breaker_active)
        self.breaker_excess_ret_history.append(pre_breaker_excess)
        self.breaker_cash_weight_history.append(pre_breaker_cash_weight)
        # 将当日断路器状态写入当日的权重记录，确保与原始乘数对齐
        try:
            if hasattr(self, 'weight_change_history') and len(self.weight_change_history) > 0:
                self.weight_change_history[-1]['breaker_active'] = bool(breaker_active)
        except Exception:
            pass
        
        # 计算投资组合当日收益率：加权超额收益 + 现金收益率
        # portfolio_return = weighted_excess + cash_weight * ret_cash
        
        # 存储收益率历史（用于对比分析）
        self.excess_returns.append(weighted_excess)  # 超额收益（断路器处理后）
        self.gross_returns.append(portfolio_return)  # 总收益
        
        # 更新参考指数水平（累乘）
        self.reference_index_level *= (1.0 + portfolio_return)
        
        return portfolio_return
    
    def get_lagged_weights(self, lag_days):
        """获取滞后权重"""
        if len(self.weight_history) < (lag_days+1):
            # 如果历史权重不足，使用当前权重
            return self.current_weights.copy()
        else:
            # 返回lag_days天前的权重
            return self.weight_history[-(lag_days+1)].copy()

    def check_breaker_condition_original(self):
        """
        断路器判定（使用原始乘数，支持滞后天数）
        使用参数 breaker_lag_days 控制取哪一天的 init_multipliers：
        0 -> 今天，1 -> 昨天，2 -> 前天 (t-2)
        """
        lag = getattr(self.p, 'breaker_lag_days', 0)
        if lag is None or lag < 0:
            lag = 0

        # 获取滞后后的 init_multipliers
        init_mults = self.get_lagged_init_multipliers(lag)

        eq_mult = float(init_mults.get('EQ', 1.0))
        fi_mult = float(init_mults.get('FI', 1.0))

        # 原规则：EQ 和 FI 的原始乘数都 > 1 时触发断路器
        return (eq_mult > 1.0 and fi_mult > 1.0)
    
    def calculate_portfolio_realized_volatility_from_returns(self, window=90):
        """
        基于“整个平台组合”的历史 daily return 计算当前波动率（年化）。

        - 使用 self.returns_history 中保存的组合日收益率（已包含现金仓位的稀释效果）
        - 默认窗口为最近 window 天（比如 90 天）
        - 采用样本标准差 (ddof=1)，再按 sqrt(252) 年化
        """
        # 历史太短时，用目标波动率兜底
        if len(self.returns_history) < 2:
            return self.p.target_vol

        # 取最近 window 天（不足则用现有长度）
        N = min(len(self.returns_history), window)
        if N < 2:
            return self.p.target_vol

        simple_returns = np.array(self.returns_history[-N:], dtype=float)

        # 计算样本标准差并年化
        vol = np.std(simple_returns, ddof=1) * np.sqrt(252.0)

        return vol

    
    def calculate_risk_control(self, ref_return):
        """
        修正后的 Step 6: 
        1. 严格在真实周三调仓
        2. 使用 t-2 的实现波动率
        """
        # 获取当前日期
        current_date = self.datas[0].datetime.date(0)
        
        # 1. 计算并存储当天的实现波动率 (用于未来的 t-2 调用)
        # 注意：这里计算的是 Step 6 定义的波动率 (Max of Short/Long EWMA)
        # 我们假设 calculate_realized_volatility() 已经实现了 EWMA 逻辑
        # today_vol 使用组合层面的单一波动率（标量），避免资产级返回 dict 导致后续除法错误
        # today_vol = self.calculate_realized_volatility1()
        today_vol = self.calculate_realized_volatility_enhanced()
        # today_vol = self.calculate_current_volatility()
        # today_vol = self.calculate_portfolio_realized_volatility_from_returns()
        self.vol_history_step6.append(today_vol)
        
        # 2. 判断是否是周三 (Monday=0, Tuesday=1, Wednesday=2)
        is_wednesday = (current_date.weekday() == 2)
        
        # 3. 执行再平衡 (Rebalancing)
        # ===== 修改点：周三设定，次日生效 =====
        if is_wednesday:
            # 使用t-2的波动率计算新Krb
            lag = getattr(self.p, 'breaker_lag_days', 2)  # 严格t-2
            if len(self.vol_history_step6) > lag:
                vol_t_minus_2 = self.vol_history_step6[-(lag + 1)]
            else:
                vol_t_minus_2 = today_vol
            
            if vol_t_minus_2 > 0:
                new_k = min(1.0, self.p.target_vol / vol_t_minus_2)
            else:
                new_k = 1.0
            
            # 存储"设定的K"，但不立即应用
            self.krb_next = new_k  # ← 保存到next变量
            self.log(f"周三设定Krb: {new_k:.4f} (目标vol={self.p.target_vol:.4f}, t-2 vol={vol_t_minus_2:.4f}), 将于明日生效")
        
        # 应用Krb：使用上个周三设定的值
        self.krb_exposure = self.krb_next  # ← 今天生效上次设定的值
        
        # 记录Krb到历史
        self.krb_history.append(self.krb_exposure)
        
        # ... 计算RC收益 ...
        ret_cash = (1 + self.tbill.close[0]/100) ** (1/252) - 1  # 改用252
        rc_return = self.krb_exposure * ref_return + (1 - self.krb_exposure) * ret_cash
        self.rc_returns.append(rc_return)  # 记录RC收益
        
        return rc_return, self.krb_exposure
    
    
    def calculate_dynamic_rebalance_freq(self):
        """计算动态再平衡频率 - 根据市场波动性和策略表现调整"""
        # 基础再平衡频率
        base_freq = self.p.rebalance_freq
        
        # 获取当前市场波动性
        if len(self.returns_history) >= 90:
            recent_vol = np.std(self.returns_history[-90:]) * np.sqrt(252)
        else:
            recent_vol = None  # 默认波动率
        
        # 根据波动性调整频率
        if recent_vol > 0.25:  # 高波动期
            # 高波动时更频繁再平衡，捕捉机会
            dynamic_freq = max(1, base_freq // 2)
        elif recent_vol < 0.10:  # 低波动期
            # 低波动时减少再平衡，降低成本
            dynamic_freq = min(10, base_freq * 2)
        else:  # 正常波动期
            dynamic_freq = base_freq
        
        # 根据指数水平调整
        index_ratio = self.reference_index_level / self.p.base_level
        leverage_from_index = np.sqrt(index_ratio)
        
        if leverage_from_index > 0.8:  # 指数水平较高，市场相对稳定
            # 指数水平高时稍微减少再平衡，保持稳定
            dynamic_freq = min(10, dynamic_freq + 1)
        elif leverage_from_index < 0.5:  # 指数水平较低，市场波动较大
            # 指数水平低时增加再平衡，及时调整
            dynamic_freq = max(1, dynamic_freq - 1)
        
        # 调试输出
        if self.day_count % 50 == 0:
            self.log(f"动态再平衡频率: 基础={base_freq}, 波动率={recent_vol:.3f}, RC指数比例={leverage_from_index:.3f}, 动态={dynamic_freq}")
        
        return dynamic_freq
    
    def analyze_trading_results(self):
        """分析交易结果，识别卖出不买入的情况"""
        if not self.trades:
            self.log("没有交易记录可分析")
            return
        
        # 统计买卖次数
        total_sells = 0
        total_buys = 0
        sell_without_buy_days = 0
        
        for trade in self.trades:
            position_changes = trade.get('position_changes', {})
            
            # 统计卖出和买入
            has_sell = any(change < 0 for change in position_changes.values())
            has_buy = any(change > 0 for change in position_changes.values())
            
            if has_sell:
                total_sells += 1
            if has_buy:
                total_buys += 1
            
            # 识别卖出不买入的情况
            if has_sell and not has_buy:
                sell_without_buy_days += 1
                self.log(f"卖出不买入日期: {trade['date']}, 持仓变化: {position_changes}")
        
        # 输出统计结果
        self.log(f"\n=== 交易结果分析 ===")
        self.log(f"总交易天数: {len(self.trades)}")
        self.log(f"有卖出的天数: {total_sells}")
        self.log(f"有买入的天数: {total_buys}")
        self.log(f"卖出不买入的天数: {sell_without_buy_days}")
        
        if len(self.trades) > 0:
            sell_without_buy_ratio = sell_without_buy_days / len(self.trades) * 100
            self.log(f"卖出不买入比例: {sell_without_buy_ratio:.1f}%")
            
            if sell_without_buy_ratio > 10:
                self.log(f"警告: 卖出不买入比例过高({sell_without_buy_ratio:.1f}%)，可能存在现金管理问题")
        
        # 分析现金利用率
        avg_cash_ratio = np.mean([trade['cash'] / (trade['cash'] + sum(trade['current_positions'].values()) * 100) 
                                 for trade in self.trades if trade['cash'] > 0])
        self.log(f"平均现金比例: {avg_cash_ratio:.1%}")
        
        if avg_cash_ratio > 0.2:
            self.log(f"警告: 现金比例过高({avg_cash_ratio:.1%})，可能存在资金闲置问题")
    
    def build_prism_target_percents(self):
        """
        文档一致版本：
        TargetPercent = FinalWeight × Krb
        """
        return {
            'EQ': self.target_weights['EQ'],#* self.krb_exposure,
            'FI': self.target_weights['FI'],#* self.krb_exposure,
            'CM': self.target_weights['CM'],#* self.krb_exposure,
        }

    def initial_position_setup(self):
        """初始建仓设置 - 使用精确权重匹配，允许自动加杠杆"""
        if self.day_count != 1:
            return False

        # 1. 计算权重（Step 4）
        self.calculate_target_weights()

        # 2. 目标百分比 = FinalWeight × Krb
        target_percents = {
            k: self.target_weights[k]# * self.krb_exposure  # 乘以 Krb 修正
            for k in ['EQ', 'FI', 'CM']
        }

        self.log(f"初始建仓 - target percents: {target_percents}")

        # 3. 直接用 order_target_percent
        for asset, data in [('EQ', self.equity), ('FI', self.fixed_income), ('CM', self.commodity)]:
            self.order_target_percent(data=data, target=target_percents[asset])

        return True
        
    def start_rebalance_prism(self):
        """文档一致：TargetPercent = FinalWeight × Krb，然后用 order_target_percent 执行（先卖→借钱→再买）"""
        # 避免重复触发
        if getattr(self, 'rebalancing', False):
            return

        # 1) 重新确认权重（Step4 输出）
        self.calculate_target_weights()

        # 2) 文档一致目标百分比：FinalWeight × Krb
        self.target_percents = {
            'EQ': float(self.target_weights.get('EQ', 0.0))* float(self.krb_exposure) , #, * float(self.leverage)
            'FI': float(self.target_weights.get('FI', 0.0))* float(self.krb_exposure), #, * float(self.leverage)
            'CM': float(self.target_weights.get('CM', 0.0))* float(self.krb_exposure), #, * float(self.leverage)
        }

        # 3) 启动调仓：先卖
        self.rebalancing = True
        self.rebalance_stage = 'SELL'
        self.pending_orders = []

        for asset, data in [('EQ', self.equity), ('FI', self.fixed_income), ('CM', self.commodity)]:
            cur_pct = self._current_percent(data)
            tgt_pct = self.target_percents[asset]
            if tgt_pct < cur_pct - 1e-6:
                o = self.order_target_percent(data=data, target=tgt_pct)
                if o:
                    self.pending_orders.append(o)
                    self.log(f"[REBAL][SELL] {asset}: {cur_pct:.3%} -> {tgt_pct:.3%}")

        # 4) 关键兜底：如果没有卖单，notify_order 不会触发，所以这里直接推进到借钱→买入
        if len(self.pending_orders) == 0:
            # self.rebalance_stage = 'BORROW'
            # self._rebalance_borrow_if_needed()
            self.rebalance_stage = 'BUY'
            self._rebalance_place_buys()

            # 如果买单也没有，说明无需交易，直接结束
            if len(self.pending_orders) == 0:
                self.rebalancing = False
                self.rebalance_stage = None
                self.target_percents = None
                self.log("[REBAL] finished (no trades)")

    def adjust_leverage_if_needed(self, target_total_investment):
        """根据需要调整杠杆"""
        current_total_investment = sum(self.asset_positions[asset] * self.get_current_prices()[asset] for asset in ['EQ', 'FI', 'CM'])
        investment_diff = target_total_investment - current_total_investment
        
        if abs(investment_diff) > 1000:  # 如果投资金额差异超过1000元
            if investment_diff > 0:  # 需要增加投资
                # 尝试加杠杆
                max_borrow = self.calc_max_borrow()
                if max_borrow > 1000:  # 如果还能借入超过1000元
                    leverage_amount = min(investment_diff, max_borrow)
                    self.log(f"调整杠杆 - 借入: {leverage_amount:.2f}")
                    # self.add_leverage(leverage_amount)
            elif investment_diff < 0 and self.borrowed_amount > 0:  # 需要减少投资
                # 尝试减杠杆
                reduce_amount = min(abs(investment_diff), self.borrowed_amount)
                if reduce_amount > 1000:  # 如果减少金额超过1000元
                    self.log(f"调整杠杆 - 偿还: {reduce_amount:.2f}")
                    self.reduce_leverage(reduce_amount)
    
    
    def add_leverage(self, amount):
        # === 新增：当 Krb < 1 时，完全禁止新增杠杆 ===
        if self.krb_exposure < 1.0:
            self.log(
                f"加杠杆请求被拒绝: Krb={self.krb_exposure:.2%} < 100%，"
                f"当前风险预算不允许扩大杠杆，申请金额 {amount:.2f}"
            )
            return
        """加杠杆"""
        # 计算净资产（真实股东权益）
        net_equity = self.get_current_portfolio_value() - self.borrowed_amount
        
        # 检查杠杆上限：(净资产 + 新借入) / 净资产 <= max_leverage
        new_leverage_ratio = (net_equity + self.borrowed_amount + amount) / net_equity if net_equity > 0 else float('inf')
        
        if new_leverage_ratio <= self.p.max_leverage:
            self.borrowed_amount += amount
            self.cash += amount
            # 尝试同步到 broker 现金（若支持）
            try:
                self.broker.add_cash(amount)
            except Exception:
                pass
            # 以 broker 现金为准同步自管账本
            try:
                self.cash = self.broker.getcash()
            except Exception:
                pass
            
            # 杠杆倍数基于参考指数水平，但应用上下限
            index_ratio = self.reference_index_level / self.p.base_level
            leverage_from_index = np.sqrt(index_ratio)
            self.leverage = min(self.p.max_leverage, max(0.1, leverage_from_index))
            
            self.log(f"加杠杆: 借入 {amount:.2f}, 当前杠杆倍数: {self.leverage:.3f} (基于参考指数: {self.reference_index_level:.2f})")
        else:
            self.log(f"杠杆已达上限，无法借入 {amount:.2f} (预计杠杆倍数: {new_leverage_ratio:.3f})")
    
    def reduce_leverage(self, amount):
        """减杠杆"""
        if amount <= self.borrowed_amount:
            self.borrowed_amount -= amount
            self.cash -= amount
            
            # 尝试同步到 broker 现金（若支持）
            try:
                self.broker.add_cash(-amount)
            except Exception:
                pass
            try:
                self.cash = self.broker.getcash()
            except Exception:
                pass
            
            # 杠杆倍数基于参考指数水平，但应用上下限
            index_ratio = self.reference_index_level / self.p.base_level
            leverage_from_index = np.sqrt(index_ratio)
            self.leverage = min(self.p.max_leverage, max(0.1, leverage_from_index))
            
            self.log(f"减杠杆: 偿还 {amount:.2f}, 当前杠杆倍数: {self.leverage:.3f} (基于参考指数: {self.reference_index_level:.2f})")
    
    def execute_trade_by_shares(self, asset, shares, price):
        """基于股数执行交易 - 确保股数为整数"""
        # 确保股数为整数
        shares = int(shares)
        
        if shares > 0:
            # 买入
            cost = shares * price * (1 + self.p.transaction_cost)
            
            if cost <= self.cash:
                self.cash -= cost
                self.asset_positions[asset] += shares  # 增加持仓
                self.log(f"买入 {asset}: {shares} 股, 价格: {price:.2f}, 成本: {cost:.2f}, 剩余现金: {self.cash:.2f}")
                return True  # 交易成功
            else:
                # 现金不足时，尝试用所有可用现金买入
                if self.cash > 100:  # 降低最小现金要求到100元
                    actual_shares = int((self.cash / (1 + self.p.transaction_cost)) / price)  # 向下取整为整数
                    if actual_shares > 0:
                        actual_cost = actual_shares * price * (1 + self.p.transaction_cost)
                        self.cash -= actual_cost
                        self.asset_positions[asset] += actual_shares
                        self.log(f"现金不足，部分买入 {asset}: {actual_shares} 股, 价格: {price:.2f}, 成本: {actual_cost:.2f}, 剩余现金: {self.cash:.2f}")
                        return True  # 部分买入成功
                    else:
                        self.log(f"现金不足，无法买入整数股 {asset} - 需要: {cost:.2f}, 现有: {self.cash:.2f}")
                        return False  # 交易失败
                else:
                    self.log(f"现金严重不足，无法买入 {asset} - 需要: {cost:.2f}, 现有: {self.cash:.2f}")
                    return False  # 交易失败
        else:
            # 卖出
            shares_to_sell = abs(shares)
            
            if shares_to_sell <= self.asset_positions[asset]:
                proceeds = shares_to_sell * price * (1 - self.p.transaction_cost)
                self.cash += proceeds
                self.asset_positions[asset] -= shares_to_sell  # 减少持仓
                self.log(f"卖出 {asset}: {shares_to_sell} 股, 价格: {price:.2f}, 收入: {proceeds:.2f}, 当前现金: {self.cash:.2f}")
                return True  # 交易成功
            else:
                self.log(f"持仓不足，无法卖出 {asset} - 需要: {shares_to_sell}, 持有: {self.asset_positions[asset]}")
                return False  # 交易失败
    
    def execute_trade(self, asset, amount, price):
        """执行交易（保留原函数以兼容性）- 确保股数为整数"""
        if amount > 0:
            # 买入
            shares = int(amount / price)  # 向下取整为整数
            return self.execute_trade_by_shares(asset, shares, price)
        else:
            # 卖出
            shares = int(abs(amount) / price)  # 向下取整为整数
            return self.execute_trade_by_shares(asset, -shares, price)
    
    def record_trade_by_positions(self, position_changes, target_positions):
        """使用 broker 的仓位与现金记录交易"""
        current_positions = {}
        for tag, data in [('EQ', self.equity), ('FI', self.fixed_income), ('CM', self.commodity)]:
            current_positions[tag] = self.getposition(data).size

        trade_record = {
            'date': self.datas[0].datetime.date(0),
            'current_positions': current_positions,
            'cash': self.broker.getcash(),
            'leverage': self.leverage,
            'borrowed_amount': getattr(self, 'borrowed_amount', 0.0),
        }
        self.trades.append(trade_record)
    
    def record_trade(self, weight_diff, trade_amounts):
        """记录交易（保留原函数以兼容性）"""
        trade_record = {
            'date': self.datas[0].datetime.date(0),
            'weight_diff': weight_diff.copy(),
            'trade_amounts': trade_amounts.copy(),
            'cash': self.broker.getcash(),
            'leverage': self.leverage,
            'borrowed_amount': self.borrowed_amount
        }
        self.trades.append(trade_record)
    
    def calculate_asset_returns(self):
        """
        计算各资产的当日收益率
        返回：{'EQ': r_eq, 'FI': r_fi, 'CM': r_cm}
        """
        # 计算各资产今日收益率 (今日价格 / 昨日价格 - 1)
        ret_eq = (self.equity.close[0] / self.equity.close[-1]) - 1 if len(self.equity) > 1 else 0.0
        ret_fi = (self.fixed_income.close[0] / self.fixed_income.close[-1]) - 1 if len(self.fixed_income) > 1 else 0.0
        ret_cm = (self.commodity.close[0] / self.commodity.close[-1]) - 1 if len(self.commodity) > 1 else 0.0
        
        return {
            'EQ': ret_eq,
            'FI': ret_fi,
            'CM': ret_cm
        }
    
    def calculate_portfolio_return(self):
        """
        计算投资组合收益（使用 t-2 权重，模拟理论计算）：
        R_t = w_EQ(t-2) × r_EQ(t) + w_FI(t-2) × r_FI(t) + w_CM(t-2) × r_CM(t)
        
        如果历史数据不足，回退到使用实际持仓计算
        """
        # 方案1：使用 t-2 权重 × 今日收益率（理论对齐模式）
        lag = getattr(self.p, 'breaker_lag_days', 0)
        
        # 检查是否有足够的历史权重数据
        if len(self.weight_history) > lag:
            # 获取 t-2 的权重
            weights_t2 = self.weight_history[-(lag + 1)]
            
            # 获取今日各资产收益率
            asset_returns = self.calculate_asset_returns()
            
            # 使用 t-2 权重加权计算组合收益
            portfolio_ret = 0.0
            for asset in ['EQ', 'FI', 'CM']:
                w_t2 = weights_t2.get(asset, 0.0)
                r_t = asset_returns.get(asset, 0.0)
                portfolio_ret += w_t2 * r_t
            
            # 加上现金仓位收益
            cash_weight_t2 = 1.0 - sum(weights_t2.get(a, 0.0) for a in ['EQ', 'FI', 'CM'])
            ret_cash = (1 + self.tbill.close[0]/100) ** (1/252) - 1
            portfolio_ret += cash_weight_t2 * ret_cash
            
            # 记录当前价值（用于监控）
            self.last_portfolio_value = self.broker.getvalue()
            
            return portfolio_ret
        
        else:
            # 方案2：回退到实际持仓计算（历史数据不足时）
            current_value = self.broker.getvalue()

            # 首次或上一期无效则返回 0 并记录基准值
            if self.last_portfolio_value is None or self.last_portfolio_value <= 0:
                self.last_portfolio_value = current_value
                return 0.0

            portfolio_ret = (current_value / self.last_portfolio_value) - 1.0

            # 更新基准值
            self.last_portfolio_value = current_value
            return portfolio_ret
    
    def update_portfolio_value(self):
        """更新投资组合价值"""
        # 更新持仓价值（基于最新价格）
        self.get_current_portfolio_value()  # 这会更新position_values
        
        # 计算当前权重
        self.calculate_current_weights()
        
        # 更新杠杆倍数（正确计算）
        # self.update_leverage_ratio()
        
        # 计算投资组合收益率
        portfolio_ret = self.calculate_portfolio_return()
        # print(f"收益率: {portfolio_ret:.4%}")
        
        # 获取当前总价值
        total_value = self.get_current_portfolio_value()
        
        # 计算当前波动率
        current_vol = self.calculate_current_volatility()
        realized_vol = self.calculate_realized_volatility1()
        
        # 存储历史数据
        self.returns_history.append(portfolio_ret)
        self.portfolio_value_history.append(total_value)
        cash = self.broker.getcash()
        self.cash = cash
        self.cash_history.append(cash)
        invested = total_value - cash
        # actual_leverage = invested / total_value if total_value > 0 else 0.0
        self.leverage_history.append(self.leverage)
        self.weight_history.append(self.current_weights.copy())
        self.volatility_history.append(current_vol)
        self.realized_volatility_history.append(realized_vol)
        
        # 新增：存储参考指数的历史
        self.reference_index_history.append(self.reference_index_level)
        
        # 存储参考指数收益历史
        if len(self.gross_returns) > 0:
            self.ref_gross_ret_history.append(self.gross_returns[-1])
        else:
            self.ref_gross_ret_history.append(0.0)
            
        if len(self.excess_returns) > 0:
            self.ref_excess_ret_history.append(self.excess_returns[-1])
        else:
            self.ref_excess_ret_history.append(0.0)
        
        # 存储当前日期
        current_date = self.datas[0].datetime.date(0) if len(self.datas) > 0 else None
        self.date_history.append(current_date)
    
    def start_rebalance_with_order_target_percent(self, target_total_investment, prices):
        # 1) 标记进入调仓
        self.rebalancing = True

        # 2) 生成目标 percents（你文件里已有 _build_target_percents）
        self.rebalance_targets = self._build_target_percents(target_total_investment, prices)

        # 3) 先卖
        self._rebalance_submit_sells()
        self.pending_orders = list(self.rebalance_orders)   # 关键：挂到 pending

        # 4) 如果没有任何卖单：直接推进到 “借钱→买入”
        if len(self.pending_orders) == 0:
            self._rebalance_borrow_and_submit_buys()
            self.pending_orders = list(self.rebalance_orders)

            # 5) 如果也没有买单：直接结束
            if len(self.pending_orders) == 0:
                self.rebalancing = False
                self.rebalance_stage = None
                self.rebalance_targets = None
                self.rebalance_orders = []

    def _current_percent(self, data):
        port_value = self.broker.getvalue()
        if port_value <= 0:
            return 0.0
        pos = self.getposition(data).size
        price = data.close[0]
        return (pos * price) / port_value

    def _build_target_percents(self, target_total_investment, prices):
        """
        把你原来算的 target_amounts/target_shares 换成 target_percent。
        关键点：percent 的分母必须是“调仓后希望对齐的组合总价值”。
        这里用 target_total_investment（必要时会先 add_leverage 把 broker value 顶到这附近）。
        """
        # 防止除零
        base = max(1e-9, target_total_investment)

        # 直接沿用你原来的 target_weights
        t = {
            'EQ': (self.target_weights['EQ'] * target_total_investment) / base,
            'FI': (self.target_weights['FI'] * target_total_investment) / base,
            'CM': (self.target_weights['CM'] * target_total_investment) / base,
        }

        # === 保留你原来的“Krb<1 强制降仓”精神：把投资比例整体乘 krb，剩下留现金 ===
        # if self.krb_exposure < 1.0:
        #     for k in t:
        #         t[k] *= self.krb_exposure

        return t

    def _rebalance_borrow_if_needed(self):
        # Krb<1 时按你原逻辑不允许加杠杆（你现有代码也是这个意思）:contentReference[oaicite:6]{index=6}
        if self.krb_exposure < 1.0:
            self.log(f"[REBAL][BORROW] skip (Krb={self.krb_exposure:.2%} < 100%)")
            return

        # 估算买入需要的现金：只估“目标比例 > 当前比例”的那部分差额市值
        port_value = self.broker.getvalue()
        cash_now = float(self.broker.getcash())

        need_cash = 0.0
        planned_sell_proceeds = 0.0

        for asset, data in [('EQ', self.equity), ('FI', self.fixed_income), ('CM', self.commodity)]:
            cur_pct = float(self._current_percent(data))
            tgt_pct = float(self.target_percents[asset])

            if tgt_pct > cur_pct + 1e-8:
                need_cash += (tgt_pct - cur_pct) * port_value
            elif cur_pct > tgt_pct + 1e-8:
                planned_sell_proceeds += (cur_pct - tgt_pct) * port_value

        effective_cash = cash_now + planned_sell_proceeds

        if need_cash > effective_cash:
            req = need_cash - effective_cash
            self.log(f"[REBAL][BORROW] 现金不足(含计划卖出后仍不足), 需借入: {req:.2f}")
            # self.add_leverage(req)   # 你原来就有 add_leverage()
        else:
            self.log(f"[REBAL][BORROW] 无需借钱: need={need_cash:.2f}, cash={cash_now:.2f}, sell~={planned_sell_proceeds:.2f}")

    def _rebalance_place_buys(self):
        self.pending_orders = []
        for asset, data in [('EQ', self.equity), ('FI', self.fixed_income), ('CM', self.commodity)]:
            cur_pct = self._current_percent(data)
            tgt_pct = self.target_percents[asset]
            if tgt_pct > cur_pct + 1e-6:
                o = self.order_target_percent(data=data, target=tgt_pct)
                if o:
                    self.pending_orders.append(o)
                    self.log(f"[REBAL][BUY] {asset}: cur={cur_pct:.3%} -> tgt={tgt_pct:.3%}")

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Rejected, order.Margin]:
            # 从 pending 中移除
            if getattr(self, 'rebalancing', False) and order in getattr(self, 'pending_orders', []):
                self.pending_orders.remove(order)

            # 一批订单完成后推进调仓状态机
            if getattr(self, 'rebalancing', False) and len(getattr(self, 'pending_orders', [])) == 0:
                if self.rebalance_stage == 'SELL':
                    # 卖出完成 -> 借钱(如需) -> 只下买入单
                    self._rebalance_borrow_and_submit_buys()
                    self.pending_orders = list(self.rebalance_orders)

                    # 如果没有任何买单，直接结束
                    if len(self.pending_orders) == 0:
                        self.rebalancing = False
                        self.rebalance_stage = None
                        self.rebalance_targets = None
                        self.rebalance_orders = []
                        self.log("[REBAL] finished (no buy orders)")

                elif self.rebalance_stage == 'BUY':
                    # 买入完成 -> 调仓结束
                    self.rebalancing = False
                    self.rebalance_stage = None
                    self.rebalance_targets = None
                    self.rebalance_orders = []
                    self.log("[REBAL] finished")

    def next(self):
        """主要策略逻辑"""
        self.day_count += 1

        # 如果正在调仓，避免重复触发新的调仓（由 notify_order 推进状态机）
        # if getattr(self, 'rebalancing', False):
        #     return
        
        # 如果处于调仓中，但当前没有挂单（不会触发 notify_order），主动推进一次状态机
        if getattr(self, 'rebalancing', False) and len(getattr(self, 'pending_orders', [])) == 0:
            if self.rebalance_stage == 'SELL':
                self._rebalance_borrow_and_submit_buys()
                self.pending_orders = list(self.rebalance_orders)

                if len(self.pending_orders) == 0:
                    # 买单也没有，说明无需调仓
                    self.rebalancing = False
                    self.rebalance_stage = None
                    self.rebalance_targets = None
                    self.rebalance_orders = []

            elif self.rebalance_stage == 'BUY':
                # BUY 阶段没单了：结束
                self.rebalancing = False
                self.rebalance_stage = None
                self.rebalance_targets = None
                self.rebalance_orders = []


        # 更新投资组合价值
        self.update_portfolio_value()
        
        # SP-PRISM算法的完整6步骤执行
        
        # 步骤1: 计算趋势信号和仓位指示器
        self.position_indicators['EQ'] = self.calculate_position_indicator(self.equity.close, self.dma_eq, 'EQ')
        self.position_indicators['FI'] = self.calculate_position_indicator(self.fixed_income.close, self.dma_fi, 'FI')
        self.position_indicators['CM'] = self.calculate_position_indicator(self.commodity.close, self.dma_cm, 'CM')
        
        # 步骤2: 计算200日收益排名
        returns_200d = self.calculate_200d_returns()
        rankings = self.calculate_rankings(returns_200d)
        
        # 步骤3: 计算波动率乘数
        if rankings is not None:
            new_multipliers = self.calculate_multipliers(rankings)
            # 保存原始乘数用于断路器判定
            try:
                self.init_multipliers = {
                    'EQ': float(new_multipliers.get('EQ', 1.0)),
                    'FI': float(new_multipliers.get('FI', 1.0)),
                    'CM': float(new_multipliers.get('CM', 1.0)),
                }
            except Exception:
                self.init_multipliers = {'EQ': 1.0, 'FI': 1.0, 'CM': 1.0}
            # 平滑乘数用于执行层
            self.smooth_multipliers(new_multipliers)
        
        # 步骤4: 计算逆波动率权重
        self.calculate_target_weights()
        
        # 步骤5: 计算参考指数（包含断路器逻辑）
        ref_return = self.calculate_reference_index()
        self.ref_return_history.append(ref_return)
        
        # 步骤6: 风险控制（使用Krb按目标波动率缩放整体指数）
        rc_return, k_exposure = self.calculate_risk_control(ref_return)
        
        # ===== 修改点：严格每周三再平衡，去掉动态频率 =====
        current_date = self.datas[0].datetime.date(0)
        is_wednesday = (current_date.weekday() == 2)
        
        # 只在周三且Krb已生效时再平衡
        if is_wednesday and hasattr(self, 'krb_next'):
            self.start_rebalance_prism()
            self.last_rebalance_day = self.day_count
        # else:
        #     # 动态再平衡频率：根据市场波动性调整
        #     # dynamic_rebalance_freq = self.calculate_dynamic_rebalance_freq()
        #     if self.day_count - self.last_rebalance_day >= self.p.rebalance_freq:
        #         # 执行实际的交易再平衡
        #         # self.start_rebalance_prism()
        #         self.last_rebalance_day = self.day_count
        
        # 记录详细日志
        if self.day_count % 30 == 0:  # 每月记录一次
            self.log(f'SP-PRISM指数状态 (5步方法):')
            self.log(f'  仓位指示器: EQ={self.position_indicators["EQ"]}, FI={self.position_indicators["FI"]}, CM={self.position_indicators["CM"]}')
            self.log(f'  波动率乘数: EQ={self.multipliers["EQ"]:.2f}, FI={self.multipliers["FI"]:.2f}, CM={self.multipliers["CM"]:.2f}')
            self.log(f'  当前权重: EQ={self.current_weights["EQ"]:.3f}, FI={self.current_weights["FI"]:.3f}, CM={self.current_weights["CM"]:.3f}')
            self.log(f'  参考指数水平: {self.reference_index_level:.2f}')
            self.log(
                f'  投资组合价值: {self.get_current_portfolio_value():.2f}, '
                f'现金: {self.broker.getcash():.2f}, 杠杆: {self.leverage:.3f}'
            )
            self.log(f'  当日收益率: {ref_return:.4f} ({ref_return*100:.2f}%)')

        # === 记录用于画图的数据 ===
        self.calculate_current_weights()

        eq_w = self.current_weights.get('EQ', 0.0)# self.getposition(self.equity).size
        fi_w = self.current_weights.get('FI', 0.0)# self.getposition(self.fixed_income).size
        cm_w = self.current_weights.get('CM', 0.0)# self.getposition(self.commodity).size
        cash_w = max(0.0, 1.0 - eq_w - fi_w - cm_w)# self.broker.getcash()

        self.plot_dates.append(self.datas[0].datetime.date(0))
        self.plot_eq_weight.append(eq_w)
        self.plot_fi_weight.append(fi_w)
        self.plot_cm_weight.append(cm_w)
        self.plot_cash_weight.append(cash_w)
        self.plot_krb.append(self.krb_exposure)
    
    def save_weight_change_history(self, filename='weight_change_history1.csv'):
        """保存权重变化历史到CSV文件"""
        if not self.weight_change_history:
            self.log("没有权重变化历史数据可保存")
            return
        
        # 创建DataFrame
        weight_data = []
        for record in self.weight_change_history:
            row = {
                'Date': record['date'],
                'Day_Count': record['day_count'],
                'EQ_Realized_Vol': record['realized_vols']['EQ'],
                'FI_Realized_Vol': record['realized_vols']['FI'],
                'CM_Realized_Vol': record['realized_vols']['CM'],
                'EQ_Multiplier': record['multipliers']['EQ'],
                'FI_Multiplier': record['multipliers']['FI'],
                'CM_Multiplier': record['multipliers']['CM'],
                'EQ_Scaled_Vol': record['scaled_vols']['EQ'],
                'FI_Scaled_Vol': record['scaled_vols']['FI'],
                'CM_Scaled_Vol': record['scaled_vols']['CM'],
                'EQ_Inverse_Weight': record['inverse_weights']['EQ'],
                'FI_Inverse_Weight': record['inverse_weights']['FI'],
                'CM_Inverse_Weight': record['inverse_weights']['CM'],
                'Total_Inverse': record['total_inverse'],
                'EQ_Target': record['target_weights']['EQ'],
                'FI_Target': record['target_weights']['FI'],
                'CM_Target': record['target_weights']['CM'],
                'EQ_Current': record['current_weights']['EQ'],
                'FI_Current': record['current_weights']['FI'],
                'CM_Current': record['current_weights']['CM']
            }
            weight_data.append(row)
        
        # 保存到CSV
        weight_df = pd.DataFrame(weight_data)
        weight_df.to_csv(filename, index=False, encoding='utf-8-sig')
        self.log(f"权重变化历史已保存到: {filename}")
        self.log(f"共记录 {len(weight_data)} 天的权重变化数据")
        
        return weight_df
    
    def stop(self):
        """策略结束时调用"""
        final_value = self.get_current_portfolio_value()
        total_return = (final_value / 1000000.0) - 1
        
        # SP-PRISM指数表现
        ref_total_return = (self.reference_index_level / self.p.base_level) - 1
        
        self.log(f'=== SP-PRISM指数最终结果 ===')
        self.log(f'参考指数水平: {self.reference_index_level:.2f} (收益率: {ref_total_return:.2%})')
        self.log(f'实际投资组合价值: {final_value:.2f} (收益率: {total_return:.2%})')
        self.log(f'最终杠杆: {self.leverage:.3f}')
        self.log(f'策略执行完成，共运行 {self.day_count} 天')
        self.log(f'总交易次数: {len(self.trades)}')
        
        # 保存权重变化历史
        self.save_weight_change_history()
        
        # 统计仓位指示器状态分布
        print(f'\n仓位指示器统计:')
        print(f'  股票趋势 - 上涨天数: {self.up_counts["EQ"]}, 下跌天数: {self.down_counts["EQ"]}')
        print(f'  债券趋势 - 上涨天数: {self.up_counts["FI"]}, 下跌天数: {self.down_counts["FI"]}')
        print(f'  商品趋势 - 上涨天数: {self.up_counts["CM"]}, 下跌天数: {self.down_counts["CM"]}')
        
        # 分析交易结果
        self.analyze_trading_results()

        fig, ax1 = plt.subplots(figsize=(28, 6))

        # === 左轴：仓位 & 现金 ===
        ax1.plot(self.plot_dates, self.plot_eq_weight, label='EQ weight', linewidth=1)
        ax1.plot(self.plot_dates, self.plot_fi_weight, label='FI weight', linewidth=1)
        ax1.plot(self.plot_dates, self.plot_cm_weight, label='CM weight', linewidth=1)
        ax1.plot(self.plot_dates, self.plot_cash_weight, label='Cash weight', linewidth=1)

        ax1.set_ylabel('Portfolio weight')
        ax1.set_ylim(0, max(1.2, max(self.plot_cash_weight)))
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # === 右轴：Krb ===
        ax2 = ax1.twinx()
        ax2.plot(self.plot_dates, self.plot_krb, color='black', linewidth=1, label='Krb')
        ax2.set_ylabel('Krb')
        ax2.set_ylim(0, 1.05)

        # === Krb 图例单独处理 ===
        ax2.legend(loc='upper right')
        plt.title('Daily Portfolio Positions, Cash and Krb')
        plt.tight_layout()
        output_file = r"D:\工作\算法复现\backtrader\权重比较1.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', 
                   edgecolor='none', format='png')
        print(f"图表已保存为: {output_file}")
        plt.close()

def load_data() -> pd.DataFrame:
    # 从表头行读入
    df = pd.read_excel(XLSX_PATH) # , skiprows=3

    # 按最新文件列名重命名为脚本内部标准字段
    rename_map = {
        "Dates": "Date",
        "IVV US Equity": "P_EQ",                       # 股票ETF（IVV）
        "GSG US Equity": "P_CM",                       # 商品ETF（GSG）
        "LQD US Equity": "P_FI",                       # 债券ETF（LQD）
        "US 10Y Treasury Rate": "UST10Y",              # 10Y 国债收益率（%）
        "US 3 Month T Bill Rate": "TBILL3M",           # 3M T-bill（%）
        "US IG Corporate Bond Yield": "CORP",          # IG公司债收益率（%）
        "S&P 500 1 year forward PE": "PE_FWD1Y",       # 标普500 1年前瞻PE
    }
    df = df.rename(columns=rename_map)

    # 丢掉无用列，只保留需要的字段
    keep_cols = ["Date","P_EQ","P_CM","P_FI","UST10Y","TBILL3M","CORP","PE_FWD1Y"]
    available_cols = [c for c in keep_cols if c in df.columns]
    print(f"可用列: {available_cols}")
    
    if len(available_cols) < 4:
        raise ValueError(f"可用数据列不足，需要至少4列，当前只有: {available_cols}")
    
    df = df[available_cols].copy()

    # 基础清洗：设索引为日期、强制数值类型
    df["Date"] = pd.to_datetime(df["Date"])
    print(f"数据时间范围: {df['Date'].min()} 到 {df['Date'].max()}")
    
    df = df.set_index("Date").sort_index()
    
    # 数值类型转换
    for c in ["P_EQ","P_CM","P_FI","UST10Y","TBILL3M","CORP","PE_FWD1Y"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 去重索引和清理无效数据
    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna()
    
    print(f"清理后数据形状: {df.shape}")
    print(f"数据样本:\n{df.head()}")
    
    # 重置索引以便backtrader使用
    df = df.reset_index()
    
    return df
        

def run_realistic_backtest():
    """运行真实交易回测"""
    print("开始SP-PRISM指数真实交易模拟...")
    
    # 创建Cerebro引擎
    cerebro = bt.Cerebro()
    cerebro.broker.set_coc(True)
    cerebro.broker.setcommission(commission=0.0)
    cerebro.broker.set_slippage_perc(perc=0.0)
    # cerebro.addstrategy(RealisticSPPrismStrategy)

    # 添加每日组合收益率分析器
    cerebro.addanalyzer(DailyPortfolioReturn, _name='daily_ret')
    
    # 获取示例数据
    data = load_data()
    # data = create_sample_data()
    
    # 创建数据源
    data_eq = bt.feeds.PandasData(
        dataname=data,
        datetime='Date',
        close='P_EQ',
        volume=None,
        openinterest=None
    )
    
    data_fi = bt.feeds.PandasData(
        dataname=data,
        datetime='Date',
        close='P_FI',
        volume=None,
        openinterest=None
    )
    
    data_cm = bt.feeds.PandasData(
        dataname=data,
        datetime='Date',
        close='P_CM',
        volume=None,
        openinterest=None
    )
    
    data_tbill = bt.feeds.PandasData(
        dataname=data,
        datetime='Date',
        close='TBILL3M',
        volume=None,
        openinterest=None
    )
    
    data_ust10y = bt.feeds.PandasData(
        dataname=data,
        datetime='Date',
        close='UST10Y',
        volume=None,
        openinterest=None
    )
    
    data_corp = bt.feeds.PandasData(
        dataname=data,
        datetime='Date',
        close='CORP',
        volume=None,
        openinterest=None
    )
    
    data_spx = bt.feeds.PandasData(
        dataname=data,
        datetime='Date',
        close='PE_FWD1Y',
        volume=None,
        openinterest=None
    )
    
    # 添加数据源
    cerebro.adddata(data_eq, name='Equity')
    cerebro.adddata(data_fi, name='FixedIncome')
    cerebro.adddata(data_cm, name='Commodity')
    cerebro.adddata(data_tbill, name='TBill')
    cerebro.adddata(data_ust10y, name='UST10Y')
    cerebro.adddata(data_corp, name='CorpYield')
    cerebro.adddata(data_spx, name='SPXPE')
    
    # 添加策略
    cerebro.addstrategy(RealisticSPPrismStrategy)
    
    # 设置初始资金
    cerebro.broker.setcash(1000000.0)
    
    # 设置手续费
    cerebro.broker.setcommission(commission=0.001)
    
    # 运行回测
    print('初始资金: %.2f' % cerebro.broker.getvalue())
    results = cerebro.run()
    print('最终资金: %.2f' % cerebro.broker.getvalue())
    
    return cerebro, results[0]

def analyze_realistic_results(strategy, cerebro):
    """分析真实交易结果"""
    
    # 获取所有历史数据的长度
    portfolio_len = len(strategy.portfolio_value_history)
    cash_len = len(strategy.cash_history)
    leverage_len = len(strategy.leverage_history)
    weight_len = len(strategy.weight_history)
    returns_len = len(strategy.returns_history)
    excess_len = len(strategy.excess_returns)
    gross_len = len(strategy.gross_returns)
    vol_len = len(strategy.volatility_history)
    realized_vol_len = len(strategy.realized_volatility_history)
    date_len = len(strategy.date_history) if hasattr(strategy, 'date_history') else 0
    
    print(f"数据长度检查:")
    print(f"  Portfolio: {portfolio_len}, Cash: {cash_len}, Leverage: {leverage_len}")
    print(f"  Weight: {weight_len}, Returns: {returns_len}")
    print(f"  Excess: {excess_len}, Gross: {gross_len}, Volatility: {vol_len}, RealizedVol: {realized_vol_len}")
    print(f"  Date: {date_len}")
    
    # 找出最短的数组
    lengths = {
        'portfolio': portfolio_len, 'cash': cash_len, 'leverage': leverage_len,
        'weight': weight_len, 'returns': returns_len,
        'volatility': vol_len, 'realized_vol': realized_vol_len, 'date': date_len
    }
    min_key = min(lengths, key=lengths.get)
    min_length = lengths[min_key]
    
    print(f"最短数组: {min_key} (长度: {min_length})")
    print(f"使用数据长度: {min_length}")
    
    if min_length == 0:
        print("警告：没有足够的历史数据用于分析")
        return None
    
    # 检查权重变化历史的长度
    if hasattr(strategy, 'weight_change_history'):
        weight_change_len = len(strategy.weight_change_history)
        print(f"权重变化历史长度: {weight_change_len}")
        if weight_change_len > 0:
            first_date = strategy.weight_change_history[0]['date']
            last_date = strategy.weight_change_history[-1]['date']
            print(f"权重历史日期范围: {first_date} 到 {last_date}")
    
    # 检查策略运行的总天数
    print(f"策略运行总天数: {strategy.day_count}")
    
    # 创建详细的结果DataFrame，确保所有数组长度一致
    weight_data = strategy.weight_history[:min_length]
    vol_data = strategy.volatility_history[:min_length]
    realized_vol_data = strategy.realized_volatility_history[:min_length]
    
    # 获取实际日期数据
    actual_dates = []
    
    # 优先使用每日记录的日期历史
    if hasattr(strategy, 'date_history') and strategy.date_history:
        actual_dates = [date for date in strategy.date_history[:min_length] if date is not None]
        print(f"从日期历史获取到 {len(actual_dates)} 个有效日期")
    elif hasattr(strategy, 'weight_change_history') and strategy.weight_change_history:
        # 从权重变化历史中获取实际日期
        actual_dates = [record['date'] for record in strategy.weight_change_history[:min_length] if record['date'] is not None]
        print(f"从权重历史获取到 {len(actual_dates)} 个有效日期")
    
    # 如果日期数量不够，补充日期
    if len(actual_dates) < min_length:
        if actual_dates:
            last_date = actual_dates[-1]
            print(f"补充日期：从 {last_date} 开始补充 {min_length - len(actual_dates)} 天")
            for i in range(len(actual_dates), min_length):
                last_date = last_date + pd.Timedelta(days=1)
                actual_dates.append(last_date)
        else:
            # 如果没有有效日期，使用默认范围
            print(f"使用默认日期范围，长度: {min_length}")
            actual_dates = pd.date_range('2006-07-21', periods=min_length, freq='D').tolist()
    
    # 确保日期列表长度正确
    actual_dates = actual_dates[:min_length]
    
    # 显示实际使用的日期范围
    if actual_dates:
        print(f"可视化日期范围: {actual_dates[0]} 到 {actual_dates[-1]}")
        print(f"可视化数据点数: {len(actual_dates)}")
    
    # 确保所有指数历史数据的长度
    ref_index_data = (strategy.reference_index_history + [strategy.reference_index_level] * min_length)[:min_length]
    ref_gross_ret_data = (strategy.ref_gross_ret_history + [0] * min_length)[:min_length]
    ref_excess_ret_data = (strategy.ref_excess_ret_history + [0] * min_length)[:min_length]
    
    # 获取杠杆和Krb数据
    leverage_data = strategy.leverage_history[:min_length]
    krb_data = (strategy.krb_history + [1.0] * min_length)[:min_length]
    
    value_prev = (
        np.array(strategy.portfolio_value_history[:min_length-1])
        + np.array(strategy.cash_history[:min_length-1])
    )

    value_curr = (
        np.array(strategy.portfolio_value_history[1:min_length+1])
        + np.array(strategy.cash_history[1:min_length+1])
    )

    daily_return = value_curr / value_prev - 1
    daily_return = np.append(daily_return, 0)
    # print(len(daily_return))
    # print(min_length)

    results_df = pd.DataFrame({
        'Date': actual_dates,
        'Portfolio_Value': strategy.portfolio_value_history[:min_length],
        'Cash': strategy.cash_history[:min_length],
        'Leverage': leverage_data,
        'Krb_Exposure': krb_data,  # Krb系数
        'EQ_Weight': [w['EQ'] for w in weight_data],
        'FI_Weight': [w['FI'] for w in weight_data],
        'CM_Weight': [w['CM'] for w in weight_data],
        # 权重乘以杠杆倍数的值（实际投资权重）
        'EQ_Weight_Leverage': [w['EQ'] * lev for w, lev in zip(weight_data, leverage_data)],
        'FI_Weight_Leverage': [w['FI'] * lev for w, lev in zip(weight_data, leverage_data)],
        'CM_Weight_Leverage': [w['CM'] * lev for w, lev in zip(weight_data, leverage_data)],
        'Total_Weight_Leverage': [(w['EQ'] + w['FI'] + w['CM']) * lev for w, lev in zip(weight_data, leverage_data)],
        'Daily_Return': strategy.returns_history[:min_length],
        'Daily_Return1': daily_return,
        'Portfolio_Volatility': vol_data,  # 投资组合波动率
        'Realized_Volatility': realized_vol_data,  # 实现波动率
        # SP-PRISM指数数据（使用历史数据）
        'Reference_Index_Level': ref_index_data,  # 参考指数水平（历史）
        'Ref_Gross_Ret': ref_gross_ret_data,  # 参考指数总收益
        'Ref_Excess_Ret': ref_excess_ret_data,  # 参考指数超额收益
        # 保留兼容性的字段
        'Excess_Returns': (strategy.excess_returns + [0] * min_length)[:min_length],
        'Gross_Returns': (strategy.gross_returns + [0] * min_length)[:min_length]
    })
    
    # 计算现金比例
    results_df['Cash_Ratio'] = results_df['Cash'] / results_df['Portfolio_Value']
    
    # 计算性能指标
    total_return = (results_df['Portfolio_Value'].iloc[-1] / results_df['Portfolio_Value'].iloc[0]) - 1
    annual_return = (1 + total_return) ** (252 / len(results_df)) - 1
    
    # 计算波动率
    daily_returns = results_df['Daily_Return'].dropna()
    volatility = daily_returns.std() * np.sqrt(252)
    
    # 分析波动率差异
    print(f"\n波动率分析:")
    print(f"  理论投资组合波动率(平均): {results_df['Portfolio_Volatility'].mean():.4f}")
    print(f"  实际实现波动率: {volatility:.4f}")
    print(f"  波动率差异: {abs(results_df['Portfolio_Volatility'].mean() - volatility):.4f}")
    print(f"  差异比例: {abs(results_df['Portfolio_Volatility'].mean() - volatility)/results_df['Portfolio_Volatility'].mean()*100:.1f}%")
    
    # 分析现金权重影响
    avg_cash_ratio = results_df['Cash_Ratio'].mean()
    print(f"  平均现金比例: {avg_cash_ratio:.1%}")
    print(f"  平均投资权重: {1-avg_cash_ratio:.1%}")
    
    # 分析权重执行情况
    avg_eq_weight = results_df['EQ_Weight'].mean()
    avg_fi_weight = results_df['FI_Weight'].mean()
    avg_cm_weight = results_df['CM_Weight'].mean()
    print(f"  平均实际权重: EQ={avg_eq_weight:.3f}, FI={avg_fi_weight:.3f}, CM={avg_cm_weight:.3f}")
    print(f"  实际权重总和: {avg_eq_weight + avg_fi_weight + avg_cm_weight:.3f}")
    
    # 计算考虑现金权重的理论波动率
    if len(results_df) > 0:
        # 获取平均资产波动率（简化计算）
        avg_asset_vols = {'EQ': 0.20, 'FI': 0.08, 'CM': 0.15}  # 典型值
        theoretical_vol_with_cash = np.sqrt(
            (avg_eq_weight * avg_asset_vols['EQ']) ** 2 +
            (avg_fi_weight * avg_asset_vols['FI']) ** 2 +
            (avg_cm_weight * avg_asset_vols['CM']) ** 2 
        )
        print(f"  考虑现金权重的理论波动率: {theoretical_vol_with_cash:.4f}")
        print(f"  实际vs理论(含现金)差异: {abs(volatility - theoretical_vol_with_cash):.4f}")
    
    # 计算夏普比率
    risk_free_rate = 0.02
    sharpe_ratio = (annual_return - risk_free_rate) / volatility if volatility > 0 else 0
    
    # 计算最大回撤
    cumulative = (1 + daily_returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    
    # 计算杠杆统计
    avg_leverage = results_df['Leverage'].mean()
    max_leverage = results_df['Leverage'].max()
    
    # 计算SP-PRISM指数的表现
    ref_total_return = (strategy.reference_index_level / strategy.p.base_level) - 1
    
    print("\n" + "="*80)
    print("SP-PRISM指数真实交易结果分析")
    print("="*80)
    
    print(f"\nSP-PRISM指数表现:")
    print(f"  参考指数收益率: {ref_total_return:.2%}")
    print(f"  参考指数最终水平: {strategy.reference_index_level:.2f}")
    
    print(f"\n实际投资组合表现:")
    print(f"  总收益率: {total_return:.2%}")
    print(f"  年化收益率: {annual_return:.2%}")
    print(f"  年化波动率: {volatility:.2%}")
    print(f"  夏普比率: {sharpe_ratio:.3f}")
    print(f"  最大回撤: {max_drawdown:.2%}")
    print(f"  最终投资组合价值: {results_df['Portfolio_Value'].iloc[-1]:.2f}")
    
    print(f"\n杠杆和交易统计:")
    print(f"  平均杠杆: {avg_leverage:.3f}")
    print(f"  最大杠杆: {max_leverage:.3f}")
    print(f"  总交易次数: {len(strategy.trades)}")
    
    print(f"\nSP-PRISM算法统计:")
    print(f"  仓位指示器状态:")
    print(f"    股票: 上涨{strategy.up_counts['EQ']}天, 下跌{strategy.down_counts['EQ']}天, 当前仓位{strategy.position_indicators['EQ']}")
    print(f"    债券: 上涨{strategy.up_counts['FI']}天, 下跌{strategy.down_counts['FI']}天, 当前仓位{strategy.position_indicators['FI']}")
    print(f"    商品: 上涨{strategy.up_counts['CM']}天, 下跌{strategy.down_counts['CM']}天, 当前仓位{strategy.position_indicators['CM']}")
    print(f"  当前波动率乘数: EQ={strategy.multipliers['EQ']:.2f}, FI={strategy.multipliers['FI']:.2f}, CM={strategy.multipliers['CM']:.2f}")
    print(f"  最终权重配置: EQ={strategy.target_weights['EQ']:.3f}, FI={strategy.target_weights['FI']:.3f}, CM={strategy.target_weights['CM']:.3f}")
    
    # 计算断路器激活次数
    breaker_count = sum(1 for i in range(len(strategy.gross_returns)) 
                       if i < len(strategy.excess_returns) and 
                       strategy.gross_returns[i] != strategy.excess_returns[i])
    print(f"  断路器激活次数: {breaker_count}")
    print(f"  风险控制调整次数: {strategy.day_count // 7}")  # 每周检查一次
    
    # 保存交易记录
    if strategy.trades:
        trades_df = pd.DataFrame(strategy.trades)
        trades_df.to_csv('sp_prism_trades1.csv', index=False)
        print(f"交易记录已保存到: sp_prism_trades.csv")
    
    # 保存权重变化历史
    if hasattr(strategy, 'weight_change_history') and strategy.weight_change_history:
        weight_df = strategy.save_weight_change_history('sp_prism_weight_changes1.csv')
        print(f"\n权重变化历史已保存到: sp_prism_weight_changes.csv")
        print(f"权重变化数据包含 {len(weight_df)} 天的详细记录")
    
    # 添加累计收益列到results_df
    initial_portfolio_value = results_df['Portfolio_Value'].iloc[0]
    results_df['Cumulative_Return'] = results_df['Portfolio_Value'] / initial_portfolio_value
    
    # 计算前四步Final weight模拟组合市值曲线
    print(f"\n=== 计算前四步Final weight模拟组合市值曲线 ===")
    simulated_portfolio_values = calculate_simulated_portfolio_curve(results_df, strategy)
    results_df['Simulated_Portfolio_Value'] = simulated_portfolio_values
    results_df['Simulated_Cumulative_Return'] = results_df['Simulated_Portfolio_Value'] / initial_portfolio_value
    
    # 保存完整的结果数据（包含累计收益和模拟组合）
    results_df.to_csv('sp_prism_realistic_results1.csv', index=False, encoding='utf-8-sig')
    print(f"\n完整结果已保存到: sp_prism_realistic_results.csv (包含累计收益列和模拟组合)")
    
    # 单独保存Final weight模拟组合市值数据
    save_simulated_portfolio_data(results_df)
    
    # 保存波动率计算结果
    save_volatility_results(results_df, strategy)
    
    return results_df

def save_volatility_results(results_df, strategy, filename='sp_prism_volatility_analysis3.csv'):
    """保存波动率计算结果到CSV文件"""
    print(f"\n=== 保存波动率分析结果 ===")
    
    # 创建波动率分析数据
    volatility_data = []
    
     # ===== 从 analyzer 取“每日组合收益率”并按日期对齐 =====
    analyzer_ret_map = {}
    analyzer_val_map = {}

    try:
        # strategy.analyzers.daily_ret 是你 addanalyzer(_name='daily_ret') 对应的名字
        daily_ret_analysis = strategy.analyzers.daily_ret.get_analysis()
        # daily_ret_analysis: {'dates': [...], 'values': [...], 'returns': [...]}
        for d, r, v in zip(daily_ret_analysis.get('dates', []),
                          daily_ret_analysis.get('returns', []),
                          daily_ret_analysis.get('values', [])):
            analyzer_ret_map[d] = float(r)
            analyzer_val_map[d] = float(v)
    except Exception as e:
        print(f"[WARN] 无法从 analyzer 读取 daily_ret: {e}")

    # 建立按日期对齐的权重记录映射，避免索引错位
    weight_map = {}
    if hasattr(strategy, "weight_change_history") and strategy.weight_change_history:
        for rec in strategy.weight_change_history:
            d = rec.get("date")
            if d is None:
                continue
            try:
                key = pd.to_datetime(d).date()
            except Exception:
                try:
                    key = pd.to_datetime(str(d)).date()
                except Exception:
                    key = d
            weight_map[key] = rec
    min_length = len(results_df)
    for i in range(min_length):
        # 获取“同日”的权重变化记录（按日期对齐，不用索引）
        try:
            dkey = pd.to_datetime(results_df["Date"].iloc[i]).date()
            weight_record = weight_map.get(dkey)
        except Exception:
            weight_record = None
        
        row = {
            'Date': results_df['Date'].iloc[i],
            'Day_Count': i + 1,
            
            # SP-PRISM核心指标
            'Reference_Index_Level': results_df['Reference_Index_Level'].iloc[i],  # 参考指数水平
            'Ref_Gross_Ret': results_df['Ref_Gross_Ret'].iloc[i],  # 参考指数总收益
            'Ref_Excess_Ret': results_df['Ref_Excess_Ret'].iloc[i],  # 参考指数超额收益
            
            # 投资组合表现
            'Portfolio_Value': results_df['Portfolio_Value'].iloc[i],
            'Cumulative_Return': results_df['Cumulative_Return'].iloc[i],  # 累计收益倍数
            'Daily_Return': results_df['Daily_Return'].iloc[i],
            
            # 波动率分析（参考enhanced中的VOL_EQ, VOL_FI, VOL_CM）
            'Portfolio_Volatility_Theoretical': results_df['Portfolio_Volatility'].iloc[i],
            'Portfolio_Volatility_Realized': results_df['Realized_Volatility'].iloc[i],
            
            # 权重配置（参考enhanced中的W_EQ, W_FI, W_CM）
            'W_EQ': results_df['EQ_Weight'].iloc[i],
            'W_FI': results_df['FI_Weight'].iloc[i],
            'W_CM': results_df['CM_Weight'].iloc[i],
            'Cash_Weight': 1.0 - (results_df['EQ_Weight'].iloc[i] + 
                                 results_df['FI_Weight'].iloc[i] + 
                                 results_df['CM_Weight'].iloc[i]),
            
            # 杠杆和实际投资信息
            'Leverage_Ratio': results_df['Leverage'].iloc[i],
            'Investment_Weight_Total': (results_df['EQ_Weight'].iloc[i] + 
                                      results_df['FI_Weight'].iloc[i] + 
                                      results_df['CM_Weight'].iloc[i]),
            'Cash': results_df['Cash'].iloc[i],
            'Krb_Exposure': results_df['Krb_Exposure'].iloc[i] if 'Krb_Exposure' in results_df.columns else None,
            'Daily_Return_Analyzer': analyzer_ret_map.get(dkey, np.nan),
            'Portfolio_Value_Analyzer': analyzer_val_map.get(dkey, np.nan),
        }
        
        # 如果有权重变化记录，添加详细的波动率和乘数信息（参考enhanced中的VOL_*, Mult_*）
        if weight_record:
            row.update({
                # 资产波动率（参考enhanced中的VOL_EQ, VOL_FI, VOL_CM）
                'VOL_EQ': weight_record['realized_vols']['EQ'],
                'VOL_FI': weight_record['realized_vols']['FI'],
                'VOL_CM': weight_record['realized_vols']['CM'],

                # 波动率乘数（参考enhanced中的Mult_EQ, Mult_FI, Mult_CM）
                'Mult_EQ': weight_record['multipliers']['EQ'],
                'Mult_FI': weight_record['multipliers']['FI'],
                'Mult_CM': weight_record['multipliers']['CM'],

                # 原始乘数（未平滑）
                'InitMult_EQ': weight_record.get('init_multipliers', {}).get('EQ', 1.0),
                'InitMult_FI': weight_record.get('init_multipliers', {}).get('FI', 1.0),
                'InitMult_CM': weight_record.get('init_multipliers', {}).get('CM', 1.0),

                # 缩放后波动率（参考enhanced中的ScaledVol_EQ, ScaledVol_FI）
                'ScaledVol_EQ': weight_record['scaled_vols']['EQ'],
                'ScaledVol_FI': weight_record['scaled_vols']['FI'],
                'ScaledVol_CM': weight_record['scaled_vols']['CM'],
                
                # 逆波动率权重（用于权重计算的中间值）
                'InvVol_EQ': weight_record['inverse_weights']['EQ'],
                'InvVol_FI': weight_record['inverse_weights']['FI'],
                'InvVol_CM': weight_record['inverse_weights']['CM'],
                'InvVol_Total': weight_record['total_inverse'],
            })
        else:
            # 如果没有权重记录，填入默认值
            row.update({
                'VOL_EQ': 0.20, 'VOL_FI': 0.08, 'VOL_CM': 0.15,
                'Mult_EQ': 1.0, 'Mult_FI': 1.0, 'Mult_CM': 1.0,
                'InitMult_EQ': 1.0, 'InitMult_FI': 1.0, 'InitMult_CM': 1.0,
                'ScaledVol_EQ': 0.20, 'ScaledVol_FI': 0.08, 'ScaledVol_CM': 0.15,
                'InvVol_EQ': 0.0, 'InvVol_FI': 0.0, 'InvVol_CM': 0.0,
                'InvVol_Total': 0.0,
            })

        # 断路器是否使用（按天，优先使用与原始乘数同源的记录）
        if weight_record and 'breaker_active' in weight_record:
            row['Breaker_Active'] = bool(weight_record['breaker_active'])
        elif hasattr(strategy, 'breaker_history') and i < len(strategy.breaker_history):
            row['Breaker_Active'] = bool(strategy.breaker_history[i])
        else:
            row['Breaker_Active'] = False
        
        volatility_data.append(row)
    
    # 创建DataFrame并保存
    volatility_df = pd.DataFrame(volatility_data)
    # 保存CSV
    volatility_df.to_csv(filename, index=False, encoding='utf-8-sig')

    # 绘制“断路器”使用情况图（0/1 序列）
    try:
        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot(volatility_df['Date'], volatility_df['Breaker_Active'].astype(int), drawstyle='steps-post', label='Breaker Active (0/1)')
        ax.set_title('断路器使用情况（按日）')
        ax.set_ylabel('Active')
        ax.set_yticks([0, 1])
        ax.set_ylim(-0.2, 1.2)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        out_png = 'sp_prism_breaker_usage.png'
        fig.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        print(f"断路器使用情况图已保存：{out_png}")
    except Exception as e:
        print(f"绘制断路器使用情况图失败: {e}")
    
    print(f"波动率分析结果已保存到: {filename}")
    print(f"包含 {len(volatility_data)} 天的详细波动率数据")
    
    # 计算并保存波动率统计摘要
    summary_filename = 'sp_prism_volatility_summary.txt'
    with open(summary_filename, 'w', encoding='utf-8') as f:
        f.write("SP-PRISM策略完整分析摘要 (简化方法)\n")
        f.write("=" * 80 + "\n\n")
        f.write("计算方法说明:\n")
        f.write("- 参考指数: 基于当前权重 × 各资产当日收益率\n")
        f.write("- 资产收益率: (今日收盘价/昨日收盘价) - 1\n")
        f.write("- 投资组合收益: Σ(权重_i × 收益率_i) + 现金权重 × 现金收益率\n")
        f.write("- 指数更新: 前一日水平 × (1 + 当日收益率)\n\n")
        
        # 基础统计
        f.write(f"分析期间: {volatility_df['Date'].iloc[0]} 到 {volatility_df['Date'].iloc[-1]}\n")
        f.write(f"总天数: {len(volatility_df)}\n")
        f.write(f"目标波动率: 15.0%\n\n")
        
        # SP-PRISM指数表现
        ref_index_start = volatility_df['Reference_Index_Level'].iloc[0]
        ref_index_end = volatility_df['Reference_Index_Level'].iloc[-1]
        
        ref_total_return = (ref_index_end / ref_index_start) - 1
        
        f.write("SP-PRISM指数表现:\n")
        f.write(f"  参考指数 (Ref_Index_Level):\n")
        f.write(f"    起始水平: {ref_index_start:.2f}\n")
        f.write(f"    最终水平: {ref_index_end:.2f}\n")
        f.write(f"    总收益率: {ref_total_return:.2%}\n\n")
        
        # 实际投资组合表现
        portfolio_start = volatility_df['Portfolio_Value'].iloc[0]
        portfolio_end = volatility_df['Portfolio_Value'].iloc[-1]
        portfolio_return = (portfolio_end / portfolio_start) - 1
        cumulative_return = volatility_df['Cumulative_Return'].iloc[-1]
        
        f.write("实际投资组合表现:\n")
        f.write(f"  起始价值: {portfolio_start:.2f}\n")
        f.write(f"  最终价值: {portfolio_end:.2f}\n")
        f.write(f"  累计收益倍数: {cumulative_return:.4f}x\n")
        f.write(f"  总收益率: {portfolio_return:.2%}\n\n")
        
        # 波动率统计
        theoretical_mean = volatility_df['Portfolio_Volatility_Theoretical'].mean()
        realized_mean = volatility_df['Portfolio_Volatility_Realized'].mean()
        theoretical_std = volatility_df['Portfolio_Volatility_Theoretical'].std()
        realized_std = volatility_df['Portfolio_Volatility_Realized'].std()
        
        f.write("波动率统计:\n")
        f.write(f"  理论波动率(平均): {theoretical_mean:.4f} ± {theoretical_std:.4f}\n")
        f.write(f"  实现波动率(平均): {realized_mean:.4f} ± {realized_std:.4f}\n")
        f.write(f"  与目标差异(理论): {abs(theoretical_mean - 0.15):.4f}\n")
        f.write(f"  与目标差异(实现): {abs(realized_mean - 0.15):.4f}\n")
        f.write(f"  理论vs实现差异: {abs(theoretical_mean - realized_mean):.4f}\n\n")
        
        # 资产波动率统计（参考enhanced中的VOL_EQ, VOL_FI, VOL_CM）
        avg_vol_eq = volatility_df['VOL_EQ'].mean()
        avg_vol_fi = volatility_df['VOL_FI'].mean()
        avg_vol_cm = volatility_df['VOL_CM'].mean()
        
        f.write("资产波动率统计 (VOL_*):\n")
        f.write(f"  股票波动率 (VOL_EQ): {avg_vol_eq:.4f}\n")
        f.write(f"  债券波动率 (VOL_FI): {avg_vol_fi:.4f}\n")
        f.write(f"  商品波动率 (VOL_CM): {avg_vol_cm:.4f}\n\n")
        
        # 波动率乘数统计（参考enhanced中的Mult_EQ, Mult_FI, Mult_CM）
        avg_mult_eq = volatility_df['Mult_EQ'].mean()
        avg_mult_fi = volatility_df['Mult_FI'].mean()
        avg_mult_cm = volatility_df['Mult_CM'].mean()
        
        f.write("波动率乘数统计 (Mult_*):\n")
        f.write(f"  股票乘数 (Mult_EQ): {avg_mult_eq:.4f}\n")
        f.write(f"  债券乘数 (Mult_FI): {avg_mult_fi:.4f}\n")
        f.write(f"  商品乘数 (Mult_CM): {avg_mult_cm:.4f}\n\n")
        
        # 权重统计（参考enhanced中的W_EQ, W_FI, W_CM）
        avg_eq = volatility_df['W_EQ'].mean()
        avg_fi = volatility_df['W_FI'].mean()
        avg_cm = volatility_df['W_CM'].mean()
        avg_cash = volatility_df['Cash_Weight'].mean()
        avg_leverage = volatility_df['Leverage_Ratio'].mean()
        
        f.write("权重和杠杆统计 (W_*):\n")
        f.write(f"  平均权重 - 股票(W_EQ): {avg_eq:.3f}, 债券(W_FI): {avg_fi:.3f}, 商品(W_CM): {avg_cm:.3f}, 现金: {avg_cash:.3f}\n")
        f.write(f"  平均杠杆倍数: {avg_leverage:.3f}\n")
        f.write(f"  平均投资权重总和: {avg_eq + avg_fi + avg_cm:.3f}\n\n")
        
        
        # 收益率统计
        avg_ref_gross_ret = volatility_df['Ref_Gross_Ret'].mean()
        avg_ref_excess_ret = volatility_df['Ref_Excess_Ret'].mean()
        avg_daily_ret = volatility_df['Daily_Return'].mean()
        
        f.write("收益率统计:\n")
        f.write(f"  参考指数日均总收益 (Ref_Gross_Ret): {avg_ref_gross_ret:.6f} ({avg_ref_gross_ret*252:.2%} 年化)\n")
        f.write(f"  参考指数日均超额收益 (Ref_Excess_Ret): {avg_ref_excess_ret:.6f} ({avg_ref_excess_ret*252:.2%} 年化)\n")
        f.write(f"  实际投资组合日均收益: {avg_daily_ret:.6f} ({avg_daily_ret*252:.2%} 年化)\n")
    
    print(f"波动率统计摘要已保存到: {summary_filename}")
    
    # 输出文件内容摘要
    print(f"\n波动率CSV文件包含以下字段（对应enhanced文件）:")
    print(f"  日期和基础信息:")
    print(f"    - Date, Day_Count")
    print(f"  SP-PRISM核心指标:")
    print(f"    - Reference_Index_Level (参考指数水平)")
    print(f"    - Ref_Gross_Ret (参考指数总收益)")
    print(f"    - Ref_Excess_Ret (参考指数超额收益)")
    print(f"  投资组合表现:")
    print(f"    - Portfolio_Value (投资组合价值)")
    print(f"    - Cumulative_Return (累计收益倍数)")
    print(f"    - Daily_Return (每日收益率)")
    print(f"    - Cash (现金)")
    print(f"  波动率分析:")
    print(f"    - Portfolio_Volatility_Theoretical (理论波动率)")
    print(f"    - Portfolio_Volatility_Realized (实现波动率)")
    print(f"    - VOL_EQ, VOL_FI, VOL_CM (各资产波动率, 对应enhanced)")
    print(f"  波动率乘数 (对应enhanced中的Mult_*):")
    print(f"    - Mult_EQ, Mult_FI, Mult_CM")
    print(f"    - ScaledVol_EQ, ScaledVol_FI, ScaledVol_CM (缩放后波动率)")
    print(f"  权重配置 (对应enhanced中的W_*):")
    print(f"    - W_EQ, W_FI, W_CM (资产权重)")
    print(f"    - Cash_Weight (现金权重)")
    print(f"    - InvVol_* (逆波动率权重)")
    print(f"  杠杆信息:")
    print(f"    - Leverage_Ratio, Investment_Weight_Total")
    
    return volatility_df

def save_simulated_portfolio_data(results_df):
    """单独保存Final weight模拟组合市值数据"""
    print(f"\n=== 保存Final weight模拟组合市值数据 ===")
    
    # 创建模拟组合数据
    simulated_data = []
    
    for i in range(len(results_df)):
        row = {
            'Date': results_df['Date'].iloc[i],
            'Day_Count': i + 1,
            
            # 模拟组合价值数据
            'Simulated_Portfolio_Value': results_df['Simulated_Portfolio_Value'].iloc[i],
            'Simulated_Cumulative_Return': results_df['Simulated_Cumulative_Return'].iloc[i],
            
            # 实际投资组合对比数据
            'Actual_Portfolio_Value': results_df['Portfolio_Value'].iloc[i],
            'Actual_Cumulative_Return': results_df['Cumulative_Return'].iloc[i],
            
            # 权重数据（用于分析）
            'EQ_Weight': results_df['EQ_Weight'].iloc[i],
            'FI_Weight': results_df['FI_Weight'].iloc[i],
            'CM_Weight': results_df['CM_Weight'].iloc[i],
            'Cash_Weight': 1.0 - (results_df['EQ_Weight'].iloc[i] + 
                                 results_df['FI_Weight'].iloc[i] + 
                                 results_df['CM_Weight'].iloc[i]),
            
            # 收益率数据
            'Daily_Return': results_df['Daily_Return'].iloc[i],
            'Excess_Returns': results_df['Excess_Returns'].iloc[i],
            'Gross_Returns': results_df['Gross_Returns'].iloc[i],
            
            # SP-PRISM指数数据
            'Reference_Index_Level': results_df['Reference_Index_Level'].iloc[i],
            'Ref_Gross_Ret': results_df['Ref_Gross_Ret'].iloc[i],
            'Ref_Excess_Ret': results_df['Ref_Excess_Ret'].iloc[i],
            
            # 杠杆
            'Leverage': results_df['Leverage'].iloc[i],
        }
        simulated_data.append(row)
    
    # 创建DataFrame并保存
    simulated_df = pd.DataFrame(simulated_data)
    filename = 'sp_prism_simulated_portfolio_data1.csv'
    simulated_df.to_csv(filename, index=False, encoding='utf-8-sig')
    
    print(f"Final weight模拟组合市值数据已保存到: {filename}")
    print(f"包含 {len(simulated_data)} 天的详细数据")
     
    return simulated_df

def calculate_simulated_portfolio_curve(results_df, strategy):
    """计算前四步Final weight模拟组合市值曲线"""
    print("开始计算前四步Final weight模拟组合市值曲线...")
    
    # 获取数据长度
    data_length = len(results_df)
    simulated_values = []
    
    # 初始价值
    initial_value = results_df['Portfolio_Value'].iloc[0]
    current_simulated_value = initial_value
    
    # 获取价格数据（从策略中获取）
    equity_prices = []
    fi_prices = []
    cm_prices = []
    cash_rates = []
    
    # 从策略的历史数据中获取价格信息
    # 获取策略中实际可用的数据长度
    equity_len = len(strategy.equity.close)
    fi_len = len(strategy.fixed_income.close)
    cm_len = len(strategy.commodity.close)
    tbill_len = len(strategy.tbill.close)
    
    print(f"数据长度检查: 结果数据={data_length}, 股票={equity_len}, 债券={fi_len}, 商品={cm_len}, 国库券={tbill_len}")
    
    # 使用实际可用的最小长度
    min_data_len = min(data_length, equity_len, fi_len, cm_len, tbill_len)
    print(f"使用数据长度: {min_data_len}")
    
    for i in range(min_data_len):
        try:
            # 安全地获取价格数据
            equity_prices.append(strategy.equity.close[i])
            fi_prices.append(strategy.fixed_income.close[i])
            cm_prices.append(strategy.commodity.close[i])
            cash_rates.append(strategy.tbill.close[i] / 100 if strategy.tbill.close[i] > 0 else 0.02)
        except (IndexError, AttributeError) as e:
            print(f"获取价格数据时出错 (i={i}): {e}")
            # 使用默认值或前一个值
            equity_prices.append(equity_prices[-1] if equity_prices else 100)
            fi_prices.append(fi_prices[-1] if fi_prices else 100)
            cm_prices.append(cm_prices[-1] if cm_prices else 100)
            cash_rates.append(0.02)
    
    # 如果数据长度不足，用最后一个值填充
    while len(equity_prices) < data_length:
        equity_prices.append(equity_prices[-1] if equity_prices else 100)
        fi_prices.append(fi_prices[-1] if fi_prices else 100)
        cm_prices.append(cm_prices[-1] if cm_prices else 100)
        cash_rates.append(0.02)
    
    # 计算模拟组合价值
    for i in range(data_length):
        if i == 0:
            # 第一天，使用初始价值
            simulated_values.append(current_simulated_value)
        else:
            # 获取前四步计算出的Final weight（目标权重）
            final_weight_eq = results_df['EQ_Weight'].iloc[i]
            final_weight_fi = results_df['FI_Weight'].iloc[i]
            final_weight_cm = results_df['CM_Weight'].iloc[i]
            
            # 计算现金权重
            cash_weight = 1.0 - (final_weight_eq + final_weight_fi + final_weight_cm)
            cash_weight = max(0.0, cash_weight)
            
            # 安全地计算各资产当日收益率
            try:
                ret_eq = (equity_prices[i] / equity_prices[i-1]) - 1 if equity_prices[i-1] > 0 else 0
                ret_fi = (fi_prices[i] / fi_prices[i-1]) - 1 if fi_prices[i-1] > 0 else 0
                ret_cm = (cm_prices[i] / cm_prices[i-1]) - 1 if cm_prices[i-1] > 0 else 0
                ret_cash = (1 + cash_rates[i]) ** (1/252) - 1
            except (IndexError, ZeroDivisionError) as e:
                print(f"计算收益率时出错 (i={i}): {e}")
                ret_eq = ret_fi = ret_cm = ret_cash = 0
            
            # 计算模拟组合当日收益率
            simulated_portfolio_return = (final_weight_eq * ret_eq + 
                                        final_weight_fi * ret_fi + 
                                        final_weight_cm * ret_cm + 
                                        cash_weight * ret_cash)
            
            # 更新模拟组合价值
            current_simulated_value *= (1.0 + simulated_portfolio_return)
            simulated_values.append(current_simulated_value)
    
    # 计算模拟组合的统计信息
    simulated_total_return = (simulated_values[-1] / simulated_values[0]) - 1
    actual_total_return = (results_df['Portfolio_Value'].iloc[-1] / results_df['Portfolio_Value'].iloc[0]) - 1
    
    print(f"模拟组合统计:")
    print(f"  初始价值: {simulated_values[0]:.2f}")
    print(f"  最终价值: {simulated_values[-1]:.2f}")
    print(f"  模拟组合总收益率: {simulated_total_return:.2%}")
    print(f"  实际组合总收益率: {actual_total_return:.2%}")
    print(f"  收益率差异: {abs(simulated_total_return - actual_total_return):.2%}")
    
    return simulated_values

def plot_realistic_results(results_df):
    """绘制真实交易结果图表"""
    try:
        fig, axes = plt.subplots(3, 2, figsize=(28, 18))  # 恢复为3行2列
        fig.suptitle('SP-PRISM指数真实交易结果', fontsize=18, fontweight='bold')
        plt.subplots_adjust(hspace=0.3, wspace=0.25)  # 调整子图间距
        
        # 子图1: 投资组合价值和现金比例
        ax1 = axes[0, 0]
        
        # 左轴：投资组合价值
        color1 = 'tab:blue'
        ax1.set_xlabel('日期')
        ax1.set_ylabel('投资组合价值', color=color1)
        line1 = ax1.plot(results_df['Date'], results_df['Portfolio_Value'], 
                        color=color1, linewidth=2, label='投资组合价值')
        ax1.tick_params(axis='y', labelcolor=color1)
        
        # 右轴：现金比例
        ax1_right = ax1.twinx()
        color2 = 'tab:orange'
        ax1_right.set_ylabel('现金比例', color=color2)
        line2 = ax1_right.plot(results_df['Date'], results_df['Cash_Ratio'], 
                              color=color2, linewidth=2, alpha=0.8, label='现金比例')
        ax1_right.tick_params(axis='y', labelcolor=color2)
        
        # 合并图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_right.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
        
        ax1.set_title('投资组合价值与现金比例', fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)  # 旋转x轴标签
        
        # 子图2: 现金变化
        ax2 = axes[0, 1]
        ax2.plot(results_df['Date'], results_df['Cash'], linewidth=1, color='green')
        ax2.set_title('现金变化', fontsize=14)
        ax2.set_ylabel('现金')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
        
        # 子图3: 杠杆倍数 + Krb 系数
        ax3 = axes[1, 0]
        
        ax3.plot(results_df['Date'], results_df['Leverage'], 
                color='tab:blue', linewidth=2, label='杠杆倍数')
        ax3.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='杠杆=1.0基准线')
        
        # 添加统计线
        avg_leverage = results_df['Leverage'].mean()
        ax3.axhline(y=avg_leverage, color='orange', linestyle=':', alpha=0.8, 
                   label=f'平均杠杆: {avg_leverage:.3f}')

        # Krb 系数曲线（右轴）
        if 'Krb_Exposure' in results_df.columns:
            ax3_right = ax3.twinx()
            ax3_right.plot(results_df['Date'], results_df['Krb_Exposure'],
                           color='purple', linewidth=1.5, alpha=0.7, label='Krb系数')
            ax3_right.set_ylabel('Krb系数')
            lines1, labels1 = ax3.get_legend_handles_labels()
            lines2, labels2 = ax3_right.get_legend_handles_labels()
            ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=8)
        else:
            ax3.legend(fontsize=8)
        
        ax3.set_xlabel('日期')
        ax3.set_ylabel('杠杆倍数')
        ax3.set_title('杠杆倍数与 Krb 系数', fontsize=14)
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='x', rotation=45)
        
        # 子图4: 资产配置权重
        ax4 = axes[1, 1]
        
        # 绘制权重的面积图
        ax4.fill_between(results_df['Date'], 0, results_df['EQ_Weight'], 
                        alpha=0.6, label='股票', color='steelblue')
        ax4.fill_between(results_df['Date'], results_df['EQ_Weight'], 
                        results_df['EQ_Weight'] + results_df['FI_Weight'], 
                        alpha=0.6, label='债券', color='lightcoral')
        ax4.fill_between(results_df['Date'], 
                        results_df['EQ_Weight'] + results_df['FI_Weight'],
                        results_df['EQ_Weight'] + results_df['FI_Weight'] + results_df['CM_Weight'], 
                        alpha=0.6, label='商品', color='gold')
        ax4.plot(results_df['Date'], results_df['Krb_Exposure'], linewidth=1, alpha=0.9, color="purple", label='Krb系数')
        ax4.set_title('资产配置权重', fontsize=14)
        ax4.set_ylabel('权重')
        ax4.legend(loc='upper left', fontsize=8)
        ax4.grid(True, alpha=0.3)
        ax4.tick_params(axis='x', rotation=45)
        
        # 子图5: 波动率变化对比（理论波动率 vs 实现波动率）
        ax5 = axes[2, 0]
        # 展示理论波动率（基于权重配置）
        # ax5.plot(results_df['Date'], results_df['Portfolio_Volatility'], 
        #         color='blue', label='理论波动率(权重配置)')
        # 展示实现波动率（基于历史收益率）
        ax5.plot(results_df['Date'], results_df['Realized_Volatility'], 
                color='orange', label='实现波动率(风险控制)')
        # 目标波动率线
        ax5.axhline(y=0.15, color='red', linestyle='--', alpha=0.7, label='目标波动率(15%)')
        
        # 添加平均波动率虚横线
        # avg_theoretical_vol = results_df['Portfolio_Volatility'].mean()
        avg_realized_vol = results_df['Realized_Volatility'].mean()
        # ax5.axhline(y=avg_theoretical_vol, color='lightblue', linestyle=':', alpha=0.8, 
        #            label=f'理论平均({avg_theoretical_vol:.3f})')
        ax5.axhline(y=avg_realized_vol, color='purple', linestyle=':', alpha=0.8, 
                   label=f'实现平均({avg_realized_vol:.3f})')
        
        ax5.set_title('波动率变化对比 (理论 vs 实现)', fontsize=14)
        ax5.set_ylabel('波动率')
        ax5.legend(fontsize=9)
        ax5.grid(True, alpha=0.3)
        ax5.tick_params(axis='x', rotation=45)
        
        # 子图6: 累积收益
        ax6 = axes[2, 1]
        # 基于投资组合价值计算累积收益（正确方式）
        initial_value = results_df['Portfolio_Value'].iloc[0]
        cumulative_returns = results_df['Portfolio_Value'] / initial_value
        
        ax6.plot(results_df['Date'], cumulative_returns, 
                linewidth=2, color='orange', label='累积收益')
        ax6.set_title('累积收益', fontsize=14)
        ax6.set_ylabel('累积收益倍数')
        ax6.grid(True, alpha=0.3)
        ax6.legend()
        ax6.tick_params(axis='x', rotation=45)
        
        # plt.tight_layout()
        
        # 保存图表
        # output_file = r"D:\工作\算法复现\backtrader\权重比较.png"
        # plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', 
        #            edgecolor='none', format='png')
        # print(f"图表已保存为: {output_file}")
        
        plt.show()
               
        
    except Exception as e:
        print(f"绘图过程中出现错误: {e}")

if __name__ == '__main__':
    print("SP-PRISM指数真实交易模拟")
    print("=" * 60)
    
    try:
        # 运行回测
        cerebro, strategy = run_realistic_backtest()
        
        # 分析结果
        results = analyze_realistic_results(strategy, cerebro)
        
        # 绘制结果
        plot_realistic_results(results)
        
        print("\n真实交易模拟完成！")
        
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

