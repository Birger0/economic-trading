import re
import numpy as np
import pandas as pd
from dataclasses import dataclass

# -------------------- 配置（按你的Excel表头修改） --------------------
XLSX_PATH = r"D:\工作\算法复现\数据\S&P PRISM ETF Tracker Index data2.xlsx"
SHEET_NAME = "Sheet1"  # 或者改成具体sheet名

COLUMN_MAP = {
    # 三只ETF的“公司行为调整后收盘价”（用于收益/200DMA/趋势信号/仓位指示）
    "equity_price":   "EquityETF_Price",
    "fixed_income_price": "BondETF_Price",
    "commodity_price":    "CommodityETF_Price",

    # 年化收益率（小数或百分比都可；代码自动识别），用于现金收益与利差
    "tbill_3m":   "TBill3M_Yield",   # 3M国库券
    "ust_10y":    "UST10Y_Yield",    # 10年期国债收益率
    "corp_rate":  "US_Corp_Yield",   # IG公司债收益率（或Corporate Rate）

    # 标普500 1Y前瞻PE（用于 Earnings Yield = 1/PE）
    "spx_forward_pe_1y": "SPX_Fwd_PE_1Y",

    # （可选）日期列名；若Excel已是DatetimeIndex可设为None
    "date": "Date",
}

# -------------------- 公共小工具 --------------------
def _norm(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).lower())

def _as_decimal(x: pd.Series) -> pd.Series:
    """将年化收益率序列统一为小数（0.02=2%）。若均值>1视为百分比，自动/100。"""
    x = pd.to_numeric(x, errors="coerce")
    if x.dropna().mean() > 1.0:
        x = x / 100.0
    return x

def _daily_from_annual(y_annual: pd.Series, days: int = 360) -> pd.Series:
    """把年化收益率换算为逐日简单收益：按 Index Math 口径用 360 日计数。"""
    y = _as_decimal(y_annual)
    return y / days

def _rolling_prod_1p(x: pd.Series, window: int) -> pd.Series:
    """滚动计算 ∏(1+x) - 1（用于200日现金累积收益）"""
    return (1.0 + x).rolling(window, min_periods=window).apply(np.prod, raw=True) - 1.0

def _n_day_annualized_vol(daily_ret: pd.Series, window: int = 90, days: int = 252) -> pd.Series:
    """滚动实现波动率：sqrt( Var_{window}(ret) ) * sqrt(252)"""
    return daily_ret.rolling(window, min_periods=window).std() * np.sqrt(days)

def _up_down_count(trend_signal: pd.Series) -> tuple[pd.Series, pd.Series]:
    """根据二元趋势信号，计算 UpCount/DownCount（遇到1则Up累计、0则Down累计）。"""
    ts = trend_signal.fillna(0).astype(int).to_numpy()
    up = np.zeros_like(ts, dtype=int)
    dn = np.zeros_like(ts, dtype=int)
    for i in range(1, len(ts)):
        if ts[i] == 1:
            up[i] = up[i-1] + 1
            dn[i] = 0
        else:
            dn[i] = dn[i-1] + 1
            up[i] = 0
    return pd.Series(up, index=trend_signal.index), pd.Series(dn, index=trend_signal.index)

def realized_vol_short_last_year(ref_ret: pd.Series,
                                 method: str = "sma",   # "sma" 或 "ewma"
                                 NS: int = 20,         # 短期窗口（Index Math 的 short 窗口）
                                 lamS: float = 0.94,   # 短期EWMA的衰减系数(0<lamS<1)
                                 trading_days: int = 252) -> pd.Series:
    """
    仅用最近一年(365天)的数据，按 Index Mathematics 的"短期"定义计算 RealizedVol。
    - SMA-Short:  sqrt( mean(r^2, 最近NS期) ) * sqrt(252)
    - EWMA-Short: sqrt( sum_j w_j * r_{t-j+1}^2 ) * sqrt(252) ，权重 w 归一化
    返回的序列仅在最近一年的日期上有值，其它日期为 NaN（保持索引对齐）。
    """
    r = ref_ret.fillna(0.0).astype(float)
    if r.empty:
        return r

    end = r.index.max()
    start = end - pd.Timedelta(days=365)
    r1y = r.loc[start:end]
    
    # 如果数据不足，返回全NaN序列
    if len(r1y) < NS:
        return pd.Series(np.nan, index=ref_ret.index)

    if method.lower() == "sma":
        varS = r1y.rolling(NS, min_periods=NS).apply(lambda x: np.mean(x**2), raw=True)
        vol = np.sqrt(varS) * np.sqrt(trading_days)
    elif method.lower() == "ewma":
        if not (0.0 < lamS < 1.0):
            raise ValueError("lamS must be in (0,1)")
        w = (1.0 - lamS) * (lamS ** np.arange(NS))
        w = w / (1.0 - lamS ** NS)  # 归一化
        def _ew_var_lastNS(x):
            # x 为最近 NS 期日收益，倒序配权重
            return float(np.sum(w * (x[::-1]**2)))
        varS = r1y.rolling(NS, min_periods=NS).apply(_ew_var_lastNS, raw=True)
        vol = np.sqrt(varS) * np.sqrt(trading_days)
    else:
        raise ValueError("method must be 'sma' or 'ewma'")

    return vol.reindex(ref_ret.index)

def _position_indicator(price: pd.Series, dma_win: int = 200) -> pd.Series:
    """步骤1：200DMA → 趋势信号 → Up/DownCount → PositionIndicator（二元持仓指示）"""
    dma = price.rolling(dma_win, min_periods=dma_win).mean()
    trend = (price > dma).astype(int)
    up, dn = _up_down_count(trend)

    pi = np.zeros(len(price), dtype=int)
    for i in range(1, len(price)):
        if up[i] > 4:
            pi[i] = 1
        elif (up[i] <= 4) and (dn[i] > 4):
            pi[i] = 0
        else:
            pi[i] = pi[i-1]
    return pd.Series(pi, index=price.index, name="PI")

# -------------------- 读取并预处理数据 --------------------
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

    # 丢掉无用列（如 'Unnamed: 4/5/6' 等），只保留需要的字段
    keep_cols = ["Date","P_EQ","P_CM","P_FI","UST10Y","TBILL3M","CORP","PE_FWD1Y"]
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # 基础清洗：设索引为日期、强制数值类型
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    for c in ["P_EQ","P_CM","P_FI","UST10Y","TBILL3M","CORP","PE_FWD1Y"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # df["RCASH"] = (1 + df["TBILL3M"]/100 * 1/360) - 1
    # df["RCASH"] = _daily_from_annual(df["TBILL3M"])  # 统一口径：年化利率 -> 日简单收益(÷252)
    tbill = _as_decimal(df["TBILL3M"])  # annual rate in decimal
    D = df.index.to_series().diff().dt.days.fillna(1).clip(lower=1)  # calendar days between rows
    df["RCASH"] = tbill * (D / 360.0)
    
    # 去重索引
    df = df[~df.index.duplicated(keep="first")]
    return df

# -------------------- 步骤1：趋势信号 & 90日波动率 --------------------
def step1_signals_and_vols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    print("=== 步骤1：趋势信号与波动率计算 ===")
    
    # 日收益（简单收益）
    out["R_EQ"] = out["P_EQ"].pct_change()
    out["R_FI"] = out["P_FI"].pct_change()
    out["R_CM"] = out["P_CM"].pct_change()
    print(f"日收益率计算完成 - 股票: {out['R_EQ'].mean():.6f}, 固收: {out['R_FI'].mean():.6f}, 商品: {out['R_CM'].mean():.6f}")

    # 200DMA趋势 → 仓位指示（Position Indicator）
    out["PI_EQ"] = _position_indicator(out["P_EQ"])
    out["PI_FI"] = _position_indicator(out["P_FI"])
    out["PI_CM"] = _position_indicator(out["P_CM"])
    print(f"仓位指示器计算完成 - 股票: {out['PI_EQ'].value_counts().to_dict()}, 固收: {out['PI_FI'].value_counts().to_dict()}, 商品: {out['PI_CM'].value_counts().to_dict()}")

    # 90日年化波动率
    out["VOL_EQ"] = _n_day_annualized_vol(out["R_EQ"], window=90)
    out["VOL_FI"] = _n_day_annualized_vol(out["R_FI"], window=90)
    out["VOL_CM"] = _n_day_annualized_vol(out["R_CM"], window=90)
    print(f"90日年化波动率计算完成 - 股票: {out['VOL_EQ'].mean():.4f}, 固收: {out['VOL_FI'].mean():.4f}, 商品: {out['VOL_CM'].mean():.4f}")
    
    return out

# -------------------- 步骤2：200日收益排名（含现金） --------------------
def step2_ranks(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    print("\n=== 步骤2：200日收益排名 ===")

    # RCASH 应与 load_data 保持同一口径；若缺失才补算
    if "RCASH" not in out.columns:
        out["RCASH"] = _daily_from_annual(out["TBILL3M"])
    print(f"现金日收益率（RCASH）准备完成 - 均值: {out['RCASH'].mean():.6f}")

    # 200日收益：三只ETF用价格，现金用(1+日收益)连乘-1
    out["RET200_EQ"] = out["P_EQ"] / out["P_EQ"].shift(200) - 1.0
    out["RET200_FI"] = out["P_FI"] / out["P_FI"].shift(200) - 1.0
    out["RET200_CM"] = out["P_CM"] / out["P_CM"].shift(200) - 1.0
    out["RET200_CASH"] = _rolling_prod_1p(out["RCASH"], window=200)

    print(
        f"200日累积收益计算完成 - "
        f"股票: {out['RET200_EQ'].mean():.4f}, "
        f"固收: {out['RET200_FI'].mean():.4f}, "
        f"商品: {out['RET200_CM'].mean():.4f}, "
        f"现金: {out['RET200_CASH'].mean():.4f}"
    )

    # 横截面排名：1=最高，4=最低
    ranks = pd.DataFrame(index=out.index)
    comp = pd.concat(
        [out["RET200_EQ"], out["RET200_FI"], out["RET200_CM"], out["RET200_CASH"]],
        axis=1
    )
    comp.columns = ["EQ", "FI", "CM", "CASH"]
    ranks[["Rank_EQ", "Rank_FI", "Rank_CM", "Rank_CASH"]] = comp.rank(axis=1, method="min", ascending=False)

    print(
        f"横截面排名计算完成 - 最新排名: "
        f"股票={ranks['Rank_EQ'].iloc[-1]:.0f}, "
        f"固收={ranks['Rank_FI'].iloc[-1]:.0f}, "
        f"商品={ranks['Rank_CM'].iloc[-1]:.0f}, "
        f"现金={ranks['Rank_CASH'].iloc[-1]:.0f}"
    )

    # 五日平均排名（仅股票&固收用于后续乘数）
    out["AvgRank_EQ_5"] = ranks["Rank_EQ"].rolling(5, min_periods=5).mean()
    out["AvgRank_FI_5"] = ranks["Rank_FI"].rolling(5, min_periods=5).mean()
    out["Rank_CM_Today"] = ranks["Rank_CM"]  # 商品用当日排名

    print(
        f"5日平均排名计算完成 - "
        f"股票: {out['AvgRank_EQ_5'].iloc[-1]:.2f}, "
        f"固收: {out['AvgRank_FI_5'].iloc[-1]:.2f}"
    )

    return out

# -------------------- 步骤3：波动率乘数（收益率曲线/债券趋势/估值平滑） --------------------
def step3_vol_multipliers(df: pd.DataFrame, smooth_sc: float = 0.95) -> pd.DataFrame:
    out = df.copy()
    print("\n=== 步骤3：波动率乘数计算 ===")

    # 收益率转小数
    out["UST10Y_d"] = _as_decimal(out["UST10Y"])
    out["TBILL3M_d"] = _as_decimal(out["TBILL3M"])
    out["CORP_d"] = _as_decimal(out["CORP"])

    # 3A：收益率曲线乘数（滞后120日的60日均值 >0 → 1，否则5）
    spread = out["UST10Y_d"] - out["TBILL3M_d"]
    ycm_avg = spread.shift(120).rolling(60, min_periods=60).mean()
    out["YieldCurveMult"] = np.where(ycm_avg > 0, 1.0, 5.0)
    print(f"收益率曲线乘数计算完成 - 最新值: {out['YieldCurveMult'].iloc[-1]:.0f}, 均值: {out['YieldCurveMult'].mean():.2f}")

    # 3B：债券趋势指示（PositionIndicator_Bond 与 利差符号）
    out["BondTrendPos"] = np.where((out["PI_FI"] == 0) & (spread < 0), 10.0, 1.0)
    print(f"债券趋势乘数计算完成 - 最新值: {out['BondTrendPos'].iloc[-1]:.0f}, 均值: {out['BondTrendPos'].mean():.2f}")

    # 3C：盈利收益率（EY=1/PE），与10Y比较
    ey = 1.0 / pd.to_numeric(out["PE_FWD1Y"], errors="coerce")
    out["TenY_gt_EY"] = (out["UST10Y_d"] > ey).astype(int)
    print(f"盈利收益率比较完成 - 最新10Y收益率: {out['UST10Y_d'].iloc[-1]:.4f}, 最新盈利收益率: {ey.iloc[-1]:.4f}, 10Y>EY信号: {out['TenY_gt_EY'].iloc[-1]}")

    # 3D：公司债估值指示（两条信号，合计后取至少1）
    sig1 = np.where((out["UST10Y_d"] - out["CORP_d"]) < 0.015, 10.0, 0.0)
    sig2 = np.where(out["UST10Y_d"] < 0.02, 10.0, 0.0)
    out["CorpBondVal"] = np.maximum(1.0, sig1 + sig2)
    print(f"公司债估值乘数计算完成 - 最新值: {out['CorpBondVal'].iloc[-1]:.0f}, 均值: {out['CorpBondVal'].mean():.2f}")

    # 3E：初始乘数（按方法学表格规则；表格在PDF中，这里依据文字逻辑实现）
    def _init_mult_equity(row):
        """
        3E：Initial Equity Multiplier（严格按方法学表格）
        Scenario 5: YieldCurveMult != 1 -> YieldCurveMult
        Scenario 1: YieldCurveMult == 1 and Avg Equity Rank == 4 -> 5
        Scenario 2: YieldCurveMult == 1 and Avg Equity Rank != 4 and 10Y > EY -> 5
        Scenario 3: YieldCurveMult == 1 and Avg Equity Rank != 4 and 10Y <= EY and PI == 1 -> 1
        Scenario 4: YieldCurveMult == 1 and Avg Equity Rank != 4 and 10Y <= EY and PI != 1 -> 5
        """
        ycm = float(row["YieldCurveMult"])
        if ycm != 1.0:
            return ycm

        avg_rank = float(row["AvgRank_EQ_5"])
        is_rank4 = np.isclose(avg_rank, 4.0, atol=1e-12)
        teny_gt_ey = int(row["TenY_gt_EY"]) == 1
        pi = int(row["PI_EQ"])

        if is_rank4:
            return 5.0
        if teny_gt_ey:
            return 5.0
        # tenY <= EY
        return 1.0 if (pi == 1) else 5.0

    def _init_mult_fixed_income(row):
        # 若五日平均固定收益排名=4 → 10
        if row["AvgRank_FI_5"] == 4:
            return 10.0
        # 否则依据 BondTrendPos 与 CorpBondVal
        if (row["BondTrendPos"] == 1.0) and (row["CorpBondVal"] == 1.0):
            return 1.0
        if (row["BondTrendPos"] == 1.0) and (row["CorpBondVal"] == 10.0):
            return 10.0
        if (row["BondTrendPos"] == 1.0) and (row["CorpBondVal"] == 20.0):
            return 20.0
        # 其余（BondTrendPos!=1）→ 10
        return 10.0

    def _init_mult_commodity(row):
        # 商品：Rank==1 且 PI==1 → 1；否则0
        return 1.0 if (row["Rank_CM_Today"] == 1) and (row["PI_CM"] == 1) else 0.0

    out["InitMult_EQ"] = out.apply(_init_mult_equity, axis=1)
    out["InitMult_FI"] = out.apply(_init_mult_fixed_income, axis=1)
    out["InitMult_CM"] = out.apply(_init_mult_commodity, axis=1)
    print(f"初始乘数计算完成 - 股票: {out['InitMult_EQ'].iloc[-1]:.0f}, 固收: {out['InitMult_FI'].iloc[-1]:.0f}, 商品: {out['InitMult_CM'].iloc[-1]:.0f}")

    # 3F：平滑（sc=0.95）：Mult_t = sc*Mult_{t-1} + (1-sc)*InitMult_t
    for name in ["EQ","FI","CM"]:
        init_col = f"InitMult_{name}"
        sm_col = f"Mult_{name}"
        out[sm_col] = np.nan
        prev = np.nan
        for i, v in enumerate(out[init_col].to_numpy()):
            if np.isnan(prev):
                prev = v  # 首日以初始值启蒙
            else:
                prev = smooth_sc * prev + (1 - smooth_sc) * v
            out.iloc[i, out.columns.get_loc(sm_col)] = prev

    print(f"平滑处理完成 - 最新乘数: 股票={out['Mult_EQ'].iloc[-1]:.2f}, 固收={out['Mult_FI'].iloc[-1]:.2f}, 商品={out['Mult_CM'].iloc[-1]:.2f}")
    
    return out

# -------------------- 步骤4：按缩放后波动率的逆权重配比 --------------------
def step4_inverse_vol_weights(df: pd.DataFrame, target_vol: float = 0.15) -> pd.DataFrame:
    out = df.copy()
    print("\n=== 步骤4：逆波动率权重配置 ===")
    # 股票/固收：ScaledVol = Vol * Mult
    out["ScaledVol_EQ"] = out["VOL_EQ"] * out["Mult_EQ"]
    out["ScaledVol_FI"] = out["VOL_FI"] * out["Mult_FI"]
    print(f"缩放波动率计算完成 - 股票: {out['ScaledVol_EQ'].iloc[-1]:.4f}, 固收: {out['ScaledVol_FI'].iloc[-1]:.4f}")
    
    # 商品：按方法学，逆权重里额外乘以 Commodity Mult，而不是先缩放Vol
    inv_eq = target_vol / out["ScaledVol_EQ"]
    inv_fi = target_vol / out["ScaledVol_FI"]
    inv_cm = (target_vol / out["VOL_CM"]) * out["Mult_CM"]
    print(f"逆波动率计算完成 - 股票: {inv_eq.iloc[-1]:.4f}, 固收: {inv_fi.iloc[-1]:.4f}, 商品: {inv_cm.iloc[-1]:.4f}")

    denom = inv_eq + inv_fi + inv_cm
    out["W_EQ"] = (inv_eq / denom).clip(lower=0.0)# * out["K_exposure"]
    out["W_FI"] = (inv_fi / denom).clip(lower=0.0)# * out["K_exposure"]
    out["W_CM"] = (inv_cm / denom).clip(lower=0.0)# * out["K_exposure"]
    print(f"权重配置完成 - 股票: {out['W_EQ'].iloc[-1]:.4f}, 固收: {out['W_FI'].iloc[-1]:.4f}, 商品: {out['W_CM'].iloc[-1]:.4f}, 现金: {1-out['W_EQ'].iloc[-1]-out['W_FI'].iloc[-1]-out['W_CM'].iloc[-1]:.4f}")
    
    return out

# -------------------- 步骤5：参考指数（2日滞后、断路器、超额收益） --------------------
def step5_reference_index(df: pd.DataFrame, base_level: float = 1000.0) -> pd.DataFrame:
    out = df.copy()
    print("\n=== 步骤5：参考指数计算 ===")

    # 现金日收益（总收益用它，超额收益用“资产-现金”）
    rcash = out["RCASH"].fillna(0.0)

    # 超额收益（资产日收益 - 现金日收益）
    ex_ret_eq = out["R_EQ"] - rcash
    ex_ret_fi = out["R_FI"] - rcash
    ex_ret_cm = out["R_CM"] - rcash
    print(f"超额收益计算完成 - 股票: {ex_ret_eq.mean():.6f}, 固收: {ex_ret_fi.mean():.6f}, 商品: {ex_ret_cm.mean():.6f}")

    # 2日滞后权重
    w_eq_lag2 = out["W_EQ"].shift(2)
    w_fi_lag2 = out["W_FI"].shift(2)
    w_cm_lag2 = out["W_CM"].shift(2)

    # 断路器条件使用初始乘数(t-2)
    init_eq_lag2 = out["InitMult_EQ"].shift(2)
    init_fi_lag2 = out["InitMult_FI"].shift(2)

    # 加权平均“超额”收益
    weighted_ex = (w_eq_lag2 * ex_ret_eq) + (w_fi_lag2 * ex_ret_fi) + (w_cm_lag2 * ex_ret_cm)
    print(f"加权超额收益计算完成 - 最新值: {weighted_ex.iloc[-1]:.6f}, 均值: {weighted_ex.mean():.6f}")

    # 断路器：若 InitMult_EQ(t-2)>1 且 InitMult_FI(t-2)>1 → 超额收益取0.75倍
    breaker = (init_eq_lag2 > 1.0) & (init_fi_lag2 > 1.0)

    # 断路器暴露缩放（与 Ref_Excess_Ret 同步）
    cb_scale = np.where(breaker, 0.75, 1.0)

    out["CB_Scale"] = cb_scale

    # 这些是“当日用于计算 return 的有效权重”（注意：要用 lag2 权重）
    # out["W_EQ"] = w_eq_lag2 * cb_scale
    # out["W_FI"] = w_fi_lag2 * cb_scale
    # out["W_CM"] = w_cm_lag2 * cb_scale
    # out["W_CASH"] = 1.0 - (out["W_EQ_eff_ref"] + out["W_FI_eff_ref"] + out["W_CM_eff_ref"])


    out["Ref_Excess_Ret"] = np.where(breaker, 0.75 * weighted_ex, weighted_ex)
    print(f"断路器机制应用完成 - 最新断路器状态: {breaker.iloc[-1]}, 超额收益调整: {out['Ref_Excess_Ret'].iloc[-1]:.6f}")

    # 参考指数“总收益”（方法学口径）：Gross = Cash + Excess
    out["Ref_Gross_Ret"] = rcash + out["Ref_Excess_Ret"]
    print(f"总收益计算完成 - 最新值: {out['Ref_Gross_Ret'].iloc[-1]:.6f}, 均值: {out['Ref_Gross_Ret'].mean():.6f}")

    # 累乘得到参考指数水平
    level = [base_level]
    for r in out["Ref_Gross_Ret"].fillna(0.0).to_numpy():
        level.append(level[-1] * (1.0 + r))
    out["Ref_Index_Level"] = pd.Series(level[1:], index=out.index)
    print(f"参考指数水平计算完成 - 最新值: {out['Ref_Index_Level'].iloc[-1]:.2f}, 起始值: {base_level}")

    return out

def realized_vol_index_math_ewma(ref_ret, n=1, lamS=0.90, lamL=0.99, trading_days=252, N_init=60):
    r = pd.to_numeric(ref_ret, errors="coerce").fillna(0.0).astype(float).clip(lower=-0.999999999)

    log1p_ret = np.log1p(r)
    log_level = log1p_ret.cumsum()
    rn = (log_level - log_level.shift(n)) / float(n)
    rn = rn.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    r2 = rn.pow(2)

    def _ewma_var(series, lam, N_init):
        var = pd.Series(index=series.index, dtype=float)
        if len(series) == 0:
            return var
        init = series.iloc[:N_init].mean() if len(series) >= N_init else series.mean()
        prev = init
        for i, v in enumerate(series.to_numpy()):
            if i == 0:
                prev = init
            else:
                prev = lam * prev + (1 - lam) * v
            var.iloc[i] = prev
        return var

    varS = _ewma_var(r2, lamS, N_init)
    varL = _ewma_var(r2, lamL, N_init)

    volS = np.sqrt(varS) * np.sqrt(trading_days)
    volL = np.sqrt(varL) * np.sqrt(trading_days)
    return np.maximum(volS, volL).rename("RealizedVolatility")


# -------------------- 步骤6：每周三风险控制（目标15%） --------------------
def step6_risk_control(
    df: pd.DataFrame,
    target_vol: float = 0.15,
    lamS: float = 0.90,
    lamL: float = 0.99,
    n: int = 1
) -> pd.DataFrame:
    out = df.copy()
    week_id = out.index.to_series().dt.isocalendar().week
    year_id = out.index.to_series().dt.isocalendar().year
    is_rebalance_day = ~pd.Series(list(zip(year_id, week_id)), index=out.index).duplicated(keep="first")
    out = df.copy()
    print("\n=== 步骤6：风险控制 ===")
    # ref_ret = out["Ref_Gross_Ret"].fillna(0.0)
    # use reference index level return as underlying return (more robust)
    # ref_level = out["Ref_Index_Level"]
    # ref_ret = ref_level.pct_change().fillna(0.0)
    ref_ret = out["Ref_Gross_Ret"].fillna(0.0)

    # Index Math: RealizedVol = max(short EWMA, long EWMA)
    realized_vol = realized_vol_index_math_ewma(
        ref_ret=ref_ret, n=n, lamS=lamS, lamL=lamL, trading_days=252
    )
    print(f"实现波动率(IndexMath-EWMA max(S,L))计算完成 - 最新值: {realized_vol.iloc[-1]:.4f}, 均值: {realized_vol.mean():.4f}")

    # 2-day lag: 用 t-2 的 realized vol 来算 Krb
    realized_vol_lag2 = realized_vol.shift(2)

    thK = pd.Series(np.where(
        (pd.isna(realized_vol_lag2)) | (realized_vol_lag2 <= 0),
        1.0,
        np.minimum(1.0, target_vol / realized_vol_lag2)
    ), index=out.index)
    out["thK"] = thK
    print(f"Krb(thK)计算完成 - 最新值: {out['thK'].iloc[-1]:.4f}, 均值: {out['thK'].mean():.4f}")

    # 每周三再平衡：周三更新一次K，其余交易日沿用上一次周三的K
    # 每周三再平衡：周三“设定”新K，但从下一交易日开始生效
    # 1) 每天的理论K（按 t-2 vol）
    realized_vol_lag2 = realized_vol.shift(2)
    thK = np.where(
        (realized_vol_lag2.isna()) | (realized_vol_lag2 <= 0),
        1.0,
        np.minimum(1.0, target_vol / realized_vol_lag2)
    )
    thK = pd.Series(thK, index=out.index, name="thK")
    out["thK"] = thK

    # 2) 选择再平衡日（严格周三）
    is_rebalance_day = (out.index.weekday == 2)

    # 3) 周三“设定”的K
    K_set = thK.where(is_rebalance_day)

    # 4) 次日生效：整体 shift(1)
    K_effective = K_set # .shift(1)

    # 5) 其余交易日沿用上次设定的K；初始为空时用1.0
    out["K_exposure"] = K_effective.ffill().fillna(1.0)

    print(f"风险控制系数(K_exposure)计算完成 - 最新值: {out['K_exposure'].iloc[-1]:.4f}, 均值: {out['K_exposure'].mean():.4f}")

    # 风险控制后的总收益与指数水平（保持你原逻辑）
    rcash = out["RCASH"].fillna(0.0)
    out["RC_Index_Ret"] = out["K_exposure"] * ref_ret + (1.0 - out["K_exposure"]) * rcash
    # Step6 里（在 out["W_EQ"] *= out["K_exposure"] 之前或之后都行）
    cb = out.get("CB_Scale", 1.0)
    out["W_EQ"] *= cb
    out["W_FI"] *= cb
    out["W_CM"] *= cb

    out["W_CASH"] = 1.0 - (out["W_EQ"] + out["W_FI"] + out["W_CM"])

    print("rebalance finished")

    level = [1000.0]
    for r in out["RC_Index_Ret"].fillna(0.0).to_numpy():
        level.append(level[-1] * (1.0 + r))
    out["RC_Index_Level"] = pd.Series(level[1:], index=out.index)

    return out


# -------------------- 主流程 --------------------
def build_prism_tracker():
    print("开始构建SP-PRISM指数...")
    print("=" * 60)
    
    df0 = load_data()
    print(f"数据加载完成 - 数据形状: {df0.shape}, 时间范围: {df0.index.min()} 到 {df0.index.max()}")
    
    df1 = step1_signals_and_vols(df0)
    df2 = step2_ranks(df1)
    df3 = step3_vol_multipliers(df2)
    df4 = step4_inverse_vol_weights(df3)
    df5 = step5_reference_index(df4)
    df6 = step6_risk_control(df5)
    
    print("\n" + "=" * 60)
    print("SP-PRISM指数构建完成！")
    print(f"最终输出包含 {len(df6.columns)} 个指标")
    
    # 返回包含权重、乘数、收益与两条指数（参考/风险控制）
    cols_out = [
        "W_EQ","W_FI","W_CM","W_CASH",
        "InitMult_EQ","InitMult_FI","InitMult_CM","Mult_EQ","Mult_FI","Mult_CM",
        "VOL_EQ","VOL_FI","VOL_CM",
        "Ref_Excess_Ret","Ref_Gross_Ret","Ref_Index_Level",
        "K_exposure","RC_Index_Ret","RC_Index_Level","thK"
    ]
    return df6[cols_out]

if __name__ == "__main__":
    result = build_prism_tracker()
    print(result.tail())
    result.to_csv(r"D:\工作\算法复现\codes\prism_tracker4.csv")
    # 你可以在这里 result.to_csv(...) 或 print(result.tail())，按需处理
