# -*- coding: utf-8 -*-
"""
波动压缩衡量模块 (Volatility Compression Module)
================================================

面向 PandaAI Qube / panda_backtest 策略框架的可嵌入模块。
零第三方依赖（仅 numpy + pandas），可整段粘贴到策略文件顶部。

用法概览
--------
    # 1) 策略内嵌（有状态，逐 bar 更新）
    vc = VolCompression(scheme="bb_width", symbol="RB2601.SHFE", period="1d", window=20, lookback=250)
    vc.warmup(df_ohlcv)          # 预热：喂一段历史 OHLCV DataFrame
    vc.update(bar)               # 每根 bar 调一次
    vc.score()                   # -> [0,1]，1 = 极度压缩，nan = 数据不足
    vc.raw()                     # -> 底层原始指标值
    vc.duration(0.8)             # -> 连续 score>=0.8 的 bar 数
    vc.score_with_duration()     # -> 把持续时间折进分数

    # 2) 离线批量（研究 / 因子）
    s = score_series(df_ohlcv, scheme="squeeze", window=20)   # -> pd.Series 与 df 同索引
    d = duration_series(s, threshold=0.8)
    sd = score_with_duration_series(s)

    # 高效波动率估计量（hv / hv_ratio / vol_of_vol 共用）
    score_series(df, "hv", window=10, estimator="garman_klass")   # close / parkinson / garman_klass / rogers_satchell / yang_zhang

    # 3) 多品种池
    pool = VolCompressionPool(scheme="choppiness", window=14)
    pool.update("RB2601.SHFE", bar); pool.score("RB2601.SHFE")

    # 4) panda_factor 因子壳
    VolCompressionFactor = build_factor_class(Factor, scheme="atr_pct", window=20)

约定
----
- 所有方案统一输出 [0,1] 压缩分数，越接近 1 表示波动越被压缩（越"憋"）。
- 数据不足一律返回 nan，绝不抛异常（引擎里未捕获异常会终止整个回测）。
- 合约代码自动归一为 panda_backtest 下单 API 要求的全称后缀：AG2509.SHF -> AG2509.SHFE，AG_DOMINANT.SHF -> AG88.SHFE。
"""

from __future__ import annotations

import math
import re
from collections import deque
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = [
    "SCHEMES",
    "ESTIMATORS",
    "VolCompression",
    "VolCompressionPool",
    "score_series",
    "raw_series",
    "duration_series",
    "score_with_duration_series",
    "normalize_symbol",
    "build_factor_class",
    "warmup_from_quotation",
]

__version__ = "0.2.0"


# =============================================================================
# 一、基础工具
# =============================================================================

# panda_backtest 引擎内部对交易所后缀有两套命名（源码核对于 panda_quantflow main 分支）：
#   - 下单 API（api.py 的 buy_open / sell_open / buy_close / sell_close）只接受全称：
#       SHFE / CZCE / CFFEX / GFEX / DCE / INE，其他后缀直接报"交易所输入有误"并返回 None
#   - 数据层（Mongo 行情表、future_api_quotation 返回值、future_margin_map）用简称：
#       SHF / CZC / CFE / GFE / DCE / INE
#   - BarMap 取行情时 split('.')[0] 只用代码部分，后缀不是 SH/SZ/OF 即按期货处理，两套都能取到行情
# 因此策略里传给下单函数的 symbol 必须用全称，本模块统一归一到全称。
_EXCHANGE_TO_ORDER = {
    "SHF": "SHFE", "SHFE": "SHFE",
    "CZC": "CZCE", "CZCE": "CZCE",
    "CFE": "CFFEX", "CFFEX": "CFFEX",
    "GFE": "GFEX", "GFEX": "GFEX",
    "DCE": "DCE",
    "INE": "INE",
}
_EXCHANGE_TO_DATA = {
    "SHFE": "SHF", "SHF": "SHF",
    "CZCE": "CZC", "CZC": "CZC",
    "CFFEX": "CFE", "CFE": "CFE",
    "GFEX": "GFE", "GFE": "GFE",
    "DCE": "DCE",
    "INE": "INE",
}


def normalize_symbol(symbol: str, style: str = "order") -> str:
    """把各种写法的期货合约代码归一为 panda_backtest 能接受的形式。

    style="order"（默认）：下单 API 要求的全称后缀，策略里应始终用这个
        AG2509.SHF       -> AG2509.SHFE
        rb2601.shfe      -> RB2601.SHFE
        IC2501.CFE       -> IC2501.CFFEX
        AG_DOMINANT.SHF  -> AG88.SHFE     (panda_data 主连命名 -> 引擎 88 命名)
    style="data"：数据层简称后缀，与 future_api_quotation 返回的 symbol 列一致
        AG2509.SHFE      -> AG2509.SHF
    无交易所后缀时原样保留（仅做大写与 _DOMINANT -> 88）。
    """
    if not isinstance(symbol, str) or not symbol:
        return symbol
    s = symbol.strip().upper()
    if "." in s:
        code, exch = s.rsplit(".", 1)
        table = _EXCHANGE_TO_ORDER if style == "order" else _EXCHANGE_TO_DATA
        exch = table.get(exch, exch)
    else:
        code, exch = s, None
    code = re.sub(r"_DOMINANT$", "88", code)
    return f"{code}.{exch}" if exch else code


def _to_float_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _rolling_percentile(raw: np.ndarray, lookback: int, min_periods: Optional[int] = None) -> np.ndarray:
    """滚动百分位：raw[t] 在 raw[t-lookback+1 .. t] 中 <= 自身的比例，范围 (0,1]。

    lookback <= 0 表示用全部历史（扩张窗口）。
    """
    n = len(raw)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    if min_periods is None:
        min_periods = max(5, (lookback if lookback > 0 else 20) // 5)
    for t in range(n):
        v = raw[t]
        if np.isnan(v):
            continue
        lo = 0 if lookback <= 0 else max(0, t - lookback + 1)
        win = raw[lo : t + 1]
        win = win[~np.isnan(win)]
        if len(win) < min_periods:
            continue
        out[t] = np.mean(win <= v)
    return out


def _rolling_minmax(raw: np.ndarray, lookback: int, min_periods: Optional[int] = None) -> np.ndarray:
    """滚动 min-max 归一到 [0,1]。"""
    n = len(raw)
    out = np.full(n, np.nan)
    if min_periods is None:
        min_periods = max(5, (lookback if lookback > 0 else 20) // 5)
    for t in range(n):
        v = raw[t]
        if np.isnan(v):
            continue
        lo = 0 if lookback <= 0 else max(0, t - lookback + 1)
        win = raw[lo : t + 1]
        win = win[~np.isnan(win)]
        if len(win) < min_periods:
            continue
        mn, mx = win.min(), win.max()
        out[t] = 0.5 if mx == mn else (v - mn) / (mx - mn)
    return out


def _sma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n, min_periods=n).mean().to_numpy()


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def _std(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n, min_periods=n).std(ddof=0).to_numpy()


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_close = np.roll(close, 1)
    prev_close[0] = np.nan
    tr = np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])
    tr[0] = high[0] - low[0]
    return tr


def _atr(high, low, close, n: int, method: str = "sma") -> np.ndarray:
    tr = _true_range(high, low, close)
    return _ema(tr, n) if method == "ema" else _sma(tr, n)


def _log_returns(close: np.ndarray) -> np.ndarray:
    r = np.full_like(close, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    return r


# =============================================================================
# 二、各方案的"原始指标"计算（纯函数：OHLCV ndarray -> raw ndarray）
#
# 每个方案返回 raw 序列，并在 SCHEMES 里声明 direction：
#   "low"  : raw 越低越压缩   -> score = 1 - percentile(raw)
#   "high" : raw 越高越压缩   -> score = percentile(raw)
# 以及可选的 native(raw) -> [0,1] 原生归一（不依赖 lookback）。
# =============================================================================


def _raw_bb_width(o, h, l, c, v, window=20, n_std=2.0, **_):
    """布林带宽度 (upper - lower) / middle。越窄越压缩。"""
    mid = _sma(c, window)
    sd = _std(c, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2.0 * n_std * sd / mid


def _raw_squeeze(o, h, l, c, v, window=20, n_std=2.0, kc_mult=1.5, atr_method="sma", **_):
    """TTM Squeeze：布林带宽 / 肯特纳通道宽。< 1 表示布林带缩进肯特纳通道内（挤压中）。"""
    sd = _std(c, window)
    atr = _atr(h, l, c, window, atr_method)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (2.0 * n_std * sd) / (2.0 * kc_mult * atr)


def _native_squeeze(raw: np.ndarray, squeeze_floor=0.3, **_):
    """原生归一：ratio>=1 -> 0；ratio<=floor -> 1；中间线性。"""
    return np.clip((1.0 - raw) / (1.0 - squeeze_floor), 0.0, 1.0)


def _raw_atr_pct(o, h, l, c, v, window=14, atr_method="sma", **_):
    """ATR / close。越低越压缩。"""
    atr = _atr(h, l, c, window, atr_method)
    with np.errstate(divide="ignore", invalid="ignore"):
        return atr / c


# ---- 已实现波动率估计量 ---------------------------------------------------------
# 每种估计量给出"单根 bar 的方差贡献"序列，再滚动求均值开方。
# 统计效率（相对 close-to-close，同样本量下方差的缩小倍数，Garman-Klass 1980 / Yang-Zhang 2000）：
#   close ≈ 1x    parkinson ≈ 5x    garman_klass ≈ 7.4x    rogers_satchell ≈ 6x（趋势下无偏）
#   yang_zhang ≈ 8x+（含隔夜跳空，趋势下无偏）
# 期货隔夜跳空多，yang_zhang 理论最优；但 2020-2025 五品种实测 garman_klass 预测力最高、噪声最低
# （IC 均值 0.220 vs close 0.141，日度变化率标准差约为 close 的 45%），故作为默认。

_ESTIMATORS = ("close", "parkinson", "garman_klass", "rogers_satchell", "yang_zhang")
ESTIMATORS = _ESTIMATORS


def _per_bar_variance(o, h, l, c, estimator: str) -> np.ndarray:
    """close-to-close 以外的估计量：返回每根 bar 的方差项（yang_zhang 单独处理）。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        if estimator == "parkinson":
            hl = np.log(h / l)
            return hl * hl / (4.0 * math.log(2.0))
        if estimator == "garman_klass":
            hl = np.log(h / l)
            co = np.log(c / o)
            return 0.5 * hl * hl - (2.0 * math.log(2.0) - 1.0) * co * co
        if estimator == "rogers_satchell":
            hc = np.log(h / c)
            ho = np.log(h / o)
            lc = np.log(l / c)
            lo = np.log(l / o)
            return hc * ho + lc * lo
    raise ValueError(f"未知 estimator={estimator!r}，可选 {_ESTIMATORS}")


def _realized_vol(o, h, l, c, window: int, estimator: str = "close") -> np.ndarray:
    """滚动已实现波动率（每根 bar 的标准差量级，不年化）。"""
    if estimator == "close":
        r = _log_returns(c)
        return pd.Series(r).rolling(window, min_periods=window).std(ddof=1).to_numpy()

    if estimator == "yang_zhang":
        # Yang & Zhang (2000): σ² = σ_o² + k·σ_c² + (1-k)·σ_rs²
        prev_c = np.roll(c, 1)
        prev_c[0] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            oc = np.log(o / prev_c)   # 隔夜收益
            co = np.log(c / o)        # 日内收益
        rs = _per_bar_variance(o, h, l, c, "rogers_satchell")
        n = window
        k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))
        s_oc = pd.Series(oc)
        s_co = pd.Series(co)
        var_o = s_oc.rolling(n, min_periods=n).var(ddof=1).to_numpy()
        var_c = s_co.rolling(n, min_periods=n).var(ddof=1).to_numpy()
        var_rs = pd.Series(rs).rolling(n, min_periods=n).mean().to_numpy()
        var = var_o + k * var_c + (1.0 - k) * var_rs
        return np.sqrt(np.clip(var, 0.0, None))

    pv = _per_bar_variance(o, h, l, c, estimator)
    var = pd.Series(pv).rolling(window, min_periods=window).mean().to_numpy()
    # garman_klass 在极端 bar 上可能出负方差项，滚动均值后仍可能略负，截 0
    return np.sqrt(np.clip(var, 0.0, None))


def _raw_hv(o, h, l, c, v, window=20, estimator="garman_klass", annualize=False, periods_per_year=250, **_):
    """已实现波动率。estimator 见 _ESTIMATORS，默认 garman_klass（估计效率约为 close 的 7 倍）。越低越压缩。"""
    hv = _realized_vol(o, h, l, c, window, estimator)
    return hv * math.sqrt(periods_per_year) if annualize else hv


def _raw_hv_ratio(o, h, l, c, v, window=10, long_window=None, estimator="garman_klass", **_):
    """短期 HV / 长期 HV。< 1 表示近期波动低于长期水平（压缩）。"""
    long_window = long_window or window * 5
    short = _realized_vol(o, h, l, c, window, estimator)
    long_ = _realized_vol(o, h, l, c, long_window, estimator)
    with np.errstate(divide="ignore", invalid="ignore"):
        return short / long_


def _native_hv_ratio(raw: np.ndarray, ratio_floor=0.3, **_):
    return np.clip((1.0 - raw) / (1.0 - ratio_floor), 0.0, 1.0)


def _raw_choppiness(o, h, l, c, v, window=14, **_):
    """Choppiness Index (0~100)。越高越震荡/压缩。"""
    tr = _true_range(h, l, c)
    s_tr = pd.Series(tr).rolling(window, min_periods=window).sum().to_numpy()
    hh = pd.Series(h).rolling(window, min_periods=window).max().to_numpy()
    ll = pd.Series(l).rolling(window, min_periods=window).min().to_numpy()
    rng = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        ci = 100.0 * np.log10(s_tr / rng) / math.log10(window)
    ci[~np.isfinite(ci)] = np.nan
    return ci


def _native_choppiness(raw: np.ndarray, **_):
    return np.clip(raw / 100.0, 0.0, 1.0)


def _raw_range_contraction(o, h, l, c, v, window=7, smooth=1, **_):
    """区间收缩（NR-n 泛化）：近 smooth 根平均真实波幅 / 近 window 根最大真实波幅。越低越压缩。"""
    tr = _true_range(h, l, c)
    num = _sma(tr, smooth) if smooth > 1 else tr
    den = pd.Series(tr).rolling(window, min_periods=window).max().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def _raw_donchian_width(o, h, l, c, v, window=20, **_):
    """唐奇安通道宽 (HH - LL) / close。越窄越压缩。"""
    hh = pd.Series(h).rolling(window, min_periods=window).max().to_numpy()
    ll = pd.Series(l).rolling(window, min_periods=window).min().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (hh - ll) / c


def _raw_efficiency_ratio(o, h, l, c, v, window=10, **_):
    """Kaufman 效率比：|净位移| / 路径总长。越低表示价格来回磨、无方向（压缩/盘整）。"""
    s = pd.Series(c)
    net = (s - s.shift(window)).abs()
    path = s.diff().abs().rolling(window, min_periods=window).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (net / path).to_numpy()


def _raw_vol_of_vol(o, h, l, c, v, window=20, vov_window=None, estimator="garman_klass", **_):
    """波动率的波动率：HV 的滚动标准差。低 = 波动稳定在低位（深度压缩）。"""
    vov_window = vov_window or window
    hv = _realized_vol(o, h, l, c, window, estimator)
    return pd.Series(hv).rolling(vov_window, min_periods=vov_window).std(ddof=1).to_numpy()


# 方案注册表 -----------------------------------------------------------------
# kind 说明：
#   "level"    : 衡量波动的绝对水平（相对 lookback 历史的百分位），压缩持续多久分数都高
#   "relative" : 尺度不变的比率，只在波动"由高转低"的切换期响应，窗口整体进入低波动后回归中性
#                —— 适合捕捉"刚开始憋"的时点，不适合判断"已经憋了很久"
#   "trend"    : 衡量方向性/趋势效率而非波动幅度，纯波动率下降时不一定响应
SCHEMES: Dict[str, dict] = {
    "bb_width": dict(fn=_raw_bb_width, direction="low", native=None, kind="level",
                     desc="布林带宽度 / 中轨，百分位归一"),
    "squeeze": dict(fn=_raw_squeeze, direction="low", native=_native_squeeze, kind="relative",
                    desc="TTM Squeeze：布林带宽 / 肯特纳通道宽"),
    "atr_pct": dict(fn=_raw_atr_pct, direction="low", native=None, kind="level",
                    desc="ATR / 收盘价，百分位归一"),
    "hv": dict(fn=_raw_hv, direction="low", native=None, kind="level",
               desc="已实现波动率，estimator=close/parkinson/garman_klass/rogers_satchell/yang_zhang"),
    "hv_ratio": dict(fn=_raw_hv_ratio, direction="low", native=_native_hv_ratio, kind="relative",
                     desc="短期 HV / 长期 HV，支持 estimator"),
    "choppiness": dict(fn=_raw_choppiness, direction="high", native=_native_choppiness, kind="trend",
                       desc="Choppiness Index (0~100)"),
    "range_contraction": dict(fn=_raw_range_contraction, direction="low", native=None, kind="relative",
                              desc="NR-n 泛化：当前波幅 / 窗口内最大波幅"),
    "donchian_width": dict(fn=_raw_donchian_width, direction="low", native=None, kind="level",
                           desc="唐奇安通道宽 / 收盘价"),
    "efficiency_ratio": dict(fn=_raw_efficiency_ratio, direction="low", native=None, kind="trend",
                             desc="Kaufman 效率比：净位移 / 路径长"),
    "vol_of_vol": dict(fn=_raw_vol_of_vol, direction="low", native=None, kind="level",
                       desc="波动率的波动率，支持 estimator"),
}

# 复合方案的默认成员：水平型两个 + 相对型一个，兼顾"憋了多久"和"刚开始憋"。
# trend 类不混入默认复合：它衡量方向性，纯波动率下降时不响应。
_DEFAULT_COMPOSITE = ("bb_width", "atr_pct", "hv_ratio")


# =============================================================================
# 三、批量接口（离线 / 因子 / 研究）
# =============================================================================


def _extract_ohlcv(df: pd.DataFrame):
    """从 DataFrame 抽 OHLCV，列名大小写不敏感，volume 缺失时填 nan。"""
    cols = {c.lower(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return _to_float_array(df[cols[n]].to_numpy())
        return None

    o = pick("open")
    h = pick("high")
    l = pick("low")
    c = pick("close")
    v = pick("volume", "vol")
    if c is None or h is None or l is None:
        raise ValueError("DataFrame 至少需要 high / low / close 三列")
    if o is None:
        o = c.copy()
    if v is None:
        v = np.full_like(c, np.nan)
    return o, h, l, c, v


def raw_series(df: pd.DataFrame, scheme: str = "bb_width", **params) -> pd.Series:
    """只算原始指标，不归一。"""
    if scheme not in SCHEMES:
        raise KeyError(f"未知方案 {scheme!r}，可选：{sorted(SCHEMES)}")
    o, h, l, c, v = _extract_ohlcv(df)
    raw = SCHEMES[scheme]["fn"](o, h, l, c, v, **params)
    return pd.Series(raw, index=df.index, name=f"{scheme}_raw")


def _normalize(raw: np.ndarray, scheme: str, normalize: str, lookback: int, **params) -> np.ndarray:
    spec = SCHEMES[scheme]
    if normalize == "native":
        if spec["native"] is None:
            raise ValueError(f"方案 {scheme!r} 没有原生归一，请用 percentile / minmax")
        return spec["native"](raw, **params)
    if normalize == "percentile":
        p = _rolling_percentile(raw, lookback)
    elif normalize == "minmax":
        p = _rolling_minmax(raw, lookback)
    else:
        raise ValueError(f"未知 normalize={normalize!r}，可选 percentile / minmax / native")
    return p if spec["direction"] == "high" else 1.0 - p


def score_series(
    df: pd.DataFrame,
    scheme: Union[str, Sequence[str]] = "bb_width",
    normalize: str = "percentile",
    lookback: int = 250,
    weights: Optional[Sequence[float]] = None,
    **params,
) -> pd.Series:
    """对一段 OHLCV 批量计算压缩分数，返回与 df 同索引的 Series，值域 [0,1]，数据不足为 nan。

    scheme 可传单个名字，或名字列表 / "composite" 表示复合（各成员分数加权平均）。
    params 里的方案专属参数会透传给所有成员；也可用 "<scheme>__<param>" 形式给单个成员传参，
    例如 score_series(df, ["bb_width","atr_pct"], bb_width__window=20, atr_pct__window=14)。
    """
    if isinstance(scheme, str) and scheme == "composite":
        scheme = list(_DEFAULT_COMPOSITE)
    if not isinstance(scheme, str):
        members = list(scheme)
        w = np.ones(len(members)) if weights is None else np.asarray(weights, dtype=float)
        if len(w) != len(members):
            raise ValueError("weights 长度须与 scheme 列表一致")
        parts = []
        for m in members:
            p = {k: v for k, v in params.items() if "__" not in k}
            prefix = m + "__"
            p.update({k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)})
            parts.append(score_series(df, m, normalize=normalize, lookback=lookback, **p).to_numpy())
        mat = np.vstack(parts)
        mask = ~np.isnan(mat)
        wsum = (mask * w[:, None]).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.nansum(mat * w[:, None], axis=0) / wsum
        out[wsum == 0] = np.nan
        return pd.Series(out, index=df.index, name="composite_score")

    if scheme not in SCHEMES:
        raise KeyError(f"未知方案 {scheme!r}，可选：{sorted(SCHEMES)} 或 'composite'")
    o, h, l, c, v = _extract_ohlcv(df)
    raw = SCHEMES[scheme]["fn"](o, h, l, c, v, **params)
    score = _normalize(raw, scheme, normalize, lookback, **params)
    return pd.Series(score, index=df.index, name=f"{scheme}_score")


# ---- 持续时间特征 ---------------------------------------------------------------
# 分数是瞬时值，0.9 可能刚到也可能已停留 30 根。突破交易的经验是压缩持续越久、释放越猛，
# 所以额外提供 duration（连续 >= threshold 的 bar 数）以及把 duration 折进分数的合成量。


def _run_length_above(score: np.ndarray, threshold: float) -> np.ndarray:
    """连续 score >= threshold 的 bar 数；不满足处为 0；score 为 nan 处为 nan（且打断计数）。"""
    n = len(score)
    out = np.zeros(n)
    run = 0
    for i in range(n):
        s = score[i]
        if np.isnan(s):
            out[i] = np.nan
            run = 0
        elif s >= threshold:
            run += 1
            out[i] = run
        else:
            run = 0
    return out


def duration_series(score: pd.Series, threshold: float = 0.8) -> pd.Series:
    """由分数序列算持续时间序列（连续 >= threshold 的根数）。"""
    out = _run_length_above(score.to_numpy(dtype=float), threshold)
    return pd.Series(out, index=score.index, name="duration")


def _duration_factor(duration: np.ndarray, half_life: float, cap: float) -> np.ndarray:
    """duration -> [0,1]：1 - exp(-ln2 · d / half_life)，再按 cap 截断。half_life 根时到 0.5。"""
    d = np.clip(np.nan_to_num(duration, nan=0.0), 0.0, cap)
    return 1.0 - np.exp(-math.log(2.0) * d / half_life)


def score_with_duration_series(
    score: pd.Series,
    threshold: float = 0.8,
    half_life: float = 10.0,
    cap: float = 60.0,
    blend: float = 0.5,
) -> pd.Series:
    """把持续时间折进分数：out = (1-blend)·score + blend·score·f(duration)。

    - 分数未过 threshold 时 duration=0，f=0，out = (1-blend)·score，保留原分数信息但打折；
    - 刚过 threshold 时 out 从 (1-blend)·score 起步，随着持续根数增加向 score 逼近；
    - half_life 根后 f=0.5，cap 根后不再增长。
    blend=0 退化为原分数；blend=1 时只有持续压缩才有分。
    """
    s = score.to_numpy(dtype=float)
    d = _run_length_above(s, threshold)
    f = _duration_factor(d, half_life, cap)
    out = (1.0 - blend) * s + blend * s * f
    return pd.Series(out, index=score.index, name="score_with_duration")


# =============================================================================
# 四、有状态类（策略内嵌：warmup + 逐 bar update）
# =============================================================================


class VolCompression:
    """单品种波动压缩衡量器。

    参数
    ----
    scheme    : 方案名或方案列表 / "composite"
    symbol    : 合约代码（仅做标识与归一，不影响计算）
    period    : K 线级别标签，如 "1d" "15m"，与 future_api_quotation 的 period 一致；仅做标识
    window    : 方案主窗口
    lookback  : 百分位 / minmax 归一的回看长度；<=0 表示用全部历史
    normalize : "percentile" | "minmax" | "native"
    max_buffer: 内部环形缓冲上限，默认自动 = lookback + 6*window + 50
    **params  : 方案专属参数（n_std, kc_mult, long_window, smooth ...）
    """

    def __init__(
        self,
        scheme: Union[str, Sequence[str]] = "bb_width",
        symbol: Optional[str] = None,
        period: str = "1d",
        window: int = 20,
        lookback: int = 250,
        normalize: str = "percentile",
        max_buffer: Optional[int] = None,
        **params,
    ):
        if isinstance(scheme, str) and scheme != "composite" and scheme not in SCHEMES:
            raise KeyError(f"未知方案 {scheme!r}，可选：{sorted(SCHEMES)} 或 'composite'")
        self.scheme = scheme
        self.symbol = normalize_symbol(symbol) if symbol else None
        self.period = period
        self.window = int(window)
        self.lookback = int(lookback)
        self.normalize = normalize
        self.params = dict(params)
        long_w = int(params.get("long_window") or self.window * 5)
        need = max(self.window, long_w) * 6 + (self.lookback if self.lookback > 0 else 0) + 50
        self.max_buffer = int(max_buffer or need)
        self._buf: deque = deque(maxlen=self.max_buffer)  # 每项 (o,h,l,c,v)
        self._keys: deque = deque(maxlen=self.max_buffer)  # 去重键（日期/时间）
        self._cache_key = None
        self._cache = (np.nan, np.nan)
        self._hist_cache_key = None
        self._hist_cache: Optional[pd.Series] = None

    # ---- 喂数 -----------------------------------------------------------------
    def reset(self):
        self._buf.clear()
        self._keys.clear()
        self._cache_key = None
        self._hist_cache_key = None

    def warmup(self, df: pd.DataFrame, key_col: Optional[str] = None):
        """喂一段历史 OHLCV（按时间升序）。可重复调用，重复键会被跳过。"""
        if df is None or len(df) == 0:
            return self
        o, h, l, c, v = _extract_ohlcv(df)
        if key_col is None:
            for cand in ("datetime", "date_time", "time", "date", "trade_date"):
                if cand in df.columns:
                    key_col = cand
                    break
        keys = df[key_col].astype(str).to_numpy() if key_col else [None] * len(df)
        for i in range(len(df)):
            self._push(o[i], h[i], l[i], c[i], v[i], keys[i])
        return self

    def update(self, bar, key=None):
        """喂当前一根 bar。bar 可以是 panda_backtest 的 Bar 对象、dict 或 pandas 行。"""
        get = self._getter(bar)
        o = get("open")
        h = get("high")
        l = get("low")
        c = get("close")
        v = get("volume")
        if c is None or (isinstance(c, float) and np.isnan(c)) or c == 0:
            return self  # 无效 bar（引擎在停牌/缺数据时会给空 Bar）
        if key is None:
            d = get("date")
            t = get("time")
            key = f"{d}_{t}" if t not in (None, 0, "") else (str(d) if d not in (None, 0, "") else None)
        self._push(o if o is not None else c, h if h is not None else c, l if l is not None else c, c,
                   v if v is not None else np.nan, key)
        return self

    @staticmethod
    def _getter(bar) -> Callable[[str], object]:
        if isinstance(bar, dict):
            return lambda k: bar.get(k)
        if isinstance(bar, pd.Series):
            return lambda k: bar[k] if k in bar.index else None
        return lambda k: getattr(bar, k, None)

    def _push(self, o, h, l, c, v, key):
        if key is not None and len(self._keys) and self._keys[-1] == key:
            self._buf[-1] = (float(o), float(h), float(l), float(c), float(v))  # 同键覆盖（盘中刷新）
            self._cache_key = None
            return
        self._buf.append((float(o), float(h), float(l), float(c), float(v)))
        self._keys.append(key)
        self._cache_key = None

    # ---- 计算 -----------------------------------------------------------------
    def __len__(self):
        return len(self._buf)

    def to_frame(self) -> pd.DataFrame:
        arr = np.asarray(self._buf, dtype=float).reshape(-1, 5)
        return pd.DataFrame(arr, columns=["open", "high", "low", "close", "volume"])

    def _compute(self):
        """计算并缓存整条分数序列与最后一个 raw；同一缓冲状态下只算一次。"""
        if self._cache_key == len(self._buf) and len(self._buf):
            return self._cache
        if len(self._buf) < 2:
            self._cache = (np.nan, np.nan)
            self._hist_cache = pd.Series(dtype=float)
            self._cache_key = len(self._buf)
            return self._cache
        df = self.to_frame()
        try:
            hist = score_series(df, self.scheme, normalize=self.normalize, lookback=self.lookback,
                                window=self.window, **self.params)
            sc = hist.iloc[-1]
            if isinstance(self.scheme, str) and self.scheme != "composite":
                rw = raw_series(df, self.scheme, window=self.window, **self.params).iloc[-1]
            else:
                rw = np.nan
        except Exception:
            hist, sc, rw = pd.Series(np.nan, index=df.index), np.nan, np.nan
        self._hist_cache = hist
        self._cache = (float(sc), float(rw))
        self._cache_key = len(self._buf)
        return self._cache

    def score(self) -> float:
        """当前压缩分数 [0,1]；数据不足 nan。"""
        return self._compute()[0]

    def raw(self) -> float:
        """当前原始指标值（复合方案为 nan）。"""
        return self._compute()[1]

    def is_compressed(self, threshold: float = 0.8) -> bool:
        s = self.score()
        return bool(not np.isnan(s) and s >= threshold)

    def history(self) -> pd.Series:
        """缓冲区内全部历史分数（研究用）。"""
        self._compute()
        return self._hist_cache if self._hist_cache is not None else pd.Series(dtype=float)

    # ---- 持续时间 ---------------------------------------------------------------
    def duration(self, threshold: float = 0.8) -> int:
        """当前连续 score >= threshold 的 bar 数（含当前）；数据不足返回 0。

        注意：只能统计缓冲区内的历史，若压缩持续超过 max_buffer 根会被截断。
        """
        h = self.history()
        if len(h) == 0 or np.isnan(h.iloc[-1]):
            return 0
        d = _run_length_above(h.to_numpy(dtype=float), threshold)[-1]
        return 0 if np.isnan(d) else int(d)

    def score_with_duration(self, threshold: float = 0.8, half_life: float = 10.0,
                            cap: float = 60.0, blend: float = 0.5) -> float:
        """把持续时间折进分数，语义同 score_with_duration_series。数据不足 nan。"""
        s = self.score()
        if np.isnan(s):
            return np.nan
        d = self.duration(threshold)
        f = float(_duration_factor(np.array([d], dtype=float), half_life, cap)[0])
        return (1.0 - blend) * s + blend * s * f

    def __repr__(self):
        return (f"VolCompression(scheme={self.scheme!r}, symbol={self.symbol!r}, period={self.period!r}, "
                f"window={self.window}, lookback={self.lookback}, normalize={self.normalize!r}, n={len(self)})")


class VolCompressionPool:
    """多品种池：同一套参数，按 symbol 各自维护状态。"""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._m: Dict[str, VolCompression] = {}

    def get(self, symbol: str) -> VolCompression:
        s = normalize_symbol(symbol)
        if s not in self._m:
            self._m[s] = VolCompression(symbol=s, **self.kwargs)
        return self._m[s]

    def warmup(self, symbol: str, df: pd.DataFrame, **kw):
        return self.get(symbol).warmup(df, **kw)

    def update(self, symbol: str, bar, **kw):
        return self.get(symbol).update(bar, **kw)

    def score(self, symbol: str) -> float:
        return self.get(symbol).score()

    def scores(self) -> Dict[str, float]:
        return {s: vc.score() for s, vc in self._m.items()}

    def symbols(self) -> List[str]:
        return list(self._m)


# =============================================================================
# 五、panda_factor 因子壳
# =============================================================================


def build_factor_class(Factor, scheme="bb_width", normalize="percentile", lookback=250, window=20, **params):
    """生成一个符合 panda_factor 规范的因子类。

    用法（在 panda_factor 环境里）:
        VolCompressionFactor = build_factor_class(Factor, scheme="squeeze", window=20)
    calculate() 接收 factors['open'/'high'/'low'/'close'/'volume']（[symbol,date] MultiIndex Series），
    返回同索引的 Series。
    """

    class VolCompressionFactor(Factor):  # type: ignore[misc,valid-type]
        def calculate(self, factors):
            frames = {k: factors[k] for k in ("open", "high", "low", "close", "volume") if k in factors}
            df = pd.DataFrame(frames)
            idx_names = list(df.index.names)
            sym_level = "symbol" if "symbol" in idx_names else idx_names[0]
            date_level = "date" if "date" in idx_names else idx_names[-1]
            out = []
            for sym, g in df.groupby(level=sym_level, sort=False):
                g = g.sort_index(level=date_level)
                s = score_series(g, scheme, normalize=normalize, lookback=lookback, window=window, **params)
                out.append(s)
            res = pd.concat(out).reindex(df.index)
            res.name = "value"
            return res

    VolCompressionFactor.__name__ = f"VolCompressionFactor_{scheme if isinstance(scheme, str) else 'composite'}"
    return VolCompressionFactor


# =============================================================================
# 六、便捷：从 panda_backtest 历史行情接口预热
# =============================================================================


def warmup_from_quotation(vc: VolCompression, quotation_fn: Callable, end_date: str,
                          n_bars: Optional[int] = None, start_date: Optional[str] = None,
                          inclusive: bool = False) -> VolCompression:
    """用 panda_backtest 的 future_api_quotation 预热。

    quotation_fn : 传入 future_api_quotation 本身
    end_date     : yyyyMMdd；inclusive=False 时只取 < end_date 的数据（避免前视）
    n_bars       : 需要的 bar 数，默认 vc.max_buffer；start_date 未给时按自然日粗估往前推
    """
    if vc.symbol is None:
        raise ValueError("vc.symbol 为空，无法拉行情")
    n_bars = n_bars or vc.max_buffer
    if start_date is None:
        per_day = {"1d": 1, "1h": 6, "30m": 12, "15m": 24, "5m": 72, "1m": 360}.get(vc.period, 1)
        days = int(n_bars / per_day * 1.6) + 10
        start_date = (pd.Timestamp(end_date) - pd.Timedelta(days=days)).strftime("%Y%m%d")
    df = quotation_fn(symbol_list=[vc.symbol], start_date=start_date, end_date=end_date, period=vc.period)
    if df is None or len(df) == 0:
        return vc
    dcol = "date" if "date" in df.columns else ("trade_date" if "trade_date" in df.columns else None)
    if dcol and not inclusive:
        df = df[df[dcol].astype(str) < str(end_date)]
    sort_cols = [c for c in (dcol, "time", "datetime") if c and c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)
    if len(df) > n_bars:
        df = df.iloc[-n_bars:]
    return vc.warmup(df)
