# -*- coding: utf-8 -*-
"""vol_compression 单元测试：合成数据，不依赖网络。运行：python -m pytest test_vol_compression.py -q"""
import numpy as np
import pandas as pd
import pytest

from vol_compression import (
    ESTIMATORS,
    SCHEMES,
    VolCompression,
    VolCompressionPool,
    build_factor_class,
    duration_series,
    normalize_symbol,
    raw_series,
    score_series,
    score_with_duration_series,
)


def make_ohlcv(n=600, seed=0, regime=None) -> pd.DataFrame:
    """合成 OHLCV。regime: None=恒定波动；"squeeze"=后 1/3 段波动缩到 1/5。"""
    rng = np.random.default_rng(seed)
    vol = np.full(n, 0.015)
    if regime == "squeeze":
        vol[int(n * 2 / 3):] = 0.003
    r = rng.normal(0, 1, n) * vol
    close = 3000 * np.exp(np.cumsum(r))
    spread = np.abs(rng.normal(0, 1, n)) * vol * close
    high = close + spread
    low = close - spread
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    dates = pd.bdate_range("2023-01-02", periods=n).strftime("%Y%m%d")
    return pd.DataFrame(dict(date=dates, open=open_, high=high, low=low, close=close,
                             volume=rng.integers(1e4, 1e5, n)))


# ---------- 基础 ----------

def test_normalize_symbol_order_style():
    """默认 order 风格：引擎下单 API 只认全称后缀（源码 api.py buy_open 校验）。"""
    assert normalize_symbol("AG2509.SHF") == "AG2509.SHFE"
    assert normalize_symbol("AG2509.SHFE") == "AG2509.SHFE"
    assert normalize_symbol("rb2601.shf") == "RB2601.SHFE"
    assert normalize_symbol("AG_DOMINANT.SHF") == "AG88.SHFE"
    assert normalize_symbol("IC2501.CFE") == "IC2501.CFFEX"
    assert normalize_symbol("A2505.DCE") == "A2505.DCE"
    assert normalize_symbol("AG88") == "AG88"


def test_normalize_symbol_data_style():
    """data 风格：与 future_api_quotation 返回的 symbol 列一致。"""
    assert normalize_symbol("AG2509.SHFE", style="data") == "AG2509.SHF"
    assert normalize_symbol("IC2501.CFFEX", style="data") == "IC2501.CFE"
    assert normalize_symbol("AG_DOMINANT.SHF", style="data") == "AG88.SHF"


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_every_scheme_in_unit_range(scheme):
    df = make_ohlcv()
    s = score_series(df, scheme, window=20, lookback=120)
    assert len(s) == len(df)
    valid = s.dropna()
    assert len(valid) > len(df) // 2, f"{scheme} 有效值太少"
    assert valid.between(0, 1).all(), f"{scheme} 分数越界"


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_every_scheme_raw_no_exception(scheme):
    df = make_ohlcv(n=300)
    r = raw_series(df, scheme, window=20)
    assert len(r) == len(df)
    assert r.dropna().size > 0


def test_native_normalize_available_only_for_some():
    df = make_ohlcv()
    for sc in ("squeeze", "hv_ratio", "choppiness"):
        s = score_series(df, sc, normalize="native", window=20)
        assert s.dropna().between(0, 1).all()
    with pytest.raises(ValueError):
        score_series(df, "bb_width", normalize="native")


def test_unknown_scheme_raises():
    with pytest.raises(KeyError):
        score_series(make_ohlcv(100), "no_such_scheme")
    with pytest.raises(KeyError):
        VolCompression(scheme="no_such_scheme")


def test_insufficient_data_returns_nan_not_raise():
    df = make_ohlcv(n=5)
    for sc in SCHEMES:
        s = score_series(df, sc, window=20, lookback=100)
        assert s.isna().all()
    vc = VolCompression("bb_width", window=20)
    assert np.isnan(vc.score())
    vc.update(dict(open=1, high=1, low=1, close=1, volume=1, date=20240101))
    assert np.isnan(vc.score())


# ---------- 语义：压缩段分数应显著高于正常段 ----------

LEVEL = [k for k, v in SCHEMES.items() if v["kind"] == "level"]
RELATIVE = [k for k, v in SCHEMES.items() if v["kind"] == "relative"]


@pytest.mark.parametrize("scheme", LEVEL + ["composite"])
def test_level_schemes_score_high_after_squeeze(scheme):
    """水平型：波动从 1.5% 骤降到 0.3% 后的 60 根 bar，分数应明显高于正常段。

    百分位归一是自适应基线：压缩持续超过 lookback 后回看窗口里全是低波动 bar，
    分数会回落到 0.5 附近，这是设计行为，所以只比较切换后的早期段。
    """
    df = make_ohlcv(n=600, regime="squeeze", seed=1)
    s = score_series(df, scheme, window=20, lookback=200)
    normal = s.iloc[240:360].mean()
    early_squeeze = s.iloc[420:480].mean()
    assert early_squeeze > normal + 0.15, f"{scheme}: squeezed={early_squeeze:.3f} normal={normal:.3f}"


@pytest.mark.parametrize("scheme", RELATIVE)
def test_relative_schemes_spike_at_transition(scheme):
    """相对型（比率）：只在波动由高转低的切换期响应，切换后 25 根 bar 内分数应飙高。"""
    df = make_ohlcv(n=600, regime="squeeze", seed=1)
    s = score_series(df, scheme, window=20, lookback=200)
    normal = s.iloc[240:360].mean()
    transition = s.iloc[400:425].mean()
    assert transition > normal + 0.12, f"{scheme}: transition={transition:.3f} normal={normal:.3f}"


@pytest.mark.parametrize("scheme", ["bb_width", "atr_pct", "hv", "composite"])
def test_expanding_lookback_keeps_late_squeeze_high(scheme):
    """lookback=0（扩张窗口）时基线不漂移，压缩后期分数仍应保持高位。"""
    df = make_ohlcv(n=600, regime="squeeze", seed=1)
    s = score_series(df, scheme, window=20, lookback=0)
    assert s.iloc[510:].mean() > 0.6, f"{scheme}: late={s.iloc[510:].mean():.3f}"


# ---------- 有状态类与批量结果一致 ----------

def test_stateful_matches_batch():
    df = make_ohlcv(n=400, seed=2)
    vc = VolCompression("bb_width", symbol="RB2601.SHF", window=20, lookback=100)
    vc.warmup(df.iloc[:300])
    for _, row in df.iloc[300:].iterrows():
        vc.update(row)
    batch = score_series(df, "bb_width", window=20, lookback=100).iloc[-1]
    assert abs(vc.score() - batch) < 1e-12
    assert vc.symbol == "RB2601.SHFE"
    assert not np.isnan(vc.raw())


def test_update_dedup_same_key_overwrites():
    vc = VolCompression("atr_pct", window=5, lookback=20)
    df = make_ohlcv(n=60)
    vc.warmup(df)
    n0 = len(vc)
    last = df.iloc[-1].to_dict()
    vc.update(last)  # 同一天再喂一次
    assert len(vc) == n0
    last["close"] *= 1.01
    vc.update(last)  # 同键覆盖
    assert len(vc) == n0
    assert vc.to_frame()["close"].iloc[-1] == pytest.approx(last["close"])


def test_update_accepts_bar_like_object():
    class Bar:  # 模拟 panda_backtest 的 BarQuotationData
        def __init__(self, **kw):
            self.__dict__.update(kw)

    vc = VolCompression("choppiness", window=5, lookback=30)
    df = make_ohlcv(n=80)
    for _, r in df.iterrows():
        vc.update(Bar(open=r.open, high=r.high, low=r.low, close=r.close, volume=r.volume,
                      date=int(r.date), time=0))
    assert 0 <= vc.score() <= 1


def test_update_ignores_empty_bar():
    vc = VolCompression("hv", window=5)
    vc.warmup(make_ohlcv(n=50))
    n0 = len(vc)
    vc.update(dict(open=0.0, high=0.0, low=0.0, close=0.0, volume=0.0))  # 引擎的空 Bar
    assert len(vc) == n0


def test_buffer_is_bounded():
    vc = VolCompression("bb_width", window=10, lookback=50, max_buffer=120)
    vc.warmup(make_ohlcv(n=1000))
    assert len(vc) == 120
    assert not np.isnan(vc.score())


def test_history_length():
    vc = VolCompression("bb_width", window=10, lookback=30)
    vc.warmup(make_ohlcv(n=100))
    h = vc.history()
    assert len(h) == 100


def test_composite_and_per_member_params():
    df = make_ohlcv(n=400)
    s1 = score_series(df, ["bb_width", "atr_pct"], lookback=100, window=20)
    s2 = score_series(df, ["bb_width", "atr_pct"], lookback=100, bb_width__window=20, atr_pct__window=14,
                      weights=[0.7, 0.3])
    assert s1.dropna().between(0, 1).all()
    assert s2.dropna().between(0, 1).all()
    assert not np.allclose(s1.dropna().tail(50), s2.dropna().tail(50))
    with pytest.raises(ValueError):
        score_series(df, ["bb_width", "atr_pct"], weights=[1.0])


def test_pool():
    pool = VolCompressionPool(scheme="squeeze", window=20, lookback=100)
    for i, sym in enumerate(["RB2601.SHFE", "HC2601.SHF", "I2601.DCE"]):
        pool.warmup(sym, make_ohlcv(n=300, seed=i))
    assert set(pool.symbols()) == {"RB2601.SHFE", "HC2601.SHFE", "I2601.DCE"}
    sc = pool.scores()
    assert all(0 <= v <= 1 for v in sc.values())


def test_factor_shell():
    class Factor:  # 模拟 panda_factor.Factor 基类
        pass

    F = build_factor_class(Factor, scheme="bb_width", window=10, lookback=50)
    frames = []
    for i, sym in enumerate(["RB88", "HC88"]):
        d = make_ohlcv(n=120, seed=i)
        d["symbol"] = sym
        frames.append(d)
    big = pd.concat(frames).set_index(["symbol", "date"])
    factors = {c: big[c] for c in ("open", "high", "low", "close", "volume")}
    res = F().calculate(factors)
    assert isinstance(res, pd.Series)
    assert res.name == "value"
    assert res.index.equals(big.index)
    assert res.dropna().between(0, 1).all()
    assert res.dropna().size > 100


# ---------- ② 高效波动率估计量 ----------

def make_gbm_ohlc(n=1500, sigma=0.01, seed=7, steps=1000):
    """用日内 GBM 路径生成有真实 high/low 的 OHLC，真实每日波动率已知 = sigma。

    steps 要够大：离散采样会系统性低估 high/low 极值（Parkinson 离散偏差），50 步时
    基于高低价的估计量会低估约 10%，1000 步时收敛到 3% 以内。
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / steps
    o = np.empty(n); h = np.empty(n); l = np.empty(n); c = np.empty(n)
    p = 100.0
    for i in range(n):
        path = p * np.exp(np.cumsum(rng.normal(0, sigma * np.sqrt(dt), steps)))
        o[i] = p; h[i] = max(p, path.max()); l[i] = min(p, path.min()); c[i] = path[-1]
        p = c[i]
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=1.0))


@pytest.mark.parametrize("est", ESTIMATORS)
def test_estimators_unbiased_on_gbm(est):
    """无跳空、无漂移的 GBM 上，五种估计量的长期均值都应接近真实 sigma。"""
    df = make_gbm_ohlc()
    hv = raw_series(df, "hv", window=20, estimator=est).dropna()
    assert abs(hv.mean() / 0.01 - 1.0) < 0.05, f"{est}: mean={hv.mean():.5f}"


def test_range_estimators_more_efficient_than_close():
    """同窗口下，用高低价的估计量对真实波动率的估计误差应明显小于 close-to-close。"""
    df = make_gbm_ohlc()
    err = {}
    for est in ESTIMATORS:
        hv = raw_series(df, "hv", window=20, estimator=est).dropna()
        err[est] = np.sqrt(((hv - 0.01) ** 2).mean())
    for est in ("parkinson", "garman_klass", "rogers_satchell", "yang_zhang"):
        assert err[est] < err["close"] * 0.65, f"{est} rmse={err[est]:.5f} close rmse={err['close']:.5f}"


def test_estimator_flows_into_ratio_and_vov():
    df = make_gbm_ohlc(n=800)
    for sc in ("hv_ratio", "vol_of_vol"):
        a = score_series(df, sc, window=10, estimator="close")
        b = score_series(df, sc, window=10, estimator="garman_klass")
        assert b.dropna().between(0, 1).all()
        assert not np.allclose(a.dropna().tail(100), b.dropna().tail(100))


def test_unknown_estimator_raises():
    with pytest.raises(ValueError):
        raw_series(make_ohlcv(100), "hv", window=10, estimator="nope")


def test_close_estimator_matches_classic_formula():
    """estimator=close 与经典 close-to-close 公式逐位一致（v0.1 默认行为）。"""
    df = make_ohlcv(300)
    r = np.log(df.close).diff().rolling(20).std(ddof=1)
    hv = raw_series(df, "hv", window=20, estimator="close")
    assert np.allclose(hv.dropna(), r.dropna())


def test_default_estimator_is_garman_klass():
    df = make_ohlcv(300)
    assert np.allclose(raw_series(df, "hv", window=20).dropna(),
                       raw_series(df, "hv", window=20, estimator="garman_klass").dropna())


# ---------- ④ 持续时间特征 ----------

def test_duration_series_basic():
    s = pd.Series([np.nan, 0.5, 0.9, 0.95, 0.85, 0.3, 0.9, np.nan, 0.9, 0.9])
    d = duration_series(s, threshold=0.8)
    expect = [np.nan, 0, 1, 2, 3, 0, 1, np.nan, 1, 2]
    for a, b in zip(d.tolist(), expect):
        assert (np.isnan(a) and np.isnan(b)) or a == b


def test_score_with_duration_semantics():
    s = pd.Series([0.9] * 80)
    out = score_with_duration_series(s, threshold=0.8, half_life=10, cap=60, blend=0.5)
    assert out.iloc[0] == pytest.approx(0.5 * 0.9 + 0.5 * 0.9 * (1 - 2 ** (-1 / 10)))
    assert out.is_monotonic_increasing
    assert out.iloc[-1] == pytest.approx(out.iloc[59])          # cap 后不再增长
    assert out.iloc[-1] < 0.9 and out.iloc[-1] > 0.85            # 逼近但不超过原分数
    below = score_with_duration_series(pd.Series([0.7] * 5), threshold=0.8, blend=0.5)
    assert np.allclose(below, 0.35)                              # 未过阈值只剩 (1-blend)·score
    same = score_with_duration_series(s, blend=0.0)
    assert (same == 0.9).all()                                   # blend=0 退化为原分数


def test_stateful_duration_matches_batch():
    df = make_ohlcv(n=500, regime="squeeze", seed=3)
    vc = VolCompression("bb_width", window=20, lookback=150)
    vc.warmup(df.iloc[:350])
    for _, row in df.iloc[350:].iterrows():
        vc.update(row)
    hist = score_series(df, "bb_width", window=20, lookback=150)
    assert vc.duration(0.7) == int(duration_series(hist, 0.7).iloc[-1])
    assert vc.score_with_duration(0.7) == pytest.approx(score_with_duration_series(hist, 0.7).iloc[-1])


def test_duration_grows_in_squeeze_regime():
    """扩张窗口下，压缩段的 duration 应远大于正常段（正常段随机也会出现短连续高分，所以比最大值）。"""
    df = make_ohlcv(n=600, regime="squeeze", seed=1)
    s = score_series(df, "hv", window=20, lookback=0)
    d = duration_series(s, threshold=0.7)
    assert d.iloc[400:].max() >= 60, f"压缩段 duration 最大值={d.iloc[400:].max()}"
    assert d.iloc[400:].max() > 2 * d.iloc[100:400].max()


def test_duration_zero_when_insufficient():
    vc = VolCompression("bb_width", window=20)
    assert vc.duration() == 0
    assert np.isnan(vc.score_with_duration())
