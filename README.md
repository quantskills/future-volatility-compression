<!-- LIANGSHUYUAN:BADGE:START -->
<div align="center">

[![量枢院](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2&message=Quant+Pivot+Academy&color=0f172a&style=for-the-badge)](https://lsy.quant789.com/)
[![期次](https://img.shields.io/static/v1?label=%E6%9C%9F%E6%AC%A1&message=%E9%87%8F%E6%9E%A2%E9%99%A2%E4%B8%89%E6%9C%9F&color=0e6ba8&style=for-the-badge)](https://github.com/quantskills/LiangShuYuan)
[![成员](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2%E6%88%90%E5%91%98&message=%E6%88%BF%E9%93%8E&color=d97706&style=for-the-badge)](https://lsy.quant789.com/honors)

**🏛️ 量枢院（Quant Pivot Academy）共创成果** · **量枢院三期（2026年8月）** · 编号 `TS-LSY03-006` · 作者：**房铎**

量枢院是 PandaAI 生态中的 AI 量化研究共建社区 · [🏛️ 量枢院官网](https://lsy.quant789.com/) · [🏆 公开荣誉榜](https://lsy.quant789.com/honors) · [📚 全部往期成果](https://github.com/quantskills/LiangShuYuan) · [🌐 三平台策略展厅](https://quantskills.github.io/LiangShuYuan/)

</div>

---
<!-- LIANGSHUYUAN:BADGE:END -->

# vol_compression — 期货波动压缩衡量模块

面向 PandaAI Qube / `panda_backtest` 策略框架。**单文件、零第三方依赖（仅 numpy + pandas）**，整段粘进任意 Qube 策略即可用。

```
交付文件（压缩包内，可独立使用，不含任何凭证）
├── vol_compression.py         核心模块（粘到 Qube 策略顶部）
├── qube_strategy_example.py   Qube 期货策略示例：压缩 -> 突破跟随
├── README.md                  本文件
└── test_vol_compression.py    62 个单元测试（合成数据，不联网；python -m pytest -q）

开发/验证脚本（留在开发目录 qube-research/，不随包分发；需 panda_data 凭证或引擎源码）
├── demo_real_data.py          v0.1 真实日线验证（RB / AU / M）
├── demo_v2_real_data.py       v0.2 估计量对比 + duration 分桶（5 品种 2020-2025）
├── replay_strategy_local.py   假引擎本地回放策略示例
├── ../compat_test_real_engine.py    真实引擎组件兼容测试（依赖 ../panda_quantflow/ 源码）
├── ../引擎兼容性核对报告.md          逐项核对表与修正详情（摘要见本文 5a 节）
└── ../Qube策略编写规范调研.md        Qube 与引擎调研笔记
```

## 1. 三个入口

| 场景 | 接口 |
|---|---|
| 策略内嵌（逐 bar 更新） | `VolCompression(scheme, symbol, period, window, lookback)` → `.warmup(df)` / `.update(bar)` / `.score()` / `.raw()` / `.duration(th)` / `.score_with_duration()` |
| 离线批量 / 研究 | `score_series(df, scheme, ...)`、`duration_series(score)`、`score_with_duration_series(score)` → 与 df 同索引的 `pd.Series` |
| 多品种池 | `VolCompressionPool(scheme=..., window=...)` → `.update(sym, bar)` / `.scores()` |
| panda_factor 因子壳 | `build_factor_class(Factor, scheme=...)` → 符合 `calculate(factors)` 规范的类 |

分数统一 **[0,1]，1 = 极度压缩**；数据不足返回 `nan`，永不抛异常。

## 2. 内置 10 种方案

| scheme | 类型 | 原始指标 | 说明 |
|---|---|---|---|
| `bb_width` | level | 布林带宽 / 中轨 | 最经典，默认 |
| `atr_pct` | level | ATR / close | 对跳空敏感 |
| `hv` | level | 已实现波动率 | `estimator` 五选一，默认 garman_klass；可 `annualize=True` |
| `donchian_width` | level | (HH−LL) / close | 区间型 |
| `vol_of_vol` | level | HV 的滚动标准差 | 低 = 波动稳定在低位；支持 `estimator` |
| `squeeze` | relative | 布林带宽 / 肯特纳通道宽 | TTM Squeeze，支持 `normalize="native"` |
| `hv_ratio` | relative | 短期 HV / 长期 HV | 支持 native 与 `estimator` |
| `range_contraction` | relative | 当前 TR / 窗口内最大 TR | NR-n 泛化 |
| `choppiness` | trend | Choppiness Index | 衡量震荡度而非波动幅度，支持 native |
| `efficiency_ratio` | trend | Kaufman 效率比 | 低 = 来回磨 |
| `composite` | — | bb_width + atr_pct + hv_ratio 等权 | 默认复合 |

**类型语义（重要）**
- **level**：衡量波动的绝对水平相对历史（`lookback`）的百分位。压缩持续多久分数都高。
- **relative**：尺度不变比率，只在波动"由高转低"的切换期响应；窗口整体进入低波动后回归中性。适合捕捉"刚开始憋"，不适合判断"已经憋了很久"。
- **trend**：衡量方向性/趋势效率，纯波动率下降时不一定响应。默认复合不含此类。

任意组合：`score_series(df, ["bb_width","atr_pct"], weights=[0.7,0.3], bb_width__window=20, atr_pct__window=14)`。

## 3. 归一方式 `normalize`

- `percentile`（默认）：原始值在近 `lookback` 根中的滚动百分位，再按方向翻转。`lookback=0` 为扩张窗口（基线不漂移）。
- `minmax`：滚动 min-max。
- `native`：方案自带的绝对阈值归一（仅 `squeeze` / `hv_ratio` / `choppiness`），不依赖 lookback。

## 3a. 波动率估计量 `estimator`（v0.2 新增，作用于 hv / hv_ratio / vol_of_vol）

| estimator | 用到的价格 | 统计效率（相对 close） | 说明 |
|---|---|---|---|
| `close` | close | 1× | 经典 close-to-close，v0.1 行为 |
| `parkinson` | high, low | ≈5× | 只用日内极差 |
| `garman_klass` | open, high, low, close | ≈7× | **默认**。假设无跳空无漂移 |
| `rogers_satchell` | open, high, low, close | ≈6× | 趋势下无偏 |
| `yang_zhang` | 含前收 | ≈8×+ | 理论最优，含隔夜跳空项 |

2020-01 ~ 2025-06 五品种（RB/AU/M/CU/TA）实测，`hv` 分数（window=10）与未来 20 日波动放大比的 Spearman 相关：

| | close | parkinson | garman_klass | rogers_satchell | yang_zhang |
|---|---|---|---|---|---|
| 五品种均值 | 0.141 | 0.210 | **0.220** | 0.215 | 0.186 |
| hv 序列日度变化率标准差（噪声） | 0.14 | 0.07 | **0.06** | 0.07 | 0.08 |

garman_klass 预测力最高、噪声最低（约为 close 的 45%），故设为默认；同样 window 下响应更快且更稳，可把 hv 类方案的 window 从 20 缩到 10。yang_zhang 理论上更优但实测在 M、TA 上明显偏弱，隔夜项在国内商品期货夜盘制度下反而引入噪声。

## 3b. 持续时间特征 `duration`（v0.2 新增）

分数是瞬时值，0.9 可能刚到也可能已停留 30 根。新增：

- `duration_series(score, threshold=0.8)` / `vc.duration(threshold)`：连续 ≥ threshold 的 bar 数，nan 打断计数。
- `score_with_duration_series(score, threshold, half_life=10, cap=60, blend=0.5)` / `vc.score_with_duration(...)`：
  `out = (1-blend)·score + blend·score·(1 - 2^(-duration/half_life))`，duration 截断在 cap。
  blend=0 退化为原分数；未过阈值时 duration=0，只剩 (1-blend)·score。

实测（composite，threshold=0.75）按 duration 分桶后，未来 20 日波动放大比的中位数：

| duration | AU | CU | M | RB | TA |
|---|---|---|---|---|---|
| 1-3 根 | 1.00 | 1.09 | 0.96 | 0.95 | 0.98 |
| 4-10 根 | 1.08 | 1.18 | 1.00 | 0.96 | 1.00 |
| 11-20 根 | 1.22 | 1.25 | 0.97 | 1.09 | 1.00 |
| >20 根 | **1.61** | 1.12 | **1.30** | 1.10 | 0.94 |

AU、M、RB 上"憋得越久放得越大"成立且单调；CU 在 11-20 根处峰值；TA 无此效应（TA 分数 ≥0.75 的天数里 >20 根的占近一半，说明它长期低波动、压缩本身不是好信号）。
加 duration 后 composite 的整体 IC 提升很小（+0.00~+0.01），它的价值在于**分桶筛选**而不是提升线性相关——建议下游用 `duration >= N` 做过滤条件，而不是直接用 `score_with_duration` 替代 `score`。

**限制**：有状态类只能统计缓冲区内的历史，压缩持续超过 `max_buffer` 根时 duration 会被截断。

## 4. Qube 策略嵌入模板

```python
# ---- 把 vol_compression.py 全文粘到这里 ----

from panda_backtest.api.api import *
from panda_backtest.api.future_api import *

def initialize(context):
    context.acct = list(context.future_account_dict.keys())[0]   # 不写死账户
    context.sym = normalize_symbol("RB2601.SHFE")   # 下单 API 只认全称后缀
    context.vc = VolCompression(scheme="composite", symbol=context.sym, period="1d",
                                window=20, lookback=250)
    context.warmed = False

def before_trading(context):
    if not context.warmed:   # 只取 < now 的历史，避免前视
        warmup_from_quotation(context.vc, future_api_quotation, end_date=context.now)
        context.warmed = True

def handle_data(context, bar):
    s = context.vc.score()          # 昨日收盘后算好的分数；nan 表示数据不足
    px = bar[context.sym].last      # matching_type=1 时 = 开盘价 = 撮合价
    ...                             # 下游策略用 s 和 px 做决策

def after_trading(context):         # K 线收完再喂模块，避免前视
    from panda_backtest.backtest_common.data.quotation.quotation_data import QuotationData
    context.vc.update(QuotationData.get_instance().bar_dict[context.sym], key=str(context.now))
```

完整可运行版本见 `qube_strategy_example.py`。

## 5. 验证结果

- `pytest`：62 个用例全通过（值域、nan 安全、有状态 == 批量、去重覆盖、缓冲上限、因子壳、合成压缩段语义；v0.2 新增：五种估计量在 GBM 上无偏且效率高于 close、duration 语义与有状态一致性）。
- 真实数据（RB / AU / M 主连后复权 2023-01 ~ 2025-06，`demo_real_data.py`）：
  - 有状态逐 bar 更新与批量计算结果**逐位一致**。
  - 压缩分数与"未来 20 日已实现波动 / 当前 20 日波动"的 Spearman 相关：`hv` 0.37~0.49、`hv_ratio` 0.20~0.45、`atr_pct` 0.19~0.40、`composite` 0.09~0.32，方向符合"压缩之后放量"的预期；`choppiness` / `efficiency_ratio` / `squeeze` 在部分品种为负，印证它们衡量的是别的东西。
- 策略示例本地回放（RB 2024-01 ~ 2025-06）：3 次进入待突破、3 次突破开仓、3 次释放平仓，控制流全程无异常；与真实引擎组件跑出的 6 笔成交逐笔一致。

## 5a. 与开源引擎的严格兼容核对（2026-09-14）

用 `panda_quantflow` 开源引擎的**真实组件**（`FileStrategyLoader`、`Strategy`、`EventBus`、`StrategyContext`、`CoreContext`、`BarMap`、`api.buy_open` 等）原样 import 跑模块 + 策略示例，359 个交易日无异常，6 笔订单到达引擎 `place_future_order`。详见上级目录 `引擎兼容性核对报告.md` 与 `compat_test_real_engine.py`。

核对中修正的两处不兼容：
1. **下单 API 只认全称后缀**（`SHFE/CZCE/CFFEX/GFEX/DCE/INE`，源码 `api.py` 第 228-241 行），传 `.SHF` 会静默不下单。`normalize_symbol` 默认已改为归一到全称；`style="data"` 归一到简称与 `future_api_quotation` 对齐。引擎 README 里的 `.SHF` 下单示例以源码为准，是走不通的。
2. **`handle_data` 里 bar 含当日 close，但撮合价是开盘价**（`matching_type=1`，源码 `trade_time_manager.py` L160 + `reverse_operation_proxy.py` L137）。策略示例已改为：`after_trading` 里 `vc.update()`，`handle_data` 只读分数、用 `bar.last` 判突破。

## 6. 已知限制 / 待 Qube 实测

- `warmup_from_quotation` 依赖 `future_api_quotation` 返回含 `date` 列的 DataFrame；云端字段名若不同，Qube 的 AI 修复会处理。
- 主力合约换月：模块本身不感知换月，跨月跳空会短暂抬高波动指标。建议 warmup 用后复权主连数据（本地可用 `panda_data.get_future_daily_post`）。
- 分钟级：`period` 只是标签，计算逻辑与级别无关；但 Qube 是否开放分钟回测需实测。
- 滚动百分位是 O(n·lookback) 的 Python 循环，日线量级无感；若上 1 分钟线 + 大 lookback，可改用 `pd.Series.rolling().rank()`。
