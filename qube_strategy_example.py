# -*- coding: utf-8 -*-
"""
Qube / panda_backtest 期货策略示例：波动压缩 -> 突破跟随

把 vol_compression.py 的全部内容粘贴到本文件顶部（替换下面的 import 行），
整段贴进 Qube 即可运行；Qube 的 AI 会根据云端实际 API 名称做微调。

策略逻辑（示例，非投资建议）：
  - 用 composite 方案衡量螺纹钢主力合约的日线压缩分数
  - 分数 >= 0.85 进入"待突破"状态，记录当时的 20 日区间上下沿
  - 待突破状态下：价格突破上沿做多、跌破下沿做空，各 1 手
  - 持仓后：分数回落到 0.3 以下（波动已释放）或反向突破时平仓

引擎时序（源码 trade_time_manager.py 1d 分支 + reverse_operation_proxy.sys_handle_bar）：
  before_trading(08:30) -> handle_data(09:30, matching_type=1 时 bar.last=open) -> after_trading(15:00)
  handle_data 拿到的 bar 是当日完整 K 线（含 close），但撮合价是 bar.last。
  因此：模块 update 放在 after_trading（K 线已收完），handle_data 只读分数、用 bar.last 判突破，
  避免"用当日收盘判断、按当日开盘成交"的前视偏差。
"""

# ============ 把 vol_compression.py 全文粘到这里（Qube 沙箱里没有 pip 包）============
from vol_compression import VolCompression, warmup_from_quotation, normalize_symbol  # 本地测试用
# ======================================================================================

from panda_backtest.api.api import *
from panda_backtest.api.future_api import *
import numpy as np
import pandas as pd


def initialize(context):
    # 账户 ID 不写死，从引擎注入的账户字典里取
    context.acct = list(context.future_account_dict.keys())[0]
    # 品种与合约：Qube 里可改成任意期货
    context.sym = normalize_symbol("RB2601.SHFE")   # 下单 API 只认 SHFE/CZCE/CFFEX/GFEX/DCE/INE 全称
    context.period = "1d"

    # 模块参数：这四个就是用户指定的"方案 / 品种 / 级别 / 窗口"
    context.vc = VolCompression(
        scheme="composite",          # 可选：bb_width / squeeze / atr_pct / hv / hv_ratio / choppiness ...
        symbol=context.sym,
        period=context.period,
        window=20,
        lookback=250,
        normalize="percentile",
    )
    context.enter_th = 0.85         # 进入待突破状态的压缩阈值
    context.exit_th = 0.30          # 波动释放后离场阈值
    context.armed = False           # 是否处于待突破状态
    context.range_hi = np.nan
    context.range_lo = np.nan
    context.warmed = False
    SRLogger.info(f"初始化完成 {context.vc}")


def before_trading(context):
    # 只在第一天预热一次；只取 < context.now 的历史，避免前视
    if not context.warmed:
        warmup_from_quotation(context.vc, future_api_quotation, end_date=context.now, inclusive=False)
        context.warmed = True
        SRLogger.info(f"预热完成，缓冲 {len(context.vc)} 根 bar")


def handle_data(context, bar):
    b = bar[context.sym]
    if b is None or not b.close:
        return
    # 只读昨日收盘后已算好的分数；不在这里 update（当日 K 线还没走完）
    score = context.vc.score()
    if np.isnan(score):
        return
    px = b.last   # matching_type=1 时是当日开盘价，也是实际撮合价

    pos = context.future_account_dict[context.acct].positions.get(context.sym)
    long_qty = pos.buy_quantity if pos else 0
    short_qty = pos.sell_quantity if pos else 0

    # ---- 无仓：等待压缩，再等突破 ----
    if long_qty == 0 and short_qty == 0:
        if not context.armed and score >= context.enter_th:
            hist = context.vc.to_frame().tail(20)
            context.range_hi = float(hist["high"].max())
            context.range_lo = float(hist["low"].min())
            context.armed = True
            SRLogger.info(f"{context.now} 压缩分数 {score:.3f} 进入待突破，区间 [{context.range_lo}, {context.range_hi}]")
        elif context.armed:
            if px > context.range_hi:
                buy_open(context.acct, context.sym, 1)
                context.armed = False
                SRLogger.info(f"{context.now} 向上突破 {px} > {context.range_hi}，做多 1 手")
            elif px < context.range_lo:
                sell_open(context.acct, context.sym, 1)
                context.armed = False
                SRLogger.info(f"{context.now} 向下突破 {px} < {context.range_lo}，做空 1 手")
            elif score < context.exit_th:
                context.armed = False
                SRLogger.info(f"{context.now} 未突破即释放（分数 {score:.3f}），撤销待突破")
        return

    # ---- 有仓：波动释放或反向突破则离场 ----
    released = score < context.exit_th
    if long_qty > 0 and (released or px < context.range_lo):
        sell_close(context.acct, context.sym, long_qty)
        SRLogger.info(f"{context.now} 平多 {long_qty} 手，分数 {score:.3f}")
    elif short_qty > 0 and (released or px > context.range_hi):
        buy_close(context.acct, context.sym, short_qty)
        SRLogger.info(f"{context.now} 平空 {short_qty} 手，分数 {score:.3f}")


def after_trading(context):
    # 收盘后 K 线完整，此时把当日 bar 喂给模块
    b = bar_dict_today(context)
    if b is not None:
        context.vc.update(b, key=str(context.now))
    acct = context.future_account_dict[context.acct]
    SRLogger.info(f"{context.now} 权益 {acct.total_value:.0f} 压缩分数 {context.vc.score():.3f} "
                  f"duration {context.vc.duration(context.enter_th)}")


def bar_dict_today(context):
    """after_trading 没有 bar 参数，从引擎的行情单例取当日 bar（源码 QuotationData.get_instance().bar_dict）。"""
    try:
        from panda_backtest.backtest_common.data.quotation.quotation_data import QuotationData
        b = QuotationData.get_instance().bar_dict[context.sym]
        return b if b is not None and b.close else None
    except Exception as e:
        SRLogger.warning(f"取当日 bar 失败：{e}")
        return None
