# CyberTrade

CyberTrade 是一个面向 crypto 合约交易的策略研究框架，目标是把主观交易系统逐步代码化：

- 多交易所合约市场数据接入
- 多策略并行扫描和监控
- 回测系统
- 信号推送
- 指标时间线分析
- 后续可扩展到半自动/自动下单

> 当前版本先提供研究和监控骨架，不默认实盘下单。任何实盘交易前都应先完成回测、模拟盘验证、风控和交易所权限隔离。

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
cybertrade list-strategies
pytest
```

## 核心概念

- `MarketDataProvider`: 数据源接口，可以接 Binance、OKX、Bybit 或本地 CSV。
- `Strategy`: 策略插件接口。每个策略只关心 K 线、指标和上下文，输出交易信号。
- `BacktestEngine`: 对历史数据逐根推进策略，生成权益曲线、交易和指标统计。
- `MonitorService`: 并发扫描多个 symbol/timeframe/strategy，触发推送。
- `Notifier`: 推送接口，当前内置 console 和 webhook。
- Telegram Bot 推送可通过 `.env` 启用。

## 目录

```text
src/cybertrade/
  backtest/       回测引擎
  cli.py          命令行入口
  config.py       配置
  data/           数据源适配器
  indicators/     技术指标
  monitor/        实时扫描/监控
  notifications/  推送
  research/       事件研究和统计
  strategies/     策略接口和示例策略
  types.py        领域模型
```

## 事件研究

在把一个想法写成交易策略前，建议先用事件研究验证它是否有统计优势。比如“放量”“假突破”“长影线拒绝”“放量滞涨”这些现象，可以先统计事件出现后未来 N 根 K 线的收益、最大上冲和最大回撤。

```bash
cybertrade list-events
cybertrade event-study --symbol SOLUSDT --timeframe 1h --start 2025-01-01 --end 2026-01-01 --event volume_spike --horizons 4,12,24,48
cybertrade event-study --symbol ORCAUSDT --timeframe 4h --start 2025-01-01 --end 2026-01-01 --event failed_breakout --event-param lookback=30 --event-param min_break_pct=0.003
```

也可以用本地 CSV 离线复现：

```bash
cybertrade event-study --data examples/sample_ohlcv.csv --symbol BTCUSDT --timeframe 1h --event wick_rejection --horizons 3,6,12
```

## 添加新策略

继承 `Strategy` 并实现 `evaluate`：

```python
from cybertrade.strategies.base import Strategy
from cybertrade.types import Signal, SignalSide, StrategyContext

class MyStrategy(Strategy):
    name = "my_strategy"

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame
        if len(frame) < 50:
            return []

        # 在这里把你的交易逻辑算法化
        return [
            Signal(
                strategy=self.name,
                symbol=context.symbol,
                timeframe=context.timeframe,
                side=SignalSide.LONG,
                reason="example signal",
                confidence=0.5,
                price=float(frame["close"].iloc[-1]),
                timestamp=frame.index[-1].to_pydatetime(),
            )
        ]
```

然后在 `src/cybertrade/strategies/registry.py` 注册即可。

## 当前内置策略骨架

- `rsi_bearish_divergence`: 放量上涨趋势里的阶段顶背离；先确认一段持续放量上涨，再比较趋势内相邻山峰，价格新高但 RSI 峰值不新高时给反抽挂空计划
- `rsi_bullish_accumulation`: RSI 底背离/吸筹观察示例
- `ma_pullback_long`: 回踩均线追多示例
- `macd_kdj_resonance`: MACD+KDJ 共振示例；按零轴附近金叉/死叉、KDJ 超买超卖和 J 值强弱区输出多空信号，默认用 ATR/百分比约束止损止盈
- `oi_anomaly`: OI 异动抓庄示例

这些策略先是保守启发式版本，方便跑通系统。后续可以逐步替换成你的交易细节：背离确认规则、量价过滤、山寨强弱、止盈止损、持仓管理、不同周期联动等。

`macd_kdj_resonance` 常用参数：

- `resonance_window`: 默认 `4`，允许 MACD/KDJ 在最近几根 K 内先后共振。
- `require_fresh_cross`: 默认 `true`，当前 K 至少要有一个新交叉，避免重复刷信号。
- `emit_watch_signals/emit_exit_signals`: 默认 `false`，用于减少回测信号噪音。
- `min_stop_pct/max_stop_pct`: 默认 `0.008 / 0.035`，限制单笔价格止损距离。
- `atr_stop_multiple`: 默认 `1.5`，用 ATR 限制山寨币过宽结构止损。
- `entry_pullback_atr`: 默认 `0.15`，生成回踩挂单参考价；`--entry-mode limit` 时会使用。
- `target_reward_r`: 默认 `2.0`，TP1 的 R 倍数。

`rsi_bearish_divergence` 现在是简化的阶段顶部模型：

```text
Volume-backed Uptrend
AND Clear Pivot Higher High
AND RSI Peak Divergence
AND Limit Short Plan Near Peak
```

核心逻辑：

- 先确认最近出现一段不同于之前的放量上涨，EMA20 上行，且趋势段涨幅达到阈值。
- 在这段趋势里找明显的局部山峰。
- 最近山峰价格明显高于前一个山峰，但 RSI 峰值没有同步变高，则认为是阶段顶背离。
- 策略输出 `SHORT` 不是让你低位追空，而是给 `entry_limit`，用于反抽靠近峰值区域时挂空。
- 止损按峰值上方 ATR buffer，并结合杠杆限制单笔价格风险；TP1 默认按约 `3R`。

常用参数：

- `trend_lookback`: 默认 `48`，识别最近一段上涨趋势。
- `min_trend_return`: 默认 `0.12`，趋势段至少涨 12%。
- `trend_volume_multiplier`: 默认 `1.15`，趋势段成交量需要高于趋势启动前。
- `pivot_left/right`: 默认 `4 / 3`，确认山峰。
- `min_price_higher_high`: 默认 `0.008`，第二个山峰至少高出前峰 0.8%。
- `min_first_peak_rsi/min_rsi_drop`: 默认 `58 / 3`。
- `entry_retrace`: 默认 `0.55`，用当前价到峰值的回抽比例计算挂单价。
- `leverage_assumption/max_margin_loss`: 默认 `3 / 0.06`，用杠杆假设限制止损距离。
- `target_reward_r`: 默认 `3.0`，TP1 约为 3R。

确认后的 `SHORT` 会额外输出交易计划：

- `entry_aggressive`: 当前收盘价，仅用于参考，不建议用它追空。
- `entry_limit`: 推荐挂空价，靠近阶段峰值区域。
- `stop_loss`: 阶段峰值上方加 ATR buffer，同时受杠杆风险上限约束。
- `take_profit_1`: 默认约 3R。
- `take_profit_2/3`: 更远的 4R/5R 目标。
- `reward_r_1/2/3`: 每个止盈位对应的实际盈亏比。

## 常用命令

```bash
cybertrade list-strategies
cybertrade backtest --symbol BTCUSDT --timeframe 1h --start 2025-01-01 --end 2025-06-01 --strategy rsi_bearish_divergence
cybertrade monitor --symbols BTCUSDT,ETHUSDT --timeframes 15m,1h --strategies rsi_bearish_divergence,ma_pullback_long
```

回测默认从 Binance Futures 拉历史 K 线。你可以指定币种、周期和时间段：

```bash
cybertrade backtest --symbol ETHUSDT --timeframe 4h --start 2024-01-01 --end 2025-01-01 --strategy rsi_bearish_divergence
cybertrade backtest --symbol SOLUSDT --timeframe 1d --start 2023-01-01 --end 2026-01-01 --strategy ma_pullback_long
```

默认 `--warmup-bars` 是 120，也就是前 120 根 K 线只用于计算指标和形成上下文，不开始评估信号。短区间研究可以调小：

```bash
cybertrade backtest --symbol BTCUSDT --timeframe 1h --start 2026-01-01 --end 2026-01-03 --strategy rsi_bearish_divergence --warmup-bars 30
```

回测会按交易计划撮合订单。默认 `--entry-mode limit` 会等待反抽挂单，未成交不会计入交易；如果要模拟确认后直接开，可以用：

```bash
cybertrade backtest --symbol 币安人生USDT --timeframe 4h --start 2026-04-06 --end 2026-4-28 --strategy rsi_bearish_divergence --warmup-bars 30 --leverage 3 --position-fraction 0.5 --entry-mode aggressive --target-number 1
```

cybertrade backtest-mtf --symbol BSBUSDT --timeframe 1h --execution-timeframe 15m --start 2026-01-01 --end 2026-04-29 --strategy rsi_bearish_divergence --warmup-bars 80 --execution-warmup-bars 80 --leverage 3 --position-fraction 0.5 --entry-mode limit --limit-order-bars 6 --target-number 1 --show-signals 12

更推荐用多周期回测：高周期只判断顶部背景，低周期确认下单。默认映射是 `1h -> 15m`、`4h -> 1h`、`1d -> 4h`：

```bash
cybertrade backtest-mtf --symbol BSBUSDT --timeframe 1h --start 2026-04-18 --end 2026-4-28 --strategy rsi_bearish_divergence --warmup-bars 30 --execution-warmup-bars 80 --leverage 3 --position-fraction 0.5 --entry-mode aggressive --target-number 1
```

多周期模式里，1h/4h/1d 负责识别“收盘突破前高但 RSI 动能不足”的顶部 setup；真正 `SHORT` 交给低周期执行。比如 `1h -> 15m` 时，只交易置信度 `>= 0.8` 的 1h setup，并在 watch 后 1 小时内等待 15m 的 MACD DIF 值下降，或 MACD 出现空头交叉时开始挂空。低周期如果已经跌离 setup 价格太远，会跳过不追空；挂单价、止损和 TP 会按低周期 ATR%、近期振幅、成交量/quote volume 相对均值做自适应调整。

想临时放宽/收紧策略参数，可以追加：

```bash
--strategy-param min_new_high_pct=0.01 --strategy-param enable_close_retest_watch=true
```
```bash
cybertrade backtest --symbol ORCAUSDT --timeframe 1h --start 2026-04-20 --end 2026-4-27 --strategy rsi_bearish_divergence --warmup-bars 30
```
如果要离线复现，也可以继续指定本地 CSV：

```bash
cybertrade backtest --symbol BSBUSDT --timeframe 1h --start 2026-04-18 --end 2026-4-28 --strategy rsi_bearish_divergence --warmup-bars 30
```

回测结果会输出收益、回撤、胜率、交易数、信号数，以及最近识别到的信号。用来研究“顶背离有没有被识别出来”时，先看 `Signals` 数量和 `Latest Signals` 表。

## Telegram 推送

1. 在 Telegram 找 `@BotFather` 创建 bot，拿到 token。
2. 给 bot 发一条消息，或把 bot 加进你的群。
3. 获取 `chat_id`，然后写入 `.env`：

```bash
CYBERTRADE_TELEGRAM_BOT_TOKEN=123456:your_bot_token
CYBERTRADE_TELEGRAM_CHAT_ID=123456789
```

配置后运行 `cybertrade monitor ...` 或 `cybertrade monitor-all ...`，信号会同时输出到终端和 Telegram。

## 后续路线

1. 接入真实 Binance Futures REST/WebSocket 数据。
2. 建立本地行情/OI 数据库。
3. 把你的主观入场条件拆成可测试规则。
4. 加入仓位、止损、移动止盈、最大回撤和冷却期。
5. 模拟盘交易，再进入小资金实盘。


cybertrade backtest --symbol APEUSDT --timeframe 1h --start 2025-01-01 --end 2026-01-01 --strategy macd_kdj_resonance --warmup-bars 100 --entry-mode aggressive --leverage 2 --position-fraction 0.5 --show-signals 5 --strategy-param kdj_oversold=30 --strategy-param kdj_overbought=70 --strategy-param target_reward_r=2.0 --strategy-param macd_zero_band_pct=0.005
