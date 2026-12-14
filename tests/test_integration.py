"""四线程管线集成测试（无音频硬件）：T2/T3 线程 + 队列 + 环形缓冲 + 丢块策略。

模拟真实运行：in_q 直灌音频块 → Engine(T2) → out_q → Dispatcher(T3) →
OutputSink 双路环形缓冲。验证数据流通、干湿混合、过载丢旧保新（NFR-05）、
优雅停机。
"""
import queue
import time

import numpy as np

from backend.audio.io import OutputSink
from backend.core.dispatcher import OutputDispatcher
from backend.core.engine import Engine, Stats
from backend.dsp.chain import DSPChain
from backend.dsp.dry_history import DryHistory
from backend.dsp.params import ParamBroker
from conftest import BLOCK, harmonic_tone, iter_blocks


def _build(broker=None):
    broker = broker or ParamBroker()
    stats = Stats()
    in_q = queue.Queue(maxsize=4)
    out_q = queue.Queue(maxsize=4)
    dry = DryHistory()
    sink = OutputSink()          # 只用环形缓冲，不启动 PortAudio 流
    engine = Engine(in_q, out_q, broker, stats, dry, DSPChain())
    disp = OutputDispatcher(out_q, broker, stats, dry, sink)
    return broker, stats, in_q, out_q, dry, sink, engine, disp


def test_pipeline_flows_and_mixes():
    broker, stats, in_q, out_q, dry, sink, engine, disp = _build()
    broker.update(wet_ratio=1.0)
    engine.start()
    disp.start()
    try:
        x = harmonic_tone(180.0, 1.0, amp=0.2, n_harm=3)
        for blk in iter_blocks(x):
            in_q.put(blk)
            time.sleep(0.002)                     # 模拟近实时节拍
        time.sleep(0.6)                           # 让 T2/T3 排空
        assert sink.voip.head > 200, "VoIP 环形缓冲应有数据写入"
        assert sink.monitor.head > 200, "监听环形缓冲应有数据写入"
        assert stats.rtf > 0
        assert stats.xruns == 0
        assert stats.f0 > 150                     # 遥测有 F0

        # wet_ratio=1 → 监听 ≈ 湿声；VoIP 通道 0dB 增益小信号下 tanh≈线性
        assert sink.voip.head == sink.monitor.head
        indices = np.arange(sink.voip.head - 4800, sink.voip.head)
        v = sink.voip.data[indices % sink.voip.cap]
        m = sink.monitor.data[indices % sink.monitor.cap]
        assert np.sqrt(np.mean(m ** 2)) > 0.02
        np.testing.assert_allclose(v, np.tanh(m), atol=1e-6)
    finally:
        engine.stop()
        disp.stop()
        engine.join(timeout=2)
        disp.join(timeout=2)
    assert not engine.is_alive() and not disp.is_alive()


def test_overload_drop_old_no_crash():
    """过载轰炸：生产远快于消费 → 丢旧保新、xruns 增长、进程不崩（NFR-05）。"""
    broker, stats, in_q, out_q, dry, sink, engine, disp = _build()
    engine.start()
    disp.start()
    try:
        rng = np.random.default_rng(9)
        for _ in range(600):                      # 疯狂灌入，无节流
            blk = (rng.standard_normal(BLOCK) * 0.1).astype(np.float32)
            try:
                in_q.put_nowait(blk)
            except queue.Full:
                try:
                    in_q.get_nowait()
                    in_q.put_nowait(blk)
                    stats.xruns_in += 1           # 与 T1 回调同策略
                except queue.Empty:
                    pass
        time.sleep(0.5)
        assert stats.xruns > 0                    # 有丢块计数
        assert sink.voip.head > 0                 # 且仍在持续产出
    finally:
        engine.stop()
        disp.stop()
        engine.join(timeout=2)
        disp.join(timeout=2)
    assert not engine.is_alive() and not disp.is_alive()


def test_hot_param_update_takes_effect():
    """FR-08：运行中热更新参数，不重启音频流。"""
    broker, stats, in_q, out_q, dry, sink, engine, disp = _build()
    engine.start()
    disp.start()
    try:
        x = harmonic_tone(200.0, 0.6, amp=0.2, n_harm=3)
        blocks = list(iter_blocks(x))
        for blk in blocks[:30]:
            in_q.put(blk)
            time.sleep(0.002)
        broker.update(semitones=-12.0, f0_lock=110.0)     # Web 线程视角的原子更新
        for blk in blocks[30:]:
            in_q.put(blk)
            time.sleep(0.002)
        time.sleep(0.5)
        assert abs(stats.beta - 110.0 / 200.0) < 0.02
        assert sink.voip.head > 0
    finally:
        engine.stop()
        disp.stop()
        engine.join(timeout=2)
        disp.join(timeout=2)
