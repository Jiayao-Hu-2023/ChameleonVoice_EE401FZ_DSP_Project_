"""离线文件变声任务管理 —— 与实时链路复用完全相同的 DSP 算法。

处理链路（与实时 DSPChain 逐块语义一致）：
    WAV 解码 → (必要时重采样至 48kHz) → DSPChain.process() 逐块
    → 软限幅（与 VoIP 通道同款 SoftLimiter）→ 16-bit WAV 写出

设计要点：
- 每个任务独立的 DSPChain 实例（有状态，与实时 Engine 的实例互不干扰）；
- 参数经 ParamSet 固化为任务内常量（离线无热更新需求）；
- 进度/ETA 写入任务字典（GIL 保证单赋值原子），Web 线程轮询只读快照；
- 任务历史限幅，驱逐最旧已完成任务并删除其临时文件（NFR-05 同思路）；
- 后台 daemon 线程，异常捕获后置 error 状态，绝不崩溃。
"""
from __future__ import annotations

import io
import logging
import math
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from backend.config import (
    BLOCK,
    FS,
    OFFLINE_KEEP_TASKS,
    OFFLINE_MAX_DURATION_S,
    OFFLINE_PROGRESS_STEP,
    OFFLINE_TMP_DIRNAME,
)
from backend.dsp.chain import DSPChain
from backend.dsp.effects import SoftLimiter
from backend.dsp.params import ParamSet
from backend.models import OfflineParams

log = logging.getLogger(__name__)


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """解析 16-bit PCM WAV → (mono float32 [-1,1], 采样率)。格式非法抛 ValueError。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getsampwidth() != 2 or w.getcomptype() != "NONE":
                raise ValueError("Only 16-bit PCM WAV is supported (the frontend converts automatically)")
            sr = w.getframerate()
            ch = w.getnchannels()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"WAV parsing failed: {exc}") from exc
    if not raw:
        raise ValueError("WAV contains no audio data")
    x = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x.astype(np.float32) / 32768.0, sr


def write_wav_16bit(path: Path, x: np.ndarray, sr: int = FS) -> None:
    """float32 [-1,1] → 16-bit PCM WAV（先定长分配，无逐样本对象）。"""
    pcm = np.clip(x, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


class OfflineTaskManager:
    """进程级离线任务注册表：提交 → 后台线程处理 → 状态轮询 → 结果下载。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, dict] = {}
        self._dir = Path(tempfile.gettempdir()) / OFFLINE_TMP_DIRNAME
        self._dir.mkdir(parents=True, exist_ok=True)

    # ---------- 对 Web 线程的接口 ----------

    def submit(self, data: bytes, src_name: str, params: OfflineParams) -> str:
        """创建任务并启动后台线程。格式/时长非法抛 ValueError（→ 400）。"""
        x, sr = decode_wav_bytes(data)
        duration = x.size / sr
        if duration > OFFLINE_MAX_DURATION_S:
            raise ValueError(
                f"Audio duration {duration:.0f}s exceeds the {OFFLINE_MAX_DURATION_S:.0f}s limit"
            )
        task_id = uuid.uuid4().hex[:12]
        task = {
            "task_id": task_id,
            "state": "queued",
            "progress": 0.0,
            "stage": "Queued",
            "eta_s": None,
            "error": None,
            "duration_s": round(duration, 2),
            "out_size": None,
            "src_name": src_name,
            "params": params.model_dump(),
            "created": time.time(),
            "_x": x,
            "_sr": sr,
            "_out_path": self._dir / f"{task_id}.wav",
        }
        with self._lock:
            self._evict_locked()
            self._tasks[task_id] = task
        threading.Thread(
            target=self._run, args=(task,), name=f"offline-{task_id}", daemon=True
        ).start()
        log.info("离线任务提交：%s src=%s 时长=%.1fs params=%s",
                 task_id, src_name, duration, params.model_dump())
        return task_id

    def status(self, task_id: str) -> dict | None:
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                return None
            return {
                "task_id": t["task_id"],
                "state": t["state"],
                "progress": t["progress"],
                "stage": t["stage"],
                "eta_s": t["eta_s"],
                "error": t["error"],
                "duration_s": t["duration_s"],
                "out_size": t["out_size"],
                "params": t["params"],
            }

    def result_path(self, task_id: str) -> Path | None:
        with self._lock:
            t = self._tasks.get(task_id)
        if t is None or t["state"] != "done":
            return None
        return t["_out_path"]

    def shutdown(self) -> None:
        """进程退出：清理全部临时文件。"""
        with self._lock:
            for t in self._tasks.values():
                try:
                    t["_out_path"].unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    pass
            self._tasks.clear()

    # ---------- 内部 ----------

    def _evict_locked(self) -> None:
        """任务数超限时驱逐最旧已完成任务（删除临时文件）。"""
        if len(self._tasks) < OFFLINE_KEEP_TASKS:
            return
        finished = sorted(
            (t for t in self._tasks.values() if t["state"] in ("done", "error")),
            key=lambda t: t["created"],
        )
        need = len(self._tasks) - OFFLINE_KEEP_TASKS + 1
        for t in finished[:need]:
            try:
                t["_out_path"].unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
            self._tasks.pop(t["task_id"], None)

    def _run(self, task: dict) -> None:
        """后台处理主体。任何异常 → error 状态，不向外抛。"""
        try:
            t0 = time.perf_counter()
            task["state"], task["stage"] = "processing", "Decoding audio"
            x, sr = task.pop("_x"), task.pop("_sr")
            if sr != FS:
                g = math.gcd(int(sr), FS)
                x = resample_poly(x, FS // g, sr // g).astype(np.float32)

            task["stage"] = "Voice processing"
            chain = DSPChain()                       # 独立实例，不污染实时链路状态
            limiter = SoftLimiter()                  # 与 VoIP 通道相同的软限幅
            p = ParamSet(**{
                k: task["params"][k]
                for k in ("semitones", "formant_ratio", "breath", "ring_mod", "f0_lock",
                          "tilt_db", "lf_cut_db", "jitter_cents", "unvoiced_bypass")
            })
            gain = 10.0 ** (task["params"]["output_gain_db"] / 20.0)

            total = x.size
            n_blocks = math.ceil(total / BLOCK)
            y = np.zeros(n_blocks * BLOCK, dtype=np.float32)
            last_prog = 0.0
            for i in range(n_blocks):
                blk = x[i * BLOCK : (i + 1) * BLOCK]
                if blk.size < BLOCK:                 # 尾块补零，输出端按原长截断
                    blk = np.concatenate([blk, np.zeros(BLOCK - blk.size, np.float32)])
                wet, _tm = chain.process(blk, p)
                z, _clip = limiter.process(wet, gain)
                y[i * BLOCK : (i + 1) * BLOCK] = z

                prog = (i + 1) / n_blocks
                if prog - last_prog >= OFFLINE_PROGRESS_STEP:
                    elapsed = time.perf_counter() - t0
                    task["progress"] = prog
                    task["eta_s"] = round(elapsed / prog * (1.0 - prog), 1)
                    last_prog = prog

            task["stage"] = "Writing output"
            write_wav_16bit(task["_out_path"], y[:total])
            task["state"] = "done"
            task["progress"] = 1.0
            task["stage"] = "Done"
            task["eta_s"] = 0.0
            task["out_size"] = task["_out_path"].stat().st_size
            log.info("离线任务完成：%s 耗时=%.1fs 输出=%d 字节",
                     task["task_id"], time.perf_counter() - t0, task["out_size"])
        except Exception as exc:  # noqa: BLE001 —— 稳定性优先，绝不崩溃
            log.exception("离线任务失败：%s", task["task_id"])
            task["state"] = "error"
            task["stage"] = "Failed"
            task["eta_s"] = None
            task["error"] = f"Processing failed: {exc}"
