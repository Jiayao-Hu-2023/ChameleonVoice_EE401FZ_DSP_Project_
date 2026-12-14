"""参数原子交换（规格 4.3 无锁设计）+ 预设字典。

ParamSet 为 frozen dataclass；ParamBroker.update() 通过 dataclasses.replace
做"整对象原子引用替换"——CPython 下单次属性赋值由 GIL 保证原子性，
DSP 线程 get() 拿到的永远是某一个一致的参数快照，无需加锁。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class ParamSet:
    semitones: float = 0.0       # 音调偏移量（半音）
    formant_ratio: float = 1.0   # 共振峰缩放比 α
    wet_ratio: float = 0.65      # 监听通道湿声比例 λ (0~1)
    voip_gain_db: float = 0.0    # VoIP 通道增益 (dB)
    monitor_gain_db: float = 0.0 # 监听通道增益 (dB)
    breath: float = 0.0          # 气声强度 0~1
    ring_mod: float = 0.0        # 环形调制深度 0~1
    f0_lock: float = 0.0         # 0=不锁定；>0 锁定基音频率（机器人音色）
    tilt_db: float = 0.0         # 高频搁架增益 dB（>0 提亮，女声频谱倾斜）
    lf_cut_db: float = 0.0       # 低频搁架增益 dB（<0 衰减，去男声低频共鸣）
    jitter_cents: float = 0.0    # F0 微扰动幅度（音分），0=关闭
    unvoiced_bypass: bool = False  # True=清音/静音块跳过共振峰整形（保齿音）


class ParamBroker:
    """无锁参数代理：Web 线程写，DSP 线程读，引用级原子交换。"""

    __slots__ = ("_p",)

    def __init__(self) -> None:
        self._p: ParamSet = ParamSet()

    def update(self, **kw) -> ParamSet:
        """部分字段更新：以当前值为基线做 replace，返回新快照。"""
        self._p = replace(self._p, **kw)
        return self._p

    def get(self) -> ParamSet:
        return self._p

    def asdict(self) -> dict:
        return asdict(self._p)


MUTE_GAIN_DB = -80.0  # #btn_mute_monitor 下发的"准 -inf"监听增益

# 预设键名即为 /api/preset 的合法 name（前端预设按钮一一对应）。
# 每个预设必须列出全部 DSP 字段：/api/preset 用整字典覆盖更新，
# 缺字段会导致切换预设时残留上一个预设的值。
_PRESET_DSP_FIELDS = dict(tilt_db=0.0, lf_cut_db=0.0, jitter_cents=0.0, unvoiced_bypass=False)

PRESETS: dict[str, dict] = {
    "Original": {
        "semitones": 0.0,
        "formant_ratio": 1.0,
        "wet_ratio": 0.5,
        "breath": 0.0,
        "ring_mod": 0.0,
        "f0_lock": 0.0,
        **_PRESET_DSP_FIELDS,
    },
    # 男声方向：降 7 半音 + 共振峰微收（α=0.95）
    "Male": {
        "semitones": -7.0,
        "formant_ratio": 0.95,
        "wet_ratio": 0.85,
        "breath": 0.0,
        "ring_mod": 0.0,
        "f0_lock": 0.0,
        **_PRESET_DSP_FIELDS,
    },
    # 女声方向：音高 +6.5st、声道感同步（α=1.22）、高频提亮 + 低频收敛、
    # 轻气声 + F0 微扰动 + 清音旁路保齿音（男变女自然度组合拳）
    "Female": {
        "semitones": 6.5,
        "formant_ratio": 1.22,
        "wet_ratio": 0.85,
        "breath": 0.06,
        "ring_mod": 0.0,
        "f0_lock": 0.0,
        "tilt_db": 3.0,
        "lf_cut_db": -2.5,
        "jitter_cents": 8.0,
        "unvoiced_bypass": True,
    },
    "Cartoon": {
        "semitones": 5.0,
        "formant_ratio": 1.28,
        "wet_ratio": 0.9,
        "breath": 0.15,
        "ring_mod": 0.0,
        "f0_lock": 0.0,
        **_PRESET_DSP_FIELDS,
    },
    # Robot: F0 locked at 110Hz, formants kept natural (FR-04)
    "Robot": {
        "semitones": 0.0,
        "formant_ratio": 1.0,
        "wet_ratio": 0.9,
        "breath": 0.0,
        "ring_mod": 0.0,
        "f0_lock": 110.0,
        **_PRESET_DSP_FIELDS,
    },
}
