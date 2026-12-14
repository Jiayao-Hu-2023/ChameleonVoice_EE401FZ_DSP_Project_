"""Pydantic v2 请求/响应模型（规格 §7 API 契约）。"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ParamUpdate(BaseModel):
    """POST /api/params 请求体：支持部分字段热更新（FR-08）。"""

    model_config = ConfigDict(extra="forbid")

    semitones: Optional[float] = Field(None, ge=-24.0, le=24.0)
    formant_ratio: Optional[float] = Field(None, ge=0.25, le=4.0)
    wet_ratio: Optional[float] = Field(None, ge=0.0, le=1.0)
    # 静音键会下发 -80dB，故下界放宽到 -80（UI 滑杆仅暴露 -12~+6）
    voip_gain_db: Optional[float] = Field(None, ge=-80.0, le=6.0)
    monitor_gain_db: Optional[float] = Field(None, ge=-80.0, le=6.0)
    breath: Optional[float] = Field(None, ge=0.0, le=1.0)
    ring_mod: Optional[float] = Field(None, ge=0.0, le=1.0)
    f0_lock: Optional[float] = Field(None, ge=0.0, le=400.0)
    tilt_db: Optional[float] = Field(None, ge=-12.0, le=12.0)
    lf_cut_db: Optional[float] = Field(None, ge=-12.0, le=12.0)
    jitter_cents: Optional[float] = Field(None, ge=0.0, le=50.0)
    unvoiced_bypass: Optional[bool] = None


class StartRequest(BaseModel):
    """POST /api/start 请求体：三路设备索引。"""

    model_config = ConfigDict(extra="forbid")

    input_device: int = Field(..., ge=0, description="物理麦克风设备索引")
    voip_device: int = Field(..., ge=0, description="VoIP 输出设备索引（虚拟声卡）")
    monitor_device: int = Field(..., ge=0, description="本地监听输出设备索引（物理耳机）")


class DeviceInfo(BaseModel):
    idx: int
    name: str
    hostapi: str = ""
    max_channels: int = 1
    default: bool = False
    virtual: bool = False  # 命中 CABLE / BlackHole 等虚拟声卡关键词


class DevicesResponse(BaseModel):
    inputs: List[DeviceInfo] = []
    outputs: List[DeviceInfo] = []
    available: bool = True
    error: Optional[str] = None


class StartResponse(BaseModel):
    status: str = "ok"
    latency_ms: float = 0.0


class SimpleResponse(BaseModel):
    status: str = "ok"


class ParamsResponse(BaseModel):
    status: str = "ok"
    current: dict


class PresetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str


class PresetResponse(BaseModel):
    status: str = "ok"
    applied: dict


class StatsResponse(BaseModel):
    rtf: float
    xruns: int
    f0: float
    voiced: bool
    rms: float = 0.0
    out_rms: float = 0.0
    beta: float = 1.0
    running: bool = False


# ---------- 离线文件变声（backend/api/offline.py） ----------


class OfflineParams(BaseModel):
    """POST /api/offline/process 表单字段：与实时链路 ParamSet 的 DSP 子集一致。

    仅暴露作用于声源/声道的效果字段；wet_ratio / 双通道增益属监听调度概念，
    对离线文件无意义，故不提供。
    """

    model_config = ConfigDict(extra="forbid")

    semitones: float = Field(0.0, ge=-24.0, le=24.0)
    formant_ratio: float = Field(1.0, ge=0.25, le=4.0)
    breath: float = Field(0.0, ge=0.0, le=1.0)
    ring_mod: float = Field(0.0, ge=0.0, le=1.0)
    f0_lock: float = Field(0.0, ge=0.0, le=400.0)
    tilt_db: float = Field(0.0, ge=-12.0, le=12.0)
    lf_cut_db: float = Field(0.0, ge=-12.0, le=12.0)
    jitter_cents: float = Field(0.0, ge=0.0, le=50.0)
    unvoiced_bypass: bool = False
    output_gain_db: float = Field(0.0, ge=-12.0, le=6.0)


class OfflineProcessResponse(BaseModel):
    status: str = "ok"
    task_id: str


class OfflineStatusResponse(BaseModel):
    task_id: str
    state: str                 # queued / processing / done / error
    progress: float = 0.0      # 0~1
    stage: str = ""            # 解码音频 / 变声处理 / 写出文件
    eta_s: Optional[float] = None
    error: Optional[str] = None
    duration_s: Optional[float] = None
    out_size: Optional[int] = None
    params: dict = {}


# ---------- 参数自动推荐（backend/recommend/，计划文档 §6） ----------


class RecommendationRequest(BaseModel):
    """POST /api/recommend 请求体：问卷答案 {问题id: 选项key}。"""

    model_config = ConfigDict(extra="forbid")

    answers: dict = Field(default_factory=dict, description="问卷答案映射：问题 id → 选项 key")


class RecommendationResponse(BaseModel):
    """POST /api/recommend 响应体。仅计算并返回，不修改运行中的音频栈（R-06：需前端确认后应用）。"""

    status: str = "ok"
    preset_base: str
    recommended: dict
    confidence: float = 1.0
    warnings: List[str] = []
