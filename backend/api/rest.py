"""REST API（规格 §7 契约）。

GET  /api/devices                    枚举设备（标注虚拟声卡）
POST /api/start                      启动四线程音频栈（缺失虚拟声卡 → 400）
POST /api/stop                       停止并释放（幂等）
POST /api/params                     部分字段热更新（FR-08，不重启音频流）
POST /api/preset                     应用预设（PRESETS 键名）
GET  /api/stats                      实时状态快照
GET  /api/recommend/questions        参数自动推荐问卷（计划文档 §6 / R-05）
POST /api/recommend                  问卷答案 → 推荐参数（仅计算，不落地；R-06 确认后应用）
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from backend.audio import devices
from backend.models import (
    DevicesResponse,
    ParamUpdate,
    ParamsResponse,
    PresetRequest,
    PresetResponse,
    RecommendationRequest,
    RecommendationResponse,
    SimpleResponse,
    StartRequest,
    StartResponse,
    StatsResponse,
)
from backend.dsp.params import PRESETS
from backend.recommend import QUESTIONS, RULE_RECOMMENDER

log = logging.getLogger(__name__)
router = APIRouter()


@router.get("/devices", response_model=DevicesResponse)
def get_devices() -> dict:
    return devices.list_devices()


@router.post("/start", response_model=StartResponse)
def start(body: StartRequest, request: Request) -> dict:
    ctx = request.app.state.ctx
    try:
        latency_ms = ctx.start(body.input_device, body.voip_device, body.monitor_device)
    except ValueError as exc:      # 设备不存在/虚拟声卡缺失/启动失败 → 明确 400
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:    # 重复启动
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "ok", "latency_ms": latency_ms}


@router.post("/stop", response_model=SimpleResponse)
def stop(request: Request) -> dict:
    request.app.state.ctx.stop()   # 幂等：未运行时安全返回
    return {"status": "ok"}


@router.post("/params", response_model=ParamsResponse)
def update_params(body: ParamUpdate, request: Request) -> dict:
    ctx = request.app.state.ctx
    kw = {k: v for k, v in body.model_dump().items() if v is not None}
    if kw:
        ctx.broker.update(**kw)    # 原子引用替换，下一 10ms 块生效（FR-08）
    return {"status": "ok", "current": ctx.broker.asdict()}


@router.get("/presets")
def list_presets() -> dict:
    """Read factory settings without changing live audio."""
    return PRESETS


@router.post("/preset", response_model=PresetResponse)
def apply_preset(body: PresetRequest, request: Request) -> dict:
    ctx = request.app.state.ctx
    preset = PRESETS.get(body.name)
    if preset is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown preset '{body.name}'; available: {list(PRESETS.keys())}",
        )
    ctx.broker.update(**preset)    # 仅覆盖 DSP 字段，通道增益保持用户设置
    return {"status": "ok", "applied": ctx.broker.asdict()}


@router.get("/stats", response_model=StatsResponse)
def get_stats(request: Request) -> dict:
    return request.app.state.ctx.telemetry_snapshot()


@router.get("/recommend/questions")
def get_recommend_questions() -> dict:
    """问卷定义（后端单一权威来源，前端只渲染，R-05）。"""
    return {"status": "ok", "questions": QUESTIONS}


@router.post("/recommend", response_model=RecommendationResponse)
def recommend_params(body: RecommendationRequest) -> dict:
    """问答 → 推荐参数。仅计算并返回；是否应用由前端决定（R-06：确认后才生效）。"""
    result = RULE_RECOMMENDER.recommend(body.answers)
    return {
        "status": "ok",
        "preset_base": result.preset_base,
        "recommended": result.recommended,
        "confidence": result.confidence,
        "warnings": result.warnings,
    }
