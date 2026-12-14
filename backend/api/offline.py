"""离线文件变声 REST API。

POST /api/offline/process          上传 WAV + 表单参数 → 创建后台任务
GET  /api/offline/status/{task_id} 轮询进度 / 阶段 / ETA / 错误
GET  /api/offline/result/{task_id} 下载处理结果 WAV
GET  /api/offline/limits           前端校验用限制信息

约定：前端已将任意格式（MP3/WAV/AAC/M4A/OGG/WebM/FLAC）经浏览器
decodeAudioData 解码并重采样为 48kHz/16-bit/单声道 WAV 上传，
服务端零新增解码依赖；格式非法 → 明确 400（规格 §11 风格）。
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.config import OFFLINE_MAX_DURATION_S, OFFLINE_MAX_UPLOAD_MB
from backend.core.offline import OfflineTaskManager
from backend.models import (
    OfflineParams,
    OfflineProcessResponse,
    OfflineStatusResponse,
)

log = logging.getLogger(__name__)
router = APIRouter()

MAX_UPLOAD_BYTES = OFFLINE_MAX_UPLOAD_MB * 1024 * 1024


@router.post("/offline/process", response_model=OfflineProcessResponse)
async def process(
    request: Request,
    file: UploadFile = File(..., description="48kHz/16-bit/mono WAV"),
    semitones: float = Form(0.0),
    formant_ratio: float = Form(1.0),
    breath: float = Form(0.0),
    ring_mod: float = Form(0.0),
    f0_lock: float = Form(0.0),
    tilt_db: float = Form(0.0),
    lf_cut_db: float = Form(0.0),
    jitter_cents: float = Form(0.0),
    unvoiced_bypass: bool = Form(False),
    output_gain_db: float = Form(0.0),
) -> dict:
    manager: OfflineTaskManager = request.app.state.offline
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File is {len(data) / 1048576:.1f}MB, exceeding the {OFFLINE_MAX_UPLOAD_MB}MB limit",
        )
    try:
        params = OfflineParams(
            semitones=semitones,
            formant_ratio=formant_ratio,
            breath=breath,
            ring_mod=ring_mod,
            f0_lock=f0_lock,
            tilt_db=tilt_db,
            lf_cut_db=lf_cut_db,
            jitter_cents=jitter_cents,
            unvoiced_bypass=unvoiced_bypass,
            output_gain_db=output_gain_db,
        )
    except ValidationError as exc:
        # 参数越界：汇总为可读的 400（与 /api/start 的明确 400 风格一致）
        msg = "；".join(f"{'.'.join(str(l) for l in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise HTTPException(status_code=400, detail=f"Invalid parameter: {msg}") from exc
    try:
        task_id = manager.submit(data, file.filename or "input.wav", params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "task_id": task_id}


@router.get("/offline/status/{task_id}", response_model=OfflineStatusResponse)
def status(task_id: str, request: Request) -> dict:
    snap = request.app.state.offline.status(task_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
    return snap


@router.get("/offline/result/{task_id}")
def result(task_id: str, request: Request) -> FileResponse:
    path = request.app.state.offline.result_path(task_id)
    if path is None:
        raise HTTPException(
            status_code=404, detail="Result not found (task not finished or expired)"
        )
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=f"chameleonvoice_{task_id}.wav",
    )


@router.get("/offline/limits")
def limits() -> dict:
    """前端校验与展示用限制信息。"""
    return {
        "max_upload_mb": OFFLINE_MAX_UPLOAD_MB,
        "max_duration_s": OFFLINE_MAX_DURATION_S,
        "sample_rate": 48000,
        "formats": ["mp3", "wav", "aac", "m4a", "ogg", "oga", "webm", "flac"],
        "download_formats": ["wav", "mp3"],
    }
