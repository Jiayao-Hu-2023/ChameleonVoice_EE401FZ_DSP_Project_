"""WebSocket /ws —— 10Hz 遥测推送（规格 FR-09 / §7）。

帧格式（契约字段的超集，额外提供 out_rms/beta/running）：
    {"rms", "out_rms", "f0", "voiced", "rtf", "xruns", "clip", "beta", "running"}

仅做遥测，绝不触碰 in_q/out_q（T4 职责边界，规格 4.1）。
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.config import TELEMETRY_INTERVAL

log = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws")
async def telemetry_ws(ws: WebSocket) -> None:
    await ws.accept()
    log.info("遥测客户端接入：%s", ws.client.host if ws.client else "?")
    try:
        while True:
            snap = ws.app.state.ctx.telemetry_snapshot()
            await ws.send_json(snap)
            await asyncio.sleep(TELEMETRY_INTERVAL)
    except WebSocketDisconnect:
        log.info("遥测客户端断开")
    except Exception:  # noqa: BLE001 —— 关闭期发送失败等，静默退出
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
