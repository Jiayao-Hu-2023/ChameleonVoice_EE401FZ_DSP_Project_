"""FastAPI 入口与生命周期管理（规格 main.py 契约）。

启动（务必单 worker —— 音频状态在进程内存内）：
    python -m backend.main
或uvicorn backend.main:app --host 127.0.0.1 --port 8000
    

线程归属：uvicorn 事件循环即规格中的 T4（Web 服务线程），
T2/T3 由 AppContext 在 /api/start 时创建，T1 为 PortAudio 回调线程。
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import offline, rest, ws
from backend.config import DEFAULT_HOST, DEFAULT_PORT
from backend.core.context import AppContext
from backend.core.offline import OfflineTaskManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s [%(threadName)s] %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ctx = AppContext()
    app.state.offline = OfflineTaskManager()
    log.info("ChameleonVoice backend ready: web console http://%s:%s/", DEFAULT_HOST, DEFAULT_PORT)
    yield
    # shutdown：确保音频栈释放、离线任务临时文件清理
    app.state.ctx.stop()
    app.state.offline.shutdown()
    log.info("ChameleonVoice backend shut down")


app = FastAPI(title="ChameleonVoice Real-time Voice Anonymization", version="1.0.0", lifespan=lifespan)
app.include_router(rest.router, prefix="/api")
app.include_router(offline.router, prefix="/api")
app.include_router(ws.router)  # /ws（规格 §7：无 /api 前缀）
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")  # 全局样式等静态资源


@app.get("/")
def index() -> FileResponse:
    """Web 控制台（frontend/index.html：Live Console + Offline Processing 双标签页）。"""
    return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=DEFAULT_HOST,
        port=DEFAULT_PORT,
        workers=1,          # 强制单 worker
        log_level="info",
    )
