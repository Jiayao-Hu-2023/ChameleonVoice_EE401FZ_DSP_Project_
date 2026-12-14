"""ChameleonVoice —— 实时双工语音匿名化后端。

线程模型（单进程 4 线程）：
    T1 PortAudio 采集回调 → in_q
    T2 Engine（DSP 引擎）→ out_q + DryHistory
    T3 OutputDispatcher（双路扇出/限幅/干湿混合）→ VoIP / Monitor 环形缓冲
    T4 Uvicorn（FastAPI + WebSocket 遥测）

启动方式（单 worker，禁止多 worker——音频状态存于进程内存）：
    python -m backend.main
"""
