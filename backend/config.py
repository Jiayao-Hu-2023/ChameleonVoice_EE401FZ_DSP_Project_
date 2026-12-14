"""全局常量配置。所有 DSP / IO / 网络参数集中于此，禁止在模块内散落魔法数。"""

# ---------- 音频基础（规格 FR-02） ----------
FS = 48000                 # 采样率 Hz
BLOCK = 480                # 块大小：10ms @ 48kHz
CHANNELS = 1               # 单声道
SAMPLE_DTYPE = "float32"
LATENCY_HINT = "low"       # sounddevice 低延迟模式

# ---------- 队列（规格 4.2 IPC 契约） ----------
IN_Q_DEPTH = 4             # in_q 深度固定 4
OUT_Q_DEPTH = 4            # out_q 深度固定 4
DRY_HISTORY_BLOCKS = 10    # 干声环形缓存深度
DRY_DELAY_BLOCKS = 2       # 监听干湿对齐延迟 ≈ 2 块（20ms，规格 5.6）

# ---------- 预处理 / VAD（规格 5.1） ----------
DC_BLOCKER_R = 0.9995      # 一阶高通泄漏系数
HPF_CUTOFF_HZ = 80.0       # 去除麦克风/空调低频轰鸣
VAD_MARGIN_DB = 6.0        # E > 底噪 + 6dB 判有声
VAD_FLOOR_INIT_DB = -75.0  # 底噪初始值 (dBFS)
VAD_FLOOR_ALPHA = 0.08     # 底噪向当前能量收敛速度
VAD_HANGOVER = 3           # 有声保持 3 块（30ms），防字尾切断
SILENT_RMS = 3e-4          # 绝对静音门限（≈ -70dBFS），静音块直通省 CPU
NOISE_GATE_MIN_GAIN = 0.03 # 非语音块保留 3% 电平，避免硬切产生咔嗒声
NOISE_GATE_ATTACK_MS = 5.0
NOISE_GATE_RELEASE_MS = 80.0

# ---------- YIN 基音检测（规格 5.2） ----------
YIN_WINDOW = 2048          # 分析窗 2048（覆盖最低 60Hz）
YIN_FMIN = 60.0
YIN_FMAX = 1000.0
YIN_THRESHOLD = 0.15       # d'(τ) < 0.15 取第一个极小
F0_MEDIAN_WINDOW = 5       # 后处理中值滤波窗口
F0_OCTAVE_GUARD = 2.0      # 相邻帧跳变超 1 个八度则保持前值

# ---------- WSOLA 音调搬移（规格 5.3 / 5.5） ----------
WSOLA_FRAME = 2048         # N
WSOLA_HSYNTH = 1024        # Hs = N/2，Hann 50% 重叠 → COLA 恒为 1
WSOLA_DELTA = 256          # 相似性搜索范围 Δ = N/8
WSOLA_STEP = 16            # 搜索步进
WSOLA_RING = 16384         # 伸缩输出环形缓冲容量（样本）
RESAMPLE_PRIME_LAG = 640   # 重采样读指针与写前沿的初始间隔（伸缩域样本）
BETA_MIN = 0.4             # β 截断范围（规格 5.5）
BETA_MAX = 2.5

# ---------- STFT 包络整形（规格 5.4） ----------
N_FFT = 512                # 512 点 RFFT
LIFTER = 80                # 倒谱提升系数（≈1.7ms，滤基音纹波）
STFT_HOP = N_FFT // 2      # 256，√Hann 分析/合成 50% 重叠，COLA 恒为 1
FORMANT_GAIN_DB = 12.0     # 包络增益限幅 ±12dB
# 整形输出读取延迟（绝对样本）。结构下限 = BLOCK-1 + N_FFT - min(块尾%hop) = 960，
# 取 976 留 16 样本余量（480 与 256 的模 32 相位分析，见 envelope.py docstring）。
FORMANT_READ_DELAY = 976

# ---------- 效果器（规格 FR-03⑤） ----------
BREATH_BAND_HZ = (1000.0, 10000.0)  # 气声噪声带通（女声气声特征在高频段）
BREATH_DRIVE = 0.35                 # 气声相对语音包络的注入比例（避免把底噪放大）
RING_MOD_FREQ = 50.0                # 环形调制载波 Hz
LIMITER_CEIL = 0.708                # -3dBFS 软限幅上限
LIMITER_RELEASE = 0.02              # norm_factor 释放速度

# ---------- 音色增强（男变女自然度） ----------
TILT_SHELF_HZ = 3200.0    # 高频搁架转折频率（女声高频能量更高，提亮）
LF_SHELF_HZ = 200.0       # 低频搁架转折频率（压男声低频共鸣"男底子"）
JITTER_WALK_ALPHA = 0.02  # F0 微扰动随机游走一阶平滑系数（时间常数 ≈ 0.5s）

# ---------- 延迟预算（规格 9） ----------
# 实测分解（eval/latency.py，默认参数）：
#   WSOLA 级: 前沿滞后(N+Δ-Hs=1280) + 可用量强制振荡均值(~1000) + 搜索抖动(256) ≈ 2536 样本
#   整形级:   读取延迟 976 样本
#   合计 DSP 算法流水线 ≈ 66ms —— 由规格 §5.3 的 N=2048/Δ=256 OLA 几何决定，
#   属结构性延迟（规格 §9 预算未计入算法缓冲）。IO 预算另行叠加，见 eval 报告。
DSP_ESTIMATE_MS = 66.0

# ---------- Web / 遥测（规格 FR-09 / §7） ----------
TELEMETRY_INTERVAL = 0.1   # WebSocket 10Hz
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

# ---------- 离线文件变声（backend/core/offline.py / api/offline.py） ----------
OFFLINE_MAX_UPLOAD_MB = 80     # 上传 WAV 大小上限（客户端已转为 48kHz/16bit 单声道）
OFFLINE_MAX_DURATION_S = 900.0  # 音频时长上限（15 分钟）
OFFLINE_KEEP_TASKS = 30        # 任务历史保留数（超出驱逐最旧已完成任务并删除文件）
OFFLINE_TMP_DIRNAME = "chameleonvoice_offline"  # 临时目录（系统 temp 下）
OFFLINE_PROGRESS_STEP = 0.005  # 进度更新粒度（0.5%）
