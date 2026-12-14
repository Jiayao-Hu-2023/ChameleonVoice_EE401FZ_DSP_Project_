"""音频设备枚举与校验（规格 FR-01）。

sounddevice 惰性导入：容器/无音频子系统环境下 /api/devices 返回
available=false 而非 500 崩溃。
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# 虚拟声卡识别关键词（VB-Cable / BlackHole，规格 §3）
VIRTUAL_KEYS = ("cable", "vb-cable", "vb-audio", "blackhole", "loopback")

_INSTALL_HINT = {
    "win32": "Please install VB-Cable (https://vb-audio.com/Cable/) and restart the system",
    "darwin": "Please install BlackHole (brew install blackhole-2ch) and restart the system",
    "linux": "Please load the snd-aloop module (modprobe snd-aloop)",
}


def _get_sd():
    """惰性导入 sounddevice；失败抛 RuntimeError（由上层转为 400）。"""
    try:
        import sounddevice as sd  # noqa: PLC0415
        return sd
    except Exception as exc:  # ImportError / OSError(libportaudio 缺失)
        raise RuntimeError(f"Audio subsystem unavailable: {exc}") from exc


def is_virtual(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in VIRTUAL_KEYS)


def install_hint() -> str:
    import sys
    return _INSTALL_HINT.get(sys.platform, "Please install a virtual sound card (VB-Cable / BlackHole)")


def list_devices() -> dict:
    """枚举系统输入/输出设备，标注虚拟声卡。永不抛异常。"""
    try:
        sd = _get_sd()
        raw = sd.query_devices()
        hosts = [h["name"] for h in sd.query_hostapis()]
        default_in, default_out = sd.default.device
    except Exception as exc:
        log.warning("设备枚举失败：%s", exc)
        return {
            "inputs": [],
            "outputs": [],
            "available": False,
            "error": str(exc) + "; " + install_hint(),
        }

    inputs, outputs = [], []
    for i, d in enumerate(raw):
        item = {
            "idx": i,
            "name": str(d.get("name", f"device-{i}")),
            "hostapi": hosts[d.get("hostapi", 0)] if d.get("hostapi", 0) < len(hosts) else "",
            "max_channels": int(d.get("max_input_channels", 0)),
            "default": False,
            "virtual": is_virtual(str(d.get("name", ""))),
        }
        if d.get("max_input_channels", 0) > 0:
            item["max_channels"] = int(d["max_input_channels"])
            item["default"] = i == default_in
            inputs.append(item)
        if d.get("max_output_channels", 0) > 0:
            item["max_channels"] = int(d["max_output_channels"])
            item["default"] = i == default_out
            outputs.append(item)
    return {"inputs": inputs, "outputs": outputs, "available": True, "error": None}


def validate_device(idx: int, direction: str) -> None:
    """校验设备索引存在且方向匹配；不合法抛 ValueError（上层转 400）。"""
    if direction not in ("input", "output"):
        raise ValueError(f"Unknown device direction: {direction}")
    sd = _get_sd()
    try:
        dev = sd.query_devices(idx)
    except Exception as exc:
        raise ValueError(f"Device index {idx} does not exist ({direction}): {exc}") from exc
    key = "max_input_channels" if direction == "input" else "max_output_channels"
    if int(dev.get(key, 0)) <= 0:
        name = str(dev.get("name", idx))
        role = "capture" if direction == "input" else "playback"
        raise ValueError(
            f"Device [{idx}] {name} does not support {role}; "
            f"please choose another (see GET /api/devices)"
        )
