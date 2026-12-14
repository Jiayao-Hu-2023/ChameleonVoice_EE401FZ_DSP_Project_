"""规则推荐引擎 —— 问卷答案 → 参数字典（计划 §5）。

    recommended = clamp(base_preset + privacy·偏差 + voice·方向修正
                        + naturalness·效果上限 + scenario·混合/增益调整)

要点（与计划文档一致）：
    - base_preset 复用 backend/dsp/params.py 的 PRESETS（单一参数来源，R-04）；
    - 预设专属规则优先级最高：Robot 保持 f0_lock=110，忽略 privacy 音高乘数；
    - 所有字段裁剪到 backend/models.py 的 Pydantic/DSP 边界内；
    - 权重为 v0 初始默认值，Phase 4 用扫描/评估/听测校准，Phase 5 依据用户
      评分反馈持续校准（反馈经 /api/recommend 应用后的评分写入 JSONL）；
    - 缺失/非法答案 → 回退默认值，置信度降低并附加 warning，绝不报错。

Recommender 协议 —— 未来 ML 排序模型实现同一签名即可无缝替换（计划 §8）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from backend.dsp.params import PRESETS
from backend.recommend.questions import ALLOWED_OPTION_KEYS

# ---------- 字段边界（与 backend/models.py 的 ParamUpdate/OfflineParams 一致） ----------
BOUNDS: dict[str, tuple[float, float]] = {
    "semitones": (-24.0, 24.0),
    "formant_ratio": (0.25, 4.0),
    "wet_ratio": (0.0, 1.0),
    "breath": (0.0, 1.0),
    "ring_mod": (0.0, 1.0),
    "f0_lock": (0.0, 400.0),
    "tilt_db": (-12.0, 12.0),
    "lf_cut_db": (-12.0, 12.0),
    "jitter_cents": (0.0, 50.0),
}

ROUND_DIGITS: dict[str, int] = {
    "semitones": 2,
    "formant_ratio": 3,
    "wet_ratio": 2,
    "breath": 3,
    "ring_mod": 2,
    "f0_lock": 1,
    "tilt_db": 1,
    "lf_cut_db": 1,
    "jitter_cents": 1,
}

# 缺失/非法答案的回退默认值（计划 §11："不确定"必须安全且无偏）
DEFAULTS: dict[str, str] = {
    "target_style": "Original",   # 最保守：不改变声音
    "privacy": "standard",
    "current_voice": "unsure",
    "naturalness": "balanced",
    "scenario": "gaming",         # 平衡场景：混合/增益均不调整
}

# ---------- v0 初始权重（计划 §5 表；Phase 4 校准后冻结为 v1，Phase 5 持续微调） ----------
PRIVACY: dict[str, dict[str, float]] = {
    "light":    {"semitones_mul": 0.7,  "formant_dev_mul": 0.7,  "breath_add": 0.0,  "jitter_add": 0.0},
    "standard": {"semitones_mul": 1.0,  "formant_dev_mul": 1.0,  "breath_add": 0.0,  "jitter_add": 0.0},
    "strong":   {"semitones_mul": 1.35, "formant_dev_mul": 1.35, "breath_add": 0.05, "jitter_add": 3.0},
}
VOICE_PITCH_CORRECTION = 1.5    # ±半音：低沉→向上目标、偏高→向下目标
SCENARIO_CALL_WET_CAP = 0.6     # 通话场景监听湿声上限（保可懂度）

CONFIDENCE_FALLBACK_PENALTY = 0.2  # 每个回退答案的置信度扣减
CONFIDENCE_UNSURE_PENALTY = 0.1    # "不确定"的轻微扣减


@dataclass(frozen=True)
class RecommendationResult:
    """POST /api/recommend 的引擎返回值（models.RecommendationResponse 对齐）。"""

    preset_base: str
    recommended: dict
    confidence: float
    warnings: list = field(default_factory=list)


class Recommender(Protocol):
    """推荐器统一接口：规则引擎（现在）与 ML 排序模型（将来）互换的契约。"""

    def recommend(self, answers: dict[str, str]) -> RecommendationResult: ...


class RuleRecommender:
    """v1 规则引擎（计划 §5 公式的直译实现）。"""

    def recommend(self, answers: dict[str, str]) -> RecommendationResult:
        answers = answers if isinstance(answers, dict) else {}
        warnings: list[str] = []
        confidence = 1.0

        # ---- 答案消毒：缺失/非法 → 默认值 + warning ----
        clean: dict[str, str] = {}
        fallback_ids: set[str] = set()
        for qid, default in DEFAULTS.items():
            value = str(answers.get(qid, "")).strip()
            if value in ALLOWED_OPTION_KEYS.get(qid, frozenset()):
                clean[qid] = value
            else:
                clean[qid] = default
                fallback_ids.add(qid)
                warnings.append(f"Answer '{qid}' missing or invalid ('{value or ''}'): "
                                f"falling back to '{default}'")
                confidence -= CONFIDENCE_FALLBACK_PENALTY

        preset_name = clean["target_style"]
        base = dict(PRESETS[preset_name])   # 深拷贝后再改

        # ---- Q2 privacy：作用于偏离中性值的比例（Robot 除外）----
        w = PRIVACY[clean["privacy"]]
        if preset_name == "Robot":
            warnings.append("Robot preset: privacy pitch scaling ignored "
                            "(F0 lock stays authoritative)")
        else:
            base["semitones"] *= w["semitones_mul"]
            base["formant_ratio"] = 1.0 + (base["formant_ratio"] - 1.0) * w["formant_dev_mul"]
            base["breath"] += w["breath_add"]
            base["jitter_cents"] += w["jitter_add"]

        # ---- Q3 current_voice：仅两个方向修正（计划 §5 表）----
        semitones = base["semitones"]
        if clean["current_voice"] == "low" and semitones > 0.5:
            base["semitones"] += VOICE_PITCH_CORRECTION
        elif clean["current_voice"] == "high" and semitones < -0.5:
            base["semitones"] -= VOICE_PITCH_CORRECTION
        elif clean["current_voice"] == "unsure" and "current_voice" not in fallback_ids:
            confidence -= CONFIDENCE_UNSURE_PENALTY
        # medium / 其余组合：保持预设方向

        # ---- Q4 naturalness：自然度优先 → 清空装饰性效果 ----
        if clean["naturalness"] == "natural":
            base["breath"] = 0.0
            base["ring_mod"] = 0.0
            base["jitter_cents"] = 0.0
            base["unvoiced_bypass"] = True
        # expressive：预设效果值本就在允许上限内（breath≤0.25 / ring≤0.2），保持

        # ---- Q5 scenario：通话优先可懂度 ----
        if clean["scenario"] == "call":
            base["wet_ratio"] = min(base["wet_ratio"], SCENARIO_CALL_WET_CAP)
            base["unvoiced_bypass"] = True
        # recording / gaming：效果/混合保持预设

        # ---- 收尾：裁剪到 Pydantic/DSP 边界 + 精度整理 ----
        for key, (lo, hi) in BOUNDS.items():
            if key in base:
                base[key] = max(lo, min(hi, base[key]))
        for key, digits in ROUND_DIGITS.items():
            if key in base:
                base[key] = round(base[key], digits)
        base["unvoiced_bypass"] = bool(base["unvoiced_bypass"])

        return RecommendationResult(
            preset_base=preset_name,
            recommended=base,
            confidence=round(max(0.0, min(1.0, confidence)), 2),
            warnings=warnings,
        )


# 进程级单例：无状态、线程无关（只在 Web 线程被调用）
RULE_RECOMMENDER = RuleRecommender()