"""参数自动推荐引擎单元测试（计划文档 §9 Phase 1 验收）。

覆盖：
  - 问卷 id 与引擎默认值对齐（R-05 单一权威来源）；
  - 标准答案 → 严格等于对应预设（标准/中等/平衡/游戏全部无偏移）；
  - 计划 §5 工作示例（女声+强隐私+低沉+平衡+通话）数值逐项验证；
  - Robot 预设专属规则：f0_lock=110 且忽略隐私乘数；
  - natural 自然度 → 装饰性效果清零 + unvoiced_bypass；
  - 缺失/非法答案 → 回退默认值 + warning + 置信度降低，绝不报错；
  - 全组合网格：所有推荐字段均通过 ParamUpdate / OfflineParams 边界校验。
"""
import pytest

from backend.dsp.params import PRESETS
from backend.models import OfflineParams, ParamUpdate
from backend.recommend import QUESTIONS, RULE_RECOMMENDER
from backend.recommend.engine import (
    CONFIDENCE_FALLBACK_PENALTY,
    CONFIDENCE_UNSURE_PENALTY,
    DEFAULTS,
)

BASE_STD = {   # 全"标准/无偏移"答案：结果应严格等于预设
    "target_style": "Original",
    "privacy": "standard",
    "current_voice": "unsure",
    "naturalness": "balanced",
    "scenario": "gaming",
}


def _rec(**answers) -> dict:
    result = RULE_RECOMMENDER.recommend(dict(answers))
    return result.recommended


# ---------- 问卷与引擎对齐 ----------

def test_question_ids_match_engine_defaults():
    """问题 id 集合与引擎回退默认值键一一对应（R-05）。"""
    ids = {q["id"] for q in QUESTIONS}
    assert ids == set(DEFAULTS)


def test_question_option_keys_cover_target_presets():
    """target_style 的选项 key 即 PRESETS 键名。"""
    style = next(q for q in QUESTIONS if q["id"] == "target_style")
    assert {o["key"] for o in style["options"]} == set(PRESETS)


# ---------- 标准答案 = 预设 ----------

@pytest.mark.parametrize("preset", list(PRESETS))
def test_standard_answers_equal_preset(preset):
    """标准/不确定/平衡/游戏组合不带任何偏移，结果必须等于预设本身。"""
    rec = _rec(**{**BASE_STD, "target_style": preset})
    expected = PRESETS[preset]
    for key, value in expected.items():
        assert rec[key] == pytest.approx(value, abs=1e-9), f"{preset}.{key}"
    assert rec["unvoiced_bypass"] == expected["unvoiced_bypass"]


# ---------- 计划 §5 工作示例 ----------

def test_worked_example_female_strong_deep_balanced_call():
    """Female / Strong / Deep / Balanced / Call → 计划文档 §5 示例数值。"""
    rec = _rec(target_style="Female", privacy="strong", current_voice="low",
               naturalness="balanced", scenario="call")
    assert rec["semitones"] == pytest.approx(round(PRESETS["Female"]["semitones"] * 1.35 + 1.5, 2))
    assert rec["formant_ratio"] == pytest.approx(1.297, abs=1e-3)  # 1+0.22*1.35
    assert rec["breath"] == pytest.approx(0.11, abs=1e-2)         # 0.06+0.05
    assert rec["jitter_cents"] == pytest.approx(11.0, abs=1e-6)   # 8+3
    assert rec["wet_ratio"] == pytest.approx(0.6)                 # min(0.85, 0.6)
    assert rec["unvoiced_bypass"] is True


def test_light_privacy_shrinks_deviation():
    """轻度隐私：女声 基准音高 收缩为 0.7 倍。"""
    rec = _rec(**{**BASE_STD, "target_style": "Female", "privacy": "light"})
    assert rec["semitones"] == pytest.approx(PRESETS["Female"]["semitones"] * 0.7)
    assert rec["formant_ratio"] == pytest.approx(1.154, abs=1e-3)  # 1+0.22*0.7
    assert rec["breath"] == pytest.approx(0.06, abs=1e-3)


def test_voice_correction_high_voice_male_direction():
    """偏高声音 → 男声（向下）目标：额外 -1.5 半音。"""
    rec = _rec(**{**BASE_STD, "target_style": "Male", "current_voice": "high"})
    assert rec["semitones"] == pytest.approx(-7.0 - 1.5, abs=0.02)


def test_voice_correction_low_voice_male_direction_unchanged():
    """低沉声音 + 向下目标：不在规则表内，保持预设值。"""
    rec = _rec(**{**BASE_STD, "target_style": "Male", "current_voice": "low"})
    assert rec["semitones"] == pytest.approx(-7.0, abs=0.02)


# ---------- 预设专属规则 ----------

def test_robot_keeps_f0_lock_and_ignores_privacy():
    result = RULE_RECOMMENDER.recommend(
        {**BASE_STD, "target_style": "Robot", "privacy": "strong",
         "current_voice": "low", "scenario": "call"})
    rec = result.recommended
    assert rec["f0_lock"] == 110.0
    assert rec["semitones"] == 0.0      # 隐私乘数被忽略
    assert rec["breath"] == 0.0         # 不叠加气声
    assert any("Robot" in w for w in result.warnings)


# ---------- 自然度 / 场景规则 ----------

def test_natural_zeroes_decorative_effects():
    rec = _rec(**{**BASE_STD, "target_style": "Cartoon", "naturalness": "natural"})
    assert rec["breath"] == 0.0
    assert rec["ring_mod"] == 0.0
    assert rec["jitter_cents"] == 0.0
    assert rec["unvoiced_bypass"] is True


def test_scenario_call_caps_wet_and_enables_unvoiced_bypass():
    rec = _rec(**{**BASE_STD, "target_style": "Female", "scenario": "call"})
    assert rec["wet_ratio"] == 0.6      # 0.85 → 上限 0.6
    assert rec["unvoiced_bypass"] is True


# ---------- 回退与置信度 ----------

def test_missing_and_invalid_answers_fallback_with_warnings():
    result = RULE_RECOMMENDER.recommend({"target_style": "Female", "privacy": "nonsense"})
    rec = result.recommended
    assert rec["semitones"] == pytest.approx(PRESETS["Female"]["semitones"])
    # privacy 非法 + 3 个缺失 → 4 个回退
    assert len(result.warnings) == 4
    assert result.confidence == pytest.approx(1.0 - 4 * CONFIDENCE_FALLBACK_PENALTY, abs=1e-9)
    assert all("falling back" in w for w in result.warnings)


def test_unsure_voice_lowers_confidence_slightly():
    result = RULE_RECOMMENDER.recommend(dict(BASE_STD))
    # 全标准答案中 current_voice=unsure（合法但不确定）→ 仅轻微扣减
    assert result.confidence == pytest.approx(1.0 - CONFIDENCE_UNSURE_PENALTY, abs=1e-9)
    assert result.warnings == []


def test_non_dict_answers_safe():
    result = RULE_RECOMMENDER.recommend(None)   # type: ignore[arg-type]
    assert result.recommended["semitones"] == 0.0
    assert len(result.warnings) == len(DEFAULTS)


# ---------- 全组合网格边界校验 ----------

def test_full_grid_within_pydantic_bounds():
    """540 种答案组合：实时 ParamUpdate 与离线 OfflineParams 均能通过校验。"""
    grid = []
    for style in ["Original", "Male", "Female", "Cartoon", "Robot"]:
        for privacy in ["light", "standard", "strong"]:
            for voice in ["low", "medium", "high", "unsure"]:
                for natural in ["natural", "balanced", "expressive"]:
                    for scenario in ["call", "gaming", "recording"]:
                        grid.append(dict(target_style=style, privacy=privacy,
                                         current_voice=voice, naturalness=natural,
                                         scenario=scenario))
    assert len(grid) == 5 * 3 * 4 * 3 * 3
    for answers in grid:
        rec = _rec(**answers)
        ParamUpdate(**rec)                              # 实时链路契约
        OfflineParams(**{k: v for k, v in rec.items() if k != "wet_ratio"})  # 离线契约（无 wet）
        assert rec["unvoiced_bypass"] in (True, False)