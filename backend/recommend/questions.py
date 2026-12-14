"""问卷定义 —— GET /api/recommend/questions 的单一权威来源（计划 §4 / R-05）。

字段说明：
    id      问题内部键名（RecommendationRequest.answers 的 key；engine.DEFAULTS 对齐）
    label   用户可见的问题标题（英文 · 中文）
    options 选项列表：key 为内部取值（提交给引擎），label 为用户可见文案

团队仅在改这里（必要时同步 engine.py 的 DEFAULTS/规则）即可调整问卷，前端零改动。
"""
from __future__ import annotations

# 顺序即向导展示顺序；id 与 engine.DEFAULTS 的键一一对应（tests 有对齐断言）
QUESTIONS: list[dict] = [
    {
        "id": "target_style",
        "label": "Target voice style · 目标音色",
        "options": [
            {"key": "Original", "label": "Keep my voice · 保持原声"},
            {"key": "Male", "label": "A deeper male voice · 男声"},
            {"key": "Female", "label": "A brighter female voice · 女声"},
            {"key": "Cartoon", "label": "A cartoon / character voice · 卡通 / 角色音"},
            {"key": "Robot", "label": "A robotic voice · 机器人音"},
        ],
    },
    {
        "id": "privacy",
        "label": "Privacy strength · 匿名强度",
        "options": [
            {"key": "light", "label": "Light — keep it natural · 轻度（尽量自然）"},
            {"key": "standard", "label": "Standard — balanced · 标准（均衡）"},
            {"key": "strong", "label": "Strong — hide my identity as much as possible · 强（最大化隐藏身份）"},
        ],
    },
    {
        "id": "current_voice",
        "label": "Your current voice · 你当前的声音",
        "options": [
            {"key": "low", "label": "Deep / low-pitched · 低沉"},
            {"key": "medium", "label": "Medium · 中等"},
            {"key": "high", "label": "High-pitched · 偏高"},
            {"key": "unsure", "label": "Not sure · 不确定"},
        ],
    },
    {
        "id": "naturalness",
        "label": "Naturalness priority · 自然度要求",
        "options": [
            {"key": "natural", "label": "As natural as possible · 尽量自然"},
            {"key": "balanced", "label": "Balanced · 平衡"},
            {"key": "expressive", "label": "Expressive is fine · 可接受夸张"},
        ],
    },
    {
        "id": "scenario",
        "label": "Use case · 使用场景",
        "options": [
            {"key": "call", "label": "Voice / video call · 通话"},
            {"key": "gaming", "label": "Gaming / entertainment · 游戏·娱乐"},
            {"key": "recording", "label": "Recording / content creation · 录制·内容创作"},
        ],
    },
]

# {问题 id: 合法选项 key 集合} —— 引擎做答案消毒与回退判断
ALLOWED_OPTION_KEYS: dict[str, frozenset] = {
    q["id"]: frozenset(o["key"] for o in q["options"]) for q in QUESTIONS
}