"""参数自动推荐（问卷驱动，计划文档 §3/§5）。

规则引擎 v1：答案 → 基础预设 + 偏移 → 裁剪。与未来 ML 排序模型通过
Recommender 协议互换（计划 §8）。
"""
from backend.recommend.engine import RecommendationResult, Recommender, RULE_RECOMMENDER
from backend.recommend.questions import ALLOWED_OPTION_KEYS, QUESTIONS

__all__ = [
    "RULE_RECOMMENDER",
    "Recommender",
    "RecommendationResult",
    "QUESTIONS",
    "ALLOWED_OPTION_KEYS",
]