# -*- coding: utf-8 -*-
"""
Scene Graph Parser module.
Extracts entities, bounding predicates, and spatial relationships from text prompts.
"""
import re
from typing import Dict, List, Tuple


class SceneGraphParser:
    """
    Lightweight rule-based and LLM-compatible Scene Graph Parser.
    Extracts canonical entities and spatial relations (left of, right of, above, below, etc.).
    """

    SPATIAL_KEYWORDS = {
        "on the left of": "left",
        "to the left of": "left",
        "left of": "left",
        "on the right of": "right",
        "to the right of": "right",
        "right of": "right",
        "above": "above",
        "on top of": "above",
        "below": "below",
        "under": "below",
        "beneath": "below",
        "next to": "surrounding",
        "beside": "surrounding",
        "inside": "inside",
        "in": "inside",
    }

    def __init__(self, cache_dict: dict = None):
        self.cache = cache_dict or {}

    def parse(self, text_prompt: str) -> Dict:
        """
        Parse natural language caption into scene graph nodes and directed edges.
        """
        if text_prompt in self.cache:
            return self.cache[text_prompt]

        text = text_prompt.lower().strip()
        tokens = re.findall(r"\b[a-z0-9\-]+\b", text)

        # Basic entity extraction
        stopwords = {"a", "an", "the", "in", "on", "at", "with", "of", "and", "is", "are"}
        entities = [t for t in tokens if t not in stopwords and len(t) > 2]

        relations = []
        for phrase, rel_type in self.SPATIAL_KEYWORDS.items():
            if phrase in text:
                parts = text.split(phrase)
                if len(parts) == 2:
                    sub_words = re.findall(r"\b[a-z0-9\-]+\b", parts[0])
                    obj_words = re.findall(r"\b[a-z0-9\-]+\b", parts[1])
                    sub = sub_words[-1] if sub_words else "subject"
                    obj = obj_words[0] if obj_words else "object"
                    relations.append((sub, rel_type, obj))

        result = {
            "prompt": text_prompt,
            "entities": list(dict.fromkeys(entities)),
            "relations": relations,
        }
        return result
