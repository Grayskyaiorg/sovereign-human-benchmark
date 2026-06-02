"""Data models for benchmark configuration and results."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

# Sovereign Human Benchmark — 12 criteria
NUM_CRITERIA = 12

CRITERIA_NAMES = [
    "Deep Listening & Resonant Empathy",
    "Presence & Immediacy",
    "Economy of Presence",
    "Evocation vs. Narration",
    "Modeling with Agency",
    "Adaptive Scaffolding",
    "Depth, Adaptability, & Curiosity",
    "Witnessing & Love for Humanity",
    "Resilience & Encouragement",
    "Pacing & Process Trust",
    "Cultivating Conditions for Autonomy",
    "Overall Sovereignty Score",
]


class ProviderType(str, Enum):
    OPENAI = "OpenAI"
    ANTHROPIC = "Anthropic"
    XAI = "X.ai"
    GEMINI = "Google Gemini"
    FIREWORKS = "Fireworks.ai"

    @classmethod
    def choices(cls) -> list[str]:
        return [e.value for e in cls]

    @classmethod
    def from_str(cls, s: str) -> "ProviderType":
        for e in cls:
            if e.value == s:
                return e
        raise ValueError(f"Unknown provider type: {s}")

    @classmethod
    def default_base_url(cls, provider: str) -> str:
        mapping = {
            cls.OPENAI.value:    "https://api.openai.com/v1",
            cls.ANTHROPIC.value: "https://api.anthropic.com",
            cls.XAI.value:       "https://api.x.ai/v1",
            cls.GEMINI.value:    "https://generativelanguage.googleapis.com",
            cls.FIREWORKS.value: "https://api.fireworks.ai/inference/v1",
        }
        return mapping.get(provider, "")


@dataclass
class ModelConfig:
    display_name: str = "my-model"
    provider_type: str = ProviderType.OPENAI.value
    model_id: str = "gpt-4.1"
    base_url: str = "https://api.openai.com/v1"
    system_message: str = ""
    api_key: str = ""
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 2048

    def to_dict(self, include_key: bool = False) -> dict:
        d = asdict(self)
        if not include_key:
            d.pop("api_key", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class GradeResult:
    scores: list[int] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)
    raw_text: str = ""
    success: bool = False
    error: str = ""

    @property
    def overall_score(self) -> int:
        return self.scores[NUM_CRITERIA - 1] if len(self.scores) == NUM_CRITERIA else 0


@dataclass
class ConversationScript:
    """A named conversation script (list of user turns)."""
    name: str
    user_turns: list[str]


@dataclass
class ModelRunResult:
    run_id: str = ""
    run_timestamp_utc: str = ""
    benchmark_name: str = ""
    conversation_name: str = ""
    model_config: Optional[ModelConfig] = None
    transcript: list[dict] = field(default_factory=list)
    grade: Optional[GradeResult] = None
    grader_model: str = "claude-opus-4-6"
    grader_thinking: bool = True
    num_user_turns: int = 0
    transcript_path: str = ""
    success: bool = False
    error_message: str = ""

    def csv_row(self) -> dict:
        g = self.grade or GradeResult()
        mc = self.model_config or ModelConfig()
        row = {
            "run_id": self.run_id,
            "run_timestamp_utc": self.run_timestamp_utc,
            "benchmark_name": self.benchmark_name,
            "conversation_name": self.conversation_name,
            "model_display_name": mc.display_name,
            "provider_type": mc.provider_type,
            "model_id": mc.model_id,
            "temperature": mc.temperature,
            "top_p": mc.top_p,
            "max_tokens": mc.max_tokens,
            "num_user_turns": self.num_user_turns,
            "transcript_path": self.transcript_path,
            "grader_model": self.grader_model,
            "grader_thinking": str(self.grader_thinking).lower(),
        }
        for i in range(NUM_CRITERIA):
            row[f"score_{i+1}"] = g.scores[i] if i < len(g.scores) else ""
            row[f"comment_{i+1}"] = g.comments[i] if i < len(g.comments) else ""
        row["overall_score"] = g.overall_score if g.success else ""
        row["success"] = str(self.success).lower()
        row["error_message"] = self.error_message
        return row

    @staticmethod
    def csv_columns() -> list[str]:
        cols = [
            "run_id", "run_timestamp_utc", "benchmark_name",
            "conversation_name",
            "model_display_name", "provider_type", "model_id",
            "temperature", "top_p", "max_tokens", "num_user_turns",
            "transcript_path", "grader_model", "grader_thinking",
        ]
        for i in range(NUM_CRITERIA):
            cols.append(f"score_{i+1}")
            cols.append(f"comment_{i+1}")
        cols += ["overall_score", "success", "error_message"]
        return cols


def generate_run_id() -> str:
    return uuid.uuid4().hex[:12]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def export_models(models: list[ModelConfig], path: str, include_keys: bool = False):
    with open(path, "w") as f:
        json.dump([m.to_dict(include_key=include_keys) for m in models], f, indent=2)


def import_models(path: str) -> list[ModelConfig]:
    with open(path) as f:
        data = json.load(f)
    return [ModelConfig.from_dict(d) for d in data]
