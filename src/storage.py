"""Storage: CSV append (with file lock) and run folder management."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from filelock import FileLock

from .models import ModelRunResult


def ensure_csv(csv_path: str):
    """Create CSV with header if it doesn't exist."""
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ModelRunResult.csv_columns())
            writer.writeheader()


def append_csv_row(csv_path: str, result: ModelRunResult):
    """Append a single result row to the CSV with a file lock."""
    p = Path(csv_path)
    lock = FileLock(str(p) + ".lock", timeout=30)
    with lock:
        ensure_csv(csv_path)
        with open(p, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ModelRunResult.csv_columns())
            writer.writerow(result.csv_row())


def create_run_folder(base_dir: str, timestamp: str, benchmark_name: str) -> str:
    """Create a timestamped run folder and return its path."""
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in benchmark_name)
    folder_name = f"{timestamp}_{safe_name}" if safe_name else timestamp
    folder = Path(base_dir) / "runs" / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def save_transcript(folder: str, display_name: str, conv_name: str, transcript: list[dict]):
    """Save a formatted transcript as a text file."""
    safe_model = _safe_filename(display_name)
    safe_conv = _safe_filename(conv_name)
    path = Path(folder) / f"{safe_model}_{safe_conv}_transcript.txt"
    with open(path, "w", encoding="utf-8") as f:
        for msg in transcript:
            role = msg["role"].upper()
            if role == "SYSTEM":
                f.write(f"[SYSTEM]\n{msg['content']}\n\n")
            else:
                f.write(f"{role}: {msg['content']}\n\n")
    return str(path)


def save_model_raw(folder: str, display_name: str, conv_name: str, transcript: list[dict]):
    """Save raw conversation messages as JSON."""
    safe_model = _safe_filename(display_name)
    safe_conv = _safe_filename(conv_name)
    path = Path(folder) / f"{safe_model}_{safe_conv}_model_raw.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=2, ensure_ascii=False)
    return str(path)


def save_grader_raw(folder: str, display_name: str, conv_name: str, raw_text: str):
    """Save the raw grader response."""
    safe_model = _safe_filename(display_name)
    safe_conv = _safe_filename(conv_name)
    path = Path(folder) / f"{safe_model}_{safe_conv}_grader_raw.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(raw_text)
    return str(path)


def save_grade_parsed(folder: str, display_name: str, conv_name: str, scores: list[int], comments: list[str]):
    """Save parsed grade as JSON."""
    safe_model = _safe_filename(display_name)
    safe_conv = _safe_filename(conv_name)
    path = Path(folder) / f"{safe_model}_{safe_conv}_grade_parsed.json"
    data = {
        "criteria": [
            {"criterion": i + 1, "score": s, "comment": c}
            for i, (s, c) in enumerate(zip(scores, comments))
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return str(path)


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
