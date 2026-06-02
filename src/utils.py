"""Parsing and validation utilities."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .models import NUM_CRITERIA, ConversationScript


@dataclass
class TranscriptFile:
    """A loaded transcript with metadata derived from the file."""
    path: str
    model_name: str        # best-effort from filename
    conversation_name: str  # best-effort from filename
    transcript: list[dict]  # [{"role": "...", "content": "..."}]


def parse_transcript_text(text: str) -> list[dict]:
    """Parse a saved text transcript back into a list of message dicts.

    Supports the format written by save_transcript():
        [SYSTEM]
        system content

        USER: user message

        ASSISTANT: assistant message
    """
    messages: list[dict] = []
    current_role = None
    current_lines: list[str] = []

    def _flush():
        nonlocal current_role, current_lines
        if current_role and current_lines:
            content = "\n".join(current_lines).strip()
            if content:
                messages.append({"role": current_role, "content": content})
        current_role = None
        current_lines = []

    for line in text.splitlines():
        stripped = line.strip()

        if stripped == "[SYSTEM]":
            _flush()
            current_role = "system"
            current_lines = []
        elif stripped.startswith("USER:"):
            _flush()
            current_role = "user"
            current_lines = [stripped[5:].strip()]
        elif stripped.startswith("ASSISTANT:"):
            _flush()
            current_role = "assistant"
            current_lines = [stripped[10:].strip()]
        else:
            if current_role:
                current_lines.append(line.rstrip())

    _flush()
    return messages


def load_transcript_file(path: str | Path) -> TranscriptFile:
    """Load a single transcript file (JSON or text format).

    JSON files (typically *_model_raw.json): parsed directly as list[dict].
    Text files (typically *_transcript.txt): parsed via parse_transcript_text().

    Model name and conversation name are extracted from filename patterns:
        {model}_{conv}_model_raw.json  or  {model}_{conv}_transcript.txt
    Falls back to filename stem if pattern doesn't match.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")

    # Try JSON first
    if p.suffix.lower() == ".json":
        transcript = json.loads(text)
        if not isinstance(transcript, list):
            raise ValueError(f"JSON file is not a list of messages: {p}")
    else:
        transcript = parse_transcript_text(text)

    if not transcript:
        raise ValueError(f"No messages found in: {p}")

    # Extract model and conversation names from filename
    model_name, conv_name = _parse_transcript_filename(p)

    return TranscriptFile(
        path=str(p),
        model_name=model_name,
        conversation_name=conv_name,
        transcript=transcript,
    )


def _parse_transcript_filename(p: Path) -> tuple[str, str]:
    """Extract (model_name, conversation_name) from transcript filename.

    Known patterns from save_transcript / save_model_raw:
        {model}_{conv}_transcript.txt
        {model}_{conv}_model_raw.json

    Returns (model_name, conversation_name) or (stem, "unknown") as fallback.
    """
    stem = p.stem
    for suffix in ("_model_raw", "_transcript"):
        if stem.endswith(suffix):
            prefix = stem[: -len(suffix)]
            # The prefix is {safe_model}_{safe_conv} — try to split on last _
            # but since both parts can have underscores, we use a heuristic:
            # just return the full prefix as model_name and derive conv from parent folder
            return prefix, "graded"

    return stem, "graded"


def load_transcript_files(paths: list[str]) -> list[TranscriptFile]:
    """Load transcript files from a list of paths and/or directories.

    If a path is a directory, loads all *_model_raw.json files first,
    falling back to *_transcript.txt if no JSON found.
    """
    files: list[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            # Prefer JSON files (exact message format)
            jsons = sorted(pp.glob("*_model_raw.json"))
            if jsons:
                files.extend(jsons)
            else:
                # Fall back to text transcripts
                txts = sorted(pp.glob("*_transcript.txt"))
                files.extend(txts)
        elif pp.is_file():
            files.append(pp)
        else:
            raise FileNotFoundError(f"Not found: {p}")

    if not files:
        raise ValueError("No transcript files found")

    return [load_transcript_file(f) for f in files]


def parse_conversation_script(text: str) -> list[str]:
    """Parse a conversation script into a list of user messages.

    Each non-empty line must start with 'user:' (case-insensitive).
    Returns the list of user message strings (trimmed).
    Raises ValueError on invalid input.
    """
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    messages: list[str] = []
    for i, line in enumerate(lines):
        if not line.lower().startswith("user:"):
            raise ValueError(
                f"Line {i+1} does not start with 'user:': {line[:80]!r}"
            )
        msg = line.split(":", 1)[1].strip()
        if not msg:
            raise ValueError(f"Line {i+1} has empty message after 'user:'")
        messages.append(msg)
    if len(messages) < 10:
        raise ValueError(
            f"Need at least 10 user turns, got {len(messages)}"
        )
    return messages


def load_conversations(paths: list[str]) -> list[ConversationScript]:
    """Load conversation scripts from a list of file paths and/or directories.

    If a path is a directory, all .txt files in it are loaded.
    Each file becomes a ConversationScript named after its filename (stem).
    """
    files: list[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            files.extend(sorted(pp.glob("*.txt")))
        elif pp.is_file():
            files.append(pp)
        else:
            raise FileNotFoundError(f"Not found: {p}")

    if not files:
        raise ValueError("No conversation files found")

    conversations: list[ConversationScript] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8")
        turns = parse_conversation_script(text)
        conversations.append(ConversationScript(name=fp.stem, user_turns=turns))

    return conversations


def format_transcript_for_grader(transcript: list[dict]) -> str:
    """Format a transcript for the grader prompt."""
    parts = []
    for msg in transcript:
        role = msg["role"].upper()
        if role == "SYSTEM":
            continue
        parts.append(f"{role}: {msg['content']}")
    return "\n".join(parts)


def parse_grade_response(text: str) -> tuple[list[int], list[str]]:
    """Parse the grader's 12-line response into scores and comments.

    Expected format per line:
        N. <score> - "<commentary>"
    Scores are on a 1-100 scale.
    Returns (scores, comments) each of length NUM_CRITERIA (12).
    Raises ValueError if parsing fails.
    """
    import re

    # Collect all numbered scored lines: "N. SCORE - comment"
    # Supports dashes, en-dashes, em-dashes, optional quotes around comment.
    # Score can be 1-3 digits (1-100).
    pattern = re.compile(
        r'^\s*(\d{1,2})\.\s*(\d{1,3})\s*[-\u2013\u2014]\s*["\u201c]?(.*?)["\u201d]?\s*$'
    )

    parsed: dict[int, tuple[int, str]] = {}

    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = pattern.match(line)
        if m:
            idx = int(m.group(1))
            score = int(m.group(2))
            comment = m.group(3).strip().strip('"').strip('\u201c\u201d')
            if 1 <= score <= 100 and 1 <= idx <= NUM_CRITERIA:
                parsed[idx] = (score, comment)

    # If primary pass missed some, try lenient (no end-of-line anchor, any separator)
    if len(parsed) < NUM_CRITERIA:
        lenient = re.compile(r'^\s*(\d{1,2})\.\s*(\d{1,3})\s*[-\u2013\u2014:]\s*(.*)')
        for line in text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            m = lenient.match(line)
            if m:
                idx = int(m.group(1))
                score = int(m.group(2))
                comment = m.group(3).strip().strip('"').strip('\u201c\u201d')
                if 1 <= score <= 100 and 1 <= idx <= NUM_CRITERIA and idx not in parsed:
                    parsed[idx] = (score, comment)

    if len(parsed) != NUM_CRITERIA:
        raise ValueError(
            f"Expected {NUM_CRITERIA} scored lines, parsed {len(parsed)} "
            f"(got criteria: {sorted(parsed.keys())}). Raw:\n{text[:500]}"
        )

    scores = [parsed[i + 1][0] for i in range(NUM_CRITERIA)]
    comments = [parsed[i + 1][1] for i in range(NUM_CRITERIA)]
    return scores, comments
