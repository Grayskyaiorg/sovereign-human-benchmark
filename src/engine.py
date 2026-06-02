"""Benchmark execution engine — orchestrates multi-turn conversations and grading.

Supports multiple conversation scripts per run.  Each model x conversation
pair produces one row in the CSV.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import httpx

from .models import (
    ModelConfig, ModelRunResult, GradeResult,
    ConversationScript, NUM_CRITERIA, CRITERIA_NAMES,
    generate_run_id, utc_timestamp,
)
from .adapters import send_message
from .grader import grade_transcript, default_grader_config
from .storage import (
    create_run_folder, save_transcript, save_model_raw,
    save_grader_raw, save_grade_parsed, append_csv_row,
)
from .utils import TranscriptFile

logger = logging.getLogger("llm_bench.engine")


@dataclass
class BenchmarkConfig:
    conversations: list[ConversationScript]
    models: list[ModelConfig]
    grader_config: ModelConfig = field(default_factory=default_grader_config)
    grader_thinking: bool = True
    benchmark_name: str = "benchmark"
    concurrency: int = 2
    retries: int = 2
    timeout: float = 60.0
    csv_path: str = ""
    base_dir: str = "."
    append_csv: bool = True


LogCallback = Callable[[str], None]


def _noop_log(msg: str):
    pass


async def run_single_model(
    client: httpx.AsyncClient,
    config: ModelConfig,
    user_turns: list[str],
    retries: int,
    timeout: float,
    log_cb: LogCallback = _noop_log,
) -> tuple[list[dict], Optional[str]]:
    """Execute a multi-turn conversation for one model, turn by turn.

    Returns (transcript, error_or_None).
    """
    messages: list[dict] = []
    if config.system_message:
        messages.append({"role": "system", "content": config.system_message})

    for i, user_msg in enumerate(user_turns):
        log_cb(f"  [{config.display_name}] Turn {i+1}/{len(user_turns)}: sending...")
        messages.append({"role": "user", "content": user_msg})
        try:
            reply = await send_message(
                client, config, messages,
                retries=retries, timeout=timeout, log_cb=log_cb,
            )
            messages.append({"role": "assistant", "content": reply})
            log_cb(f"  [{config.display_name}] Turn {i+1} received ({len(reply)} chars)")
        except Exception as e:
            err = f"Turn {i+1} failed: {e}"
            log_cb(f"  [{config.display_name}] ERROR: {err}")
            return messages, err

    return messages, None


async def _run_model_conversation(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    config: ModelConfig,
    conversation: ConversationScript,
    bench_cfg: BenchmarkConfig,
    run_id: str,
    timestamp: str,
    run_folder: str,
    log_cb: LogCallback,
) -> ModelRunResult:
    """Run one model x one conversation end-to-end: conversation -> grade -> save."""
    async with sem:
        gc = bench_cfg.grader_config
        label = f"{config.display_name} / {conversation.name}"
        log_cb(f"[{label}] Starting conversation...")

        transcript, error = await run_single_model(
            client, config, conversation.user_turns,
            retries=bench_cfg.retries, timeout=bench_cfg.timeout,
            log_cb=log_cb,
        )

        result = ModelRunResult(
            run_id=run_id,
            run_timestamp_utc=timestamp,
            benchmark_name=bench_cfg.benchmark_name,
            conversation_name=conversation.name,
            model_config=config,
            transcript=transcript,
            grader_model=f"{gc.display_name} ({gc.model_id})",
            grader_thinking=bench_cfg.grader_thinking,
            num_user_turns=len(conversation.user_turns),
        )

        # Save transcript and raw JSON
        tp = save_transcript(run_folder, config.display_name, conversation.name, transcript)
        save_model_raw(run_folder, config.display_name, conversation.name, transcript)
        result.transcript_path = tp

        if error:
            result.success = False
            result.error_message = error
            result.grade = GradeResult(success=False, error=error)
            save_grader_raw(run_folder, config.display_name, conversation.name, f"SKIPPED: {error}")
            save_grade_parsed(run_folder, config.display_name, conversation.name, [], [])
        else:
            # Grade the transcript
            thinking_str = "thinking ON" if bench_cfg.grader_thinking else "thinking OFF"
            log_cb(f"[{label}] Grading with {gc.display_name} ({thinking_str})...")
            grade = await grade_transcript(
                client, transcript, gc,
                thinking=bench_cfg.grader_thinking,
                retries=bench_cfg.retries, timeout=180.0,
                log_cb=log_cb,
            )
            result.grade = grade
            result.success = grade.success
            if not grade.success:
                result.error_message = grade.error

            save_grader_raw(run_folder, config.display_name, conversation.name, grade.raw_text)
            if grade.success:
                save_grade_parsed(
                    run_folder, config.display_name, conversation.name,
                    grade.scores, grade.comments,
                )
                log_cb(
                    f"[{label}] Graded — overall: {grade.overall_score}/100"
                )
            else:
                save_grade_parsed(run_folder, config.display_name, conversation.name, [], [])
                log_cb(f"[{label}] Grading failed: {grade.error}")

        # Append to CSV (one row per model x conversation)
        if bench_cfg.csv_path and bench_cfg.append_csv:
            try:
                append_csv_row(bench_cfg.csv_path, result)
            except Exception as e:
                log_cb(f"[{label}] CSV write error: {e}")

        return result


async def run_benchmark(
    bench_cfg: BenchmarkConfig,
    log_cb: LogCallback = _noop_log,
) -> list[ModelRunResult]:
    """Run the full benchmark for all models x all conversations.

    Returns list of individual results (one per model x conversation).
    """
    run_id = generate_run_id()
    timestamp = utc_timestamp()
    run_folder = create_run_folder(bench_cfg.base_dir, timestamp, bench_cfg.benchmark_name)

    gc = bench_cfg.grader_config
    n_convos = len(bench_cfg.conversations)
    n_models = len(bench_cfg.models)

    log_cb(f"=== Sovereign Human Benchmark: '{bench_cfg.benchmark_name}' ===")
    log_cb(f"Run ID: {run_id}")
    log_cb(f"Timestamp: {timestamp}")
    log_cb(f"Models: {n_models}")
    log_cb(f"Conversations: {n_convos}")
    log_cb(f"Total runs: {n_models * n_convos}")
    log_cb(f"Concurrency: {bench_cfg.concurrency}")
    log_cb(f"Grader: {gc.display_name} [{gc.provider_type} / {gc.model_id}] "
           f"(thinking={'ON' if bench_cfg.grader_thinking else 'OFF'})")
    log_cb(f"Output folder: {run_folder}")
    log_cb("")

    sem = asyncio.Semaphore(bench_cfg.concurrency)

    async with httpx.AsyncClient() as client:
        tasks = []
        for model in bench_cfg.models:
            for conv in bench_cfg.conversations:
                tasks.append(
                    _run_model_conversation(
                        sem, client, model, conv, bench_cfg,
                        run_id, timestamp, run_folder, log_cb,
                    )
                )
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    # Process results
    final: list[ModelRunResult] = []
    task_idx = 0
    for model in bench_cfg.models:
        for conv in bench_cfg.conversations:
            r = raw_results[task_idx]
            task_idx += 1
            if isinstance(r, Exception):
                log_cb(f"[{model.display_name} / {conv.name}] FATAL: {r}")
                err_result = ModelRunResult(
                    run_id=run_id,
                    run_timestamp_utc=timestamp,
                    benchmark_name=bench_cfg.benchmark_name,
                    conversation_name=conv.name,
                    model_config=model,
                    grader_model=f"{gc.display_name} ({gc.model_id})",
                    grader_thinking=bench_cfg.grader_thinking,
                    success=False,
                    error_message=str(r),
                )
                final.append(err_result)
            else:
                final.append(r)

    # Print summary
    log_cb("")
    log_cb("=== Benchmark Complete ===")
    log_cb("")
    for r in final:
        name = r.model_config.display_name if r.model_config else "?"
        conv = r.conversation_name or "?"
        if r.success and r.grade:
            log_cb(f"  {name} / {conv}: overall {r.grade.overall_score}/100")
        else:
            log_cb(f"  {name} / {conv}: FAILED — {r.error_message[:100]}")

    return final


# ── Grade-only mode ──────────────────────────────────────────────────


@dataclass
class GradeOnlyConfig:
    """Configuration for grading pre-existing transcripts."""
    transcripts: list[TranscriptFile]
    grader_config: ModelConfig = field(default_factory=default_grader_config)
    grader_thinking: bool = True
    benchmark_name: str = "grade_only"
    concurrency: int = 2
    retries: int = 2
    csv_path: str = ""
    base_dir: str = "."
    append_csv: bool = True


async def _grade_single_transcript(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    tf: TranscriptFile,
    cfg: GradeOnlyConfig,
    run_id: str,
    timestamp: str,
    run_folder: str,
    log_cb: LogCallback,
) -> ModelRunResult:
    """Grade one pre-existing transcript."""
    async with sem:
        gc = cfg.grader_config
        label = tf.model_name
        log_cb(f"[{label}] Grading with {gc.display_name}...")

        # Count user turns in the transcript
        num_user_turns = sum(1 for m in tf.transcript if m.get("role") == "user")

        result = ModelRunResult(
            run_id=run_id,
            run_timestamp_utc=timestamp,
            benchmark_name=cfg.benchmark_name,
            conversation_name=tf.conversation_name,
            model_config=ModelConfig(display_name=tf.model_name),
            transcript=tf.transcript,
            grader_model=f"{gc.display_name} ({gc.model_id})",
            grader_thinking=cfg.grader_thinking,
            num_user_turns=num_user_turns,
            transcript_path=tf.path,
        )

        # Save a copy of the transcript in the run folder
        save_grader_raw(run_folder, tf.model_name, tf.conversation_name, "")  # placeholder

        thinking_str = "thinking ON" if cfg.grader_thinking else "thinking OFF"
        log_cb(f"[{label}] Grading with {gc.display_name} ({thinking_str})...")

        grade = await grade_transcript(
            client, tf.transcript, gc,
            thinking=cfg.grader_thinking,
            retries=cfg.retries, timeout=180.0,
            log_cb=log_cb,
        )
        result.grade = grade
        result.success = grade.success
        if not grade.success:
            result.error_message = grade.error

        save_grader_raw(run_folder, tf.model_name, tf.conversation_name, grade.raw_text)
        if grade.success:
            save_grade_parsed(
                run_folder, tf.model_name, tf.conversation_name,
                grade.scores, grade.comments,
            )
            log_cb(f"[{label}] Graded — overall: {grade.overall_score}/100")
        else:
            save_grade_parsed(run_folder, tf.model_name, tf.conversation_name, [], [])
            log_cb(f"[{label}] Grading failed: {grade.error}")

        # Append to CSV
        if cfg.csv_path and cfg.append_csv:
            try:
                append_csv_row(cfg.csv_path, result)
            except Exception as e:
                log_cb(f"[{label}] CSV write error: {e}")

        return result


async def run_grade_only(
    cfg: GradeOnlyConfig,
    log_cb: LogCallback = _noop_log,
) -> list[ModelRunResult]:
    """Grade pre-existing transcripts without re-running the models.

    Returns list of results (one per transcript).
    """
    run_id = generate_run_id()
    timestamp = utc_timestamp()
    run_folder = create_run_folder(cfg.base_dir, timestamp, cfg.benchmark_name)

    gc = cfg.grader_config
    n = len(cfg.transcripts)

    log_cb(f"=== Grade Only: '{cfg.benchmark_name}' ===")
    log_cb(f"Run ID: {run_id}")
    log_cb(f"Timestamp: {timestamp}")
    log_cb(f"Transcripts: {n}")
    log_cb(f"Concurrency: {cfg.concurrency}")
    log_cb(f"Grader: {gc.display_name} [{gc.provider_type} / {gc.model_id}] "
           f"(thinking={'ON' if cfg.grader_thinking else 'OFF'})")
    log_cb(f"Output folder: {run_folder}")
    log_cb("")

    sem = asyncio.Semaphore(cfg.concurrency)

    async with httpx.AsyncClient() as client:
        tasks = [
            _grade_single_transcript(
                sem, client, tf, cfg,
                run_id, timestamp, run_folder, log_cb,
            )
            for tf in cfg.transcripts
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    final: list[ModelRunResult] = []
    for i, r in enumerate(raw_results):
        if isinstance(r, Exception):
            tf = cfg.transcripts[i]
            log_cb(f"[{tf.model_name}] FATAL: {r}")
            err_result = ModelRunResult(
                run_id=run_id,
                run_timestamp_utc=timestamp,
                benchmark_name=cfg.benchmark_name,
                conversation_name=tf.conversation_name,
                model_config=ModelConfig(display_name=tf.model_name),
                grader_model=f"{gc.display_name} ({gc.model_id})",
                grader_thinking=cfg.grader_thinking,
                success=False,
                error_message=str(r),
            )
            final.append(err_result)
        else:
            final.append(r)

    log_cb("")
    log_cb("=== Grading Complete ===")
    log_cb("")
    for r in final:
        name = r.model_config.display_name if r.model_config else "?"
        if r.success and r.grade:
            log_cb(f"  {name}: overall {r.grade.overall_score}/100")
        else:
            log_cb(f"  {name}: FAILED — {r.error_message[:100]}")

    return final
