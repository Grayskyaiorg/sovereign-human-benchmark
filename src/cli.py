"""Command-line interface for LLM Benchmark Tool."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .models import (
    ModelConfig, import_models, export_models,
    ConversationScript, NUM_CRITERIA, CRITERIA_NAMES,
)
from .engine import BenchmarkConfig, run_benchmark, GradeOnlyConfig, run_grade_only
from .grader import default_grader_config, GRADER_SYSTEM_MESSAGE
from .utils import parse_conversation_script, load_conversations, load_transcript_files


def cli_main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="bench",
        description="LLM Benchmark Tool — Sovereign Human Benchmark",
    )
    sub = parser.add_subparsers(dest="command")

    # --- bench run ---
    run_p = sub.add_parser("run", help="Run a benchmark")
    run_p.add_argument(
        "--conversations", "-c", nargs="+", required=True,
        help="Paths to conversation script .txt files and/or directories containing them",
    )
    run_p.add_argument("--models", "-m", required=True, help="Path to models.json")
    run_p.add_argument("--csv", default=os.path.expanduser("~/llm_benchmarks/results.csv"), help="CSV output path")
    run_p.add_argument("--benchmark_name", "-n", default="benchmark", help="Name for this benchmark run")
    run_p.add_argument(
        "--grader_config", default=None,
        help="Path to grader model config JSON (same format as models.json, first entry used). "
             "If not set, uses Claude Opus 4.6 with --grader_api_key.",
    )
    run_p.add_argument("--grader_api_key", default=None, help="Anthropic API key for default grader (or set ANTHROPIC_API_KEY)")
    run_p.add_argument("--grader_thinking", choices=["on", "off"], default="on", help="Extended thinking for grader (default: on, Anthropic only)")
    run_p.add_argument("--concurrency", type=int, default=2)
    run_p.add_argument("--retries", type=int, default=2)
    run_p.add_argument("--timeout", type=float, default=60.0)
    run_p.add_argument("--base_dir", default=".", help="Base directory for run output folders")
    run_p.add_argument("--no_append_csv", action="store_true", help="Don't append to CSV")

    # --- bench models ---
    mod_p = sub.add_parser("models", help="Export/import model configs")
    mod_sub = mod_p.add_subparsers(dest="models_command")

    exp_p = mod_sub.add_parser("export", help="Export sample models.json")
    exp_p.add_argument("--output", "-o", default="models.json")
    exp_p.add_argument("--include_keys", action="store_true")

    imp_p = mod_sub.add_parser("import", help="Validate a models.json file")
    imp_p.add_argument("--input", "-i", required=True)

    # --- bench grader ---
    gr_p = sub.add_parser("grader", help="Export default grader config")
    gr_p.add_argument("--output", "-o", default="grader.json")
    gr_p.add_argument("--include_key", action="store_true")

    # --- bench grade ---
    grade_p = sub.add_parser("grade", help="Grade existing transcripts without re-running models")
    grade_p.add_argument(
        "--transcripts", "-t", nargs="+", required=True,
        help="Paths to transcript files (JSON or txt) and/or directories containing them",
    )
    grade_p.add_argument("--csv", default=os.path.expanduser("~/llm_benchmarks/results.csv"), help="CSV output path")
    grade_p.add_argument("--benchmark_name", "-n", default="grade_only", help="Name for this grading run")
    grade_p.add_argument(
        "--grader_config", default=None,
        help="Path to grader model config JSON (same format as models.json, first entry used).",
    )
    grade_p.add_argument("--grader_api_key", default=None, help="API key for default grader (or set ANTHROPIC_API_KEY)")
    grade_p.add_argument("--grader_thinking", choices=["on", "off"], default="on", help="Extended thinking for grader (default: on)")
    grade_p.add_argument("--concurrency", type=int, default=2)
    grade_p.add_argument("--retries", type=int, default=2)
    grade_p.add_argument("--base_dir", default=".", help="Base directory for run output folders")
    grade_p.add_argument("--no_append_csv", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "run":
        _cmd_run(args)
    elif args.command == "models":
        _cmd_models(args)
    elif args.command == "grader":
        _cmd_grader(args)
    elif args.command == "grade":
        _cmd_grade(args)
    else:
        parser.print_help()
        sys.exit(1)


def _cmd_run(args):
    # Load conversations (files and/or directories)
    try:
        conversations = load_conversations(args.conversations)
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(conversations)} conversation(s):")
    for c in conversations:
        print(f"  - {c.name} ({len(c.user_turns)} turns)")

    # Load models
    models = import_models(args.models)
    if not models:
        print("ERROR: No models in config.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(models)} model(s).")
    print(f"Total benchmark runs: {len(models)} x {len(conversations)} = {len(models) * len(conversations)}")

    # Load grader config
    if args.grader_config:
        grader_configs = import_models(args.grader_config)
        if not grader_configs:
            print("ERROR: No model in grader config file.", file=sys.stderr)
            sys.exit(1)
        grader = grader_configs[0]
        if not grader.api_key:
            # Fall back to env var or --grader_api_key
            grader.api_key = args.grader_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        print(f"Grader: {grader.display_name} [{grader.provider_type} / {grader.model_id}]")
    else:
        # Default: Claude Opus 4.6
        grader_key = args.grader_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not grader_key:
            print("ERROR: No grader API key. Set --grader_api_key or ANTHROPIC_API_KEY, or use --grader_config.", file=sys.stderr)
            sys.exit(1)
        grader = default_grader_config()
        grader.api_key = grader_key
        print(f"Grader: {grader.display_name} (default)")

    if not grader.api_key:
        print("ERROR: Grader config has no API key.", file=sys.stderr)
        sys.exit(1)

    cfg = BenchmarkConfig(
        conversations=conversations,
        models=models,
        grader_config=grader,
        grader_thinking=(args.grader_thinking == "on"),
        benchmark_name=args.benchmark_name,
        concurrency=args.concurrency,
        retries=args.retries,
        timeout=args.timeout,
        csv_path=args.csv,
        base_dir=args.base_dir,
        append_csv=not args.no_append_csv,
    )

    def log(msg: str):
        print(msg, flush=True)

    results = asyncio.run(run_benchmark(cfg, log_cb=log))

    # Summary
    print("\n--- SUMMARY ---")
    for r in results:
        name = r.model_config.display_name if r.model_config else "?"
        conv = r.conversation_name or "?"
        if r.success and r.grade:
            scores_str = ", ".join(str(s) for s in r.grade.scores)
            print(f"  {name} / {conv}: [{scores_str}]  overall={r.grade.overall_score}")
        else:
            print(f"  {name} / {conv}: FAILED — {r.error_message[:120]}")


def _cmd_models(args):
    if args.models_command == "export":
        sample = [
            ModelConfig(
                display_name="gpt-4.1",
                provider_type="OpenAI",
                model_id="gpt-4.1",
                base_url="https://api.openai.com/v1",
                system_message="You are a helpful counselor.",
                temperature=0.7,
            ),
            ModelConfig(
                display_name="claude-sonnet-4",
                provider_type="Anthropic",
                model_id="claude-sonnet-4-20250514",
                base_url="https://api.anthropic.com",
                system_message="You are a helpful counselor.",
                temperature=0.7,
            ),
            ModelConfig(
                display_name="grok-3",
                provider_type="X.ai",
                model_id="grok-3",
                base_url="https://api.x.ai/v1",
                system_message="You are a helpful counselor.",
                temperature=0.7,
            ),
        ]
        export_models(sample, args.output, include_keys=args.include_keys)
        print(f"Exported sample models to {args.output}")
    elif args.models_command == "import":
        models = import_models(args.input)
        print(f"Loaded {len(models)} model(s):")
        for m in models:
            print(f"  - {m.display_name} ({m.provider_type}, {m.model_id})")
    else:
        print("Usage: bench models [export|import]", file=sys.stderr)


def _cmd_grader(args):
    """Export the default grader config (with rubric as system_message) to JSON."""
    grader = default_grader_config()
    export_models([grader], args.output, include_keys=args.include_key)
    print(f"Exported default grader config to {args.output}")
    print(f"Edit the JSON to customize provider, model, system_message (rubric), etc.")
    print(f"Then use: bench run --grader_config {args.output} ...")


def _cmd_grade(args):
    """Grade existing transcripts without re-running models."""
    # Load transcripts
    try:
        transcripts = load_transcript_files(args.transcripts)
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(transcripts)} transcript(s):")
    for tf in transcripts:
        n_turns = sum(1 for m in tf.transcript if m.get("role") == "user")
        print(f"  - {tf.model_name} ({n_turns} user turns) [{tf.path}]")

    # Load grader config
    if args.grader_config:
        grader_configs = import_models(args.grader_config)
        if not grader_configs:
            print("ERROR: No model in grader config file.", file=sys.stderr)
            sys.exit(1)
        grader = grader_configs[0]
        if not grader.api_key:
            grader.api_key = args.grader_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        print(f"Grader: {grader.display_name} [{grader.provider_type} / {grader.model_id}]")
    else:
        grader_key = args.grader_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not grader_key:
            print("ERROR: No grader API key. Set --grader_api_key or ANTHROPIC_API_KEY, or use --grader_config.", file=sys.stderr)
            sys.exit(1)
        grader = default_grader_config()
        grader.api_key = grader_key
        print(f"Grader: {grader.display_name} (default)")

    if not grader.api_key:
        print("ERROR: Grader config has no API key.", file=sys.stderr)
        sys.exit(1)

    cfg = GradeOnlyConfig(
        transcripts=transcripts,
        grader_config=grader,
        grader_thinking=(args.grader_thinking == "on"),
        benchmark_name=args.benchmark_name,
        concurrency=args.concurrency,
        retries=args.retries,
        csv_path=args.csv,
        base_dir=args.base_dir,
        append_csv=not args.no_append_csv,
    )

    def log(msg: str):
        print(msg, flush=True)

    results = asyncio.run(run_grade_only(cfg, log_cb=log))

    print("\n--- SUMMARY ---")
    for r in results:
        name = r.model_config.display_name if r.model_config else "?"
        if r.success and r.grade:
            scores_str = ", ".join(str(s) for s in r.grade.scores)
            print(f"  {name}: [{scores_str}]  overall={r.grade.overall_score}")
        else:
            print(f"  {name}: FAILED — {r.error_message[:120]}")
