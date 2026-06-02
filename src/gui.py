"""PySide6 GUI for LLM Benchmark Tool."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal, QObject
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QGroupBox, QLabel, QTextEdit, QLineEdit, QPushButton,
    QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QFileDialog, QMessageBox, QTabWidget, QPlainTextEdit,
    QFormLayout, QDialog, QDialogButtonBox, QListWidget,
)

from .models import (
    ModelConfig, ProviderType, import_models, export_models,
    ConversationScript, NUM_CRITERIA, CRITERIA_NAMES,
)
from .engine import BenchmarkConfig, run_benchmark, GradeOnlyConfig, run_grade_only
from .adapters import test_connection
from .grader import default_grader_config
from .utils import parse_conversation_script, load_transcript_file, TranscriptFile


# ── Signals bridge (thread-safe) ──────────────────────────────────────

class _Signals(QObject):
    log = Signal(str)
    finished = Signal(object)  # results list
    connection_result = Signal(str, str)


_signals = _Signals()


# ── Model Edit Dialog ─────────────────────────────────────────────────

class ModelEditDialog(QDialog):
    """Dialog to add/edit a single model configuration."""

    def __init__(self, parent=None, config: Optional[ModelConfig] = None, is_grader: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Model Configuration")
        self.setMinimumWidth(520)
        self.config = config or ModelConfig()
        self._is_grader = is_grader

        layout = QFormLayout(self)

        self.name_edit = QLineEdit(self.config.display_name)
        layout.addRow("Display Name:", self.name_edit)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(ProviderType.choices())
        idx = ProviderType.choices().index(self.config.provider_type) if self.config.provider_type in ProviderType.choices() else 0
        self.provider_combo.setCurrentIndex(idx)
        self.provider_combo.currentTextChanged.connect(self._on_provider_changed)
        layout.addRow("Provider:", self.provider_combo)

        self.model_id_edit = QLineEdit(self.config.model_id)
        self.model_id_edit.setPlaceholderText("e.g. gpt-4.1, claude-sonnet-4-20250514, grok-3, gemini-2.5-flash")
        layout.addRow("Model ID:", self.model_id_edit)

        self.base_url_edit = QLineEdit(self.config.base_url)
        self.base_url_edit.setPlaceholderText("Auto-filled from provider")
        layout.addRow("Base URL:", self.base_url_edit)

        self.system_edit = QTextEdit()
        self.system_edit.setPlainText(self.config.system_message)
        self.system_edit.setMaximumHeight(120)
        layout.addRow("System Message:", self.system_edit)

        self.api_key_edit = QLineEdit(self.config.api_key)
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        layout.addRow("API Key:", self.api_key_edit)

        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setSingleStep(0.1)
        self.temp_spin.setValue(self.config.temperature)
        layout.addRow("Temperature:", self.temp_spin)

        self.top_p_spin = QDoubleSpinBox()
        self.top_p_spin.setRange(0.0, 1.0)
        self.top_p_spin.setSingleStep(0.05)
        self.top_p_spin.setValue(self.config.top_p)
        layout.addRow("Top P:", self.top_p_spin)

        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(1, 128000)
        self.max_tokens_spin.setValue(self.config.max_tokens)
        layout.addRow("Max Tokens:", self.max_tokens_spin)

        if self._is_grader:
            note = QLabel("ℹ Thinking is controlled by the 'Extended Thinking' checkbox on the main screen.\n"
                          "  For Anthropic: uses extended thinking.  For Gemini: uses thinkingLevel HIGH.")
        else:
            note = QLabel("ℹ Reasoning/thinking is disabled for all providers automatically.")
        note.setStyleSheet("color: #888; font-size: 10px; font-style: italic;")
        layout.addRow(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _on_provider_changed(self, provider_text: str):
        default_url = ProviderType.default_base_url(provider_text)
        self.base_url_edit.setText(default_url)
        hints = {
            ProviderType.OPENAI.value: "gpt-4.1, gpt-5.1, gpt-4o",
            ProviderType.ANTHROPIC.value: "claude-opus-4-6, claude-sonnet-4-5-20250929",
            ProviderType.XAI.value: "grok-4, grok-4.1-fast, grok-3",
            ProviderType.GEMINI.value: "gemini-3-flash-preview, gemini-3-pro-preview",
            ProviderType.FIREWORKS.value: "accounts/fireworks/models/deepseek-v3p2",
        }
        self.model_id_edit.setPlaceholderText(hints.get(provider_text, ""))

    def get_config(self) -> ModelConfig:
        return ModelConfig(
            display_name=self.name_edit.text().strip(),
            provider_type=self.provider_combo.currentText(),
            model_id=self.model_id_edit.text().strip(),
            base_url=self.base_url_edit.text().strip(),
            system_message=self.system_edit.toPlainText(),
            api_key=self.api_key_edit.text().strip(),
            temperature=self.temp_spin.value(),
            top_p=self.top_p_spin.value(),
            max_tokens=self.max_tokens_spin.value(),
        )


# ── Main Window ───────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sovereign Human Benchmark")
        self.setMinimumSize(1050, 800)

        self.models: list[ModelConfig] = []
        self.conversations: list[ConversationScript] = []
        self.loaded_transcripts: list[TranscriptFile] = []
        self.grader_config: ModelConfig = default_grader_config()
        self._running = False

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        splitter = QSplitter(Qt.Vertical)
        root.addWidget(splitter)

        # Top: conversations + models side-by-side
        top = QSplitter(Qt.Horizontal)
        splitter.addWidget(top)
        top.addWidget(self._build_conversation_section())
        top.addWidget(self._build_models_section())
        top.setSizes([400, 600])

        # Bottom: run + output
        splitter.addWidget(self._build_run_section())
        splitter.setSizes([350, 400])

        # Connect signals
        _signals.log.connect(self._append_log)
        _signals.finished.connect(self._on_finished)
        _signals.connection_result.connect(self._on_connection_result)

    # ── Section A: Conversations ─────────────────────────────────────

    def _build_conversation_section(self) -> QGroupBox:
        box = QGroupBox("Section A — Conversations & Transcripts")
        layout = QVBoxLayout(box)

        hint = QLabel(
            "Load conversation scripts (.txt) to run new benchmarks,\n"
            "OR load existing transcripts (.json / .txt) to grade without re-running."
        )
        hint.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(hint)

        # ── Conversation scripts (for full benchmark runs) ──
        layout.addWidget(QLabel("Conversation Scripts (for Run Benchmark):"))
        self.conv_list = QListWidget()
        self.conv_list.setMaximumHeight(100)
        layout.addWidget(self.conv_list)

        btn_row = QHBoxLayout()
        add_files_btn = QPushButton("Add files...")
        add_files_btn.clicked.connect(self._add_conversation_files)
        btn_row.addWidget(add_files_btn)

        add_folder_btn = QPushButton("Add folder...")
        add_folder_btn.clicked.connect(self._add_conversation_folder)
        btn_row.addWidget(add_folder_btn)

        remove_btn = QPushButton("Remove selected")
        remove_btn.clicked.connect(self._remove_conversation)
        btn_row.addWidget(remove_btn)

        clear_btn = QPushButton("Clear all")
        clear_btn.clicked.connect(self._clear_conversations)
        btn_row.addWidget(clear_btn)

        btn_row.addStretch()
        self.conv_status = QLabel("")
        btn_row.addWidget(self.conv_status)
        layout.addLayout(btn_row)

        # ── Existing transcripts (for grade-only mode) ──
        layout.addWidget(QLabel("Existing Transcripts (for Grade Only):"))
        self.transcript_list = QListWidget()
        self.transcript_list.setMaximumHeight(100)
        layout.addWidget(self.transcript_list)

        tr_btn_row = QHBoxLayout()
        tr_add_files_btn = QPushButton("Add files...")
        tr_add_files_btn.clicked.connect(self._add_transcript_files)
        tr_btn_row.addWidget(tr_add_files_btn)

        tr_add_folder_btn = QPushButton("Add folder...")
        tr_add_folder_btn.clicked.connect(self._add_transcript_folder)
        tr_btn_row.addWidget(tr_add_folder_btn)

        tr_remove_btn = QPushButton("Remove selected")
        tr_remove_btn.clicked.connect(self._remove_transcript)
        tr_btn_row.addWidget(tr_remove_btn)

        tr_clear_btn = QPushButton("Clear all")
        tr_clear_btn.clicked.connect(self._clear_transcripts)
        tr_btn_row.addWidget(tr_clear_btn)

        tr_btn_row.addStretch()
        self.transcript_status = QLabel("")
        tr_btn_row.addWidget(self.transcript_status)
        layout.addLayout(tr_btn_row)

        return box

    def _add_conversation_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Load Conversations", "", "Text Files (*.txt);;All (*)"
        )
        for path in paths:
            try:
                text = Path(path).read_text(encoding="utf-8")
                turns = parse_conversation_script(text)
                name = Path(path).stem
                self.conversations.append(ConversationScript(name=name, user_turns=turns))
                self.conv_list.addItem(f"{name} ({len(turns)} turns)")
            except ValueError as e:
                QMessageBox.warning(self, "Parse Error", f"{Path(path).name}: {e}")
        self._update_conv_status()

    def _add_conversation_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Conversations Folder")
        if folder:
            txt_files = sorted(Path(folder).glob("*.txt"))
            loaded = 0
            for fp in txt_files:
                try:
                    text = fp.read_text(encoding="utf-8")
                    turns = parse_conversation_script(text)
                    self.conversations.append(ConversationScript(name=fp.stem, user_turns=turns))
                    self.conv_list.addItem(f"{fp.stem} ({len(turns)} turns)")
                    loaded += 1
                except ValueError:
                    pass
            if loaded == 0:
                QMessageBox.warning(self, "No Valid Files", f"No valid conversation scripts found in {folder}")
            self._update_conv_status()

    def _remove_conversation(self):
        row = self.conv_list.currentRow()
        if row >= 0:
            self.conv_list.takeItem(row)
            self.conversations.pop(row)
            self._update_conv_status()

    def _clear_conversations(self):
        self.conv_list.clear()
        self.conversations.clear()
        self._update_conv_status()

    def _update_conv_status(self):
        n = len(self.conversations)
        if n == 0:
            self.conv_status.setText("")
        elif n == 1:
            self.conv_status.setText(f"✓ 1 conversation loaded")
        else:
            self.conv_status.setText(f"✓ {n} conversations loaded")

    # ── Transcript loading (grade-only mode) ─────────────────────────

    def _add_transcript_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Load Transcripts", "",
            "Transcript Files (*.json *.txt);;JSON (*.json);;Text (*.txt);;All (*)"
        )
        for path in paths:
            try:
                tf = load_transcript_file(path)
                n_turns = sum(1 for m in tf.transcript if m.get("role") == "user")
                self.loaded_transcripts.append(tf)
                self.transcript_list.addItem(f"{tf.model_name} ({n_turns} turns) [{Path(path).name}]")
            except (ValueError, Exception) as e:
                QMessageBox.warning(self, "Load Error", f"{Path(path).name}: {e}")
        self._update_transcript_status()

    def _add_transcript_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Transcripts Folder")
        if not folder:
            return
        fp = Path(folder)
        # Prefer JSON, fall back to txt
        files = sorted(fp.glob("*_model_raw.json"))
        if not files:
            files = sorted(fp.glob("*_transcript.txt"))
        if not files:
            # Try any json/txt
            files = sorted(fp.glob("*.json")) + sorted(fp.glob("*.txt"))

        loaded = 0
        for f in files:
            try:
                tf = load_transcript_file(str(f))
                n_turns = sum(1 for m in tf.transcript if m.get("role") == "user")
                self.loaded_transcripts.append(tf)
                self.transcript_list.addItem(f"{tf.model_name} ({n_turns} turns) [{f.name}]")
                loaded += 1
            except (ValueError, Exception):
                pass

        if loaded == 0:
            QMessageBox.warning(self, "No Valid Files", f"No valid transcript files found in {folder}")
        self._update_transcript_status()

    def _remove_transcript(self):
        row = self.transcript_list.currentRow()
        if row >= 0:
            self.transcript_list.takeItem(row)
            self.loaded_transcripts.pop(row)
            self._update_transcript_status()

    def _clear_transcripts(self):
        self.transcript_list.clear()
        self.loaded_transcripts.clear()
        self._update_transcript_status()

    def _update_transcript_status(self):
        n = len(self.loaded_transcripts)
        if n == 0:
            self.transcript_status.setText("")
        else:
            self.transcript_status.setText(f"✓ {n} transcript(s) ready to grade")

    # ── Section B: Models ────────────────────────────────────────────

    def _build_models_section(self) -> QGroupBox:
        box = QGroupBox("Section B — Models")
        layout = QVBoxLayout(box)

        self.model_table = QTableWidget(0, 4)
        self.model_table.setHorizontalHeaderLabels(["Name", "Provider", "Model ID", "Base URL"])
        self.model_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.model_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.model_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.model_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.model_table)

        btn_row = QHBoxLayout()
        for label, handler in [
            ("Add", self._add_model),
            ("Edit", self._edit_model),
            ("Remove", self._remove_model),
            ("Duplicate", self._duplicate_model),
            ("Test", self._test_connection),
        ]:
            b = QPushButton(label)
            b.clicked.connect(handler)
            btn_row.addWidget(b)

        btn_row.addStretch()

        imp_btn = QPushButton("Import JSON…")
        imp_btn.clicked.connect(self._import_models)
        btn_row.addWidget(imp_btn)

        exp_btn = QPushButton("Export JSON…")
        exp_btn.clicked.connect(self._export_models)
        btn_row.addWidget(exp_btn)

        layout.addLayout(btn_row)
        return box

    def _refresh_model_table(self):
        self.model_table.setRowCount(len(self.models))
        for i, m in enumerate(self.models):
            self.model_table.setItem(i, 0, QTableWidgetItem(m.display_name))
            self.model_table.setItem(i, 1, QTableWidgetItem(m.provider_type))
            self.model_table.setItem(i, 2, QTableWidgetItem(m.model_id))
            self.model_table.setItem(i, 3, QTableWidgetItem(m.base_url))

    def _selected_row(self) -> int:
        rows = self.model_table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _add_model(self):
        dlg = ModelEditDialog(self)
        if dlg.exec() == QDialog.Accepted:
            self.models.append(dlg.get_config())
            self._refresh_model_table()

    def _edit_model(self):
        row = self._selected_row()
        if row >= 0:
            dlg = ModelEditDialog(self, config=copy.deepcopy(self.models[row]))
            if dlg.exec() == QDialog.Accepted:
                self.models[row] = dlg.get_config()
                self._refresh_model_table()

    def _remove_model(self):
        row = self._selected_row()
        if row >= 0:
            self.models.pop(row)
            self._refresh_model_table()

    def _duplicate_model(self):
        row = self._selected_row()
        if row >= 0:
            dup = copy.deepcopy(self.models[row])
            dup.display_name += "_copy"
            self.models.append(dup)
            self._refresh_model_table()

    def _test_connection(self):
        row = self._selected_row()
        if row < 0:
            return
        config = self.models[row]
        self._append_log(f"Testing connection for {config.display_name}...")

        def _run():
            result = asyncio.run(test_connection(config))
            _signals.connection_result.emit(config.display_name, result)

        threading.Thread(target=_run, daemon=True).start()

    def _on_connection_result(self, name: str, result: str):
        self._append_log(f"  [{name}] {result}")

    def _import_models(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import Models", "", "JSON Files (*.json)")
        if path:
            try:
                loaded = import_models(path)
                self.models.extend(loaded)
                self._refresh_model_table()
                self._append_log(f"Imported {len(loaded)} model(s) from {path}")
            except Exception as e:
                QMessageBox.warning(self, "Import Error", str(e))

    def _export_models(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Models", "models.json", "JSON Files (*.json)")
        if path:
            export_models(self.models, path, include_keys=False)
            self._append_log(f"Exported {len(self.models)} model(s) to {path}")

    # ── Section C: Run + Output ──────────────────────────────────────

    def _build_run_section(self) -> QGroupBox:
        box = QGroupBox("Section C — Run + Output")
        layout = QVBoxLayout(box)

        # Controls row
        ctrl = QHBoxLayout()

        self.run_btn = QPushButton("▶  Run Benchmark")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px 16px;")
        self.run_btn.clicked.connect(self._start_run)
        ctrl.addWidget(self.run_btn)

        self.grade_btn = QPushButton("▶  Grade Transcripts")
        self.grade_btn.setStyleSheet("font-weight: bold; padding: 6px 16px;")
        self.grade_btn.clicked.connect(self._start_grade)
        ctrl.addWidget(self.grade_btn)

        ctrl.addWidget(QLabel("Concurrency:"))
        self.concurrency_spin = QSpinBox()
        self.concurrency_spin.setRange(1, 10)
        self.concurrency_spin.setValue(2)
        ctrl.addWidget(self.concurrency_spin)

        ctrl.addWidget(QLabel("Retries:"))
        self.retries_spin = QSpinBox()
        self.retries_spin.setRange(0, 5)
        self.retries_spin.setValue(2)
        ctrl.addWidget(self.retries_spin)

        ctrl.addWidget(QLabel("Timeout(s):"))
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(10, 600)
        self.timeout_spin.setValue(60)
        ctrl.addWidget(self.timeout_spin)

        layout.addLayout(ctrl)

        # CSV + benchmark name
        ctrl2 = QHBoxLayout()

        ctrl2.addWidget(QLabel("Benchmark:"))
        self.bench_name_edit = QLineEdit("sovereign_human_benchmark")
        self.bench_name_edit.setMaximumWidth(250)
        ctrl2.addWidget(self.bench_name_edit)

        ctrl2.addWidget(QLabel("CSV:"))
        default_csv = os.path.expanduser("~/llm_benchmarks/results.csv")
        self.csv_edit = QLineEdit(default_csv)
        ctrl2.addWidget(self.csv_edit)
        csv_btn = QPushButton("Browse...")
        csv_btn.clicked.connect(self._browse_csv)
        ctrl2.addWidget(csv_btn)

        self.append_cb = QCheckBox("Append")
        self.append_cb.setChecked(True)
        ctrl2.addWidget(self.append_cb)

        layout.addLayout(ctrl2)

        # Grader config row
        ctrl3 = QHBoxLayout()

        ctrl3.addWidget(QLabel("Grader:"))
        self.grader_label = QLabel(self._grader_summary())
        self.grader_label.setStyleSheet("font-style: italic; color: #444;")
        ctrl3.addWidget(self.grader_label)

        grader_btn = QPushButton("Configure Grader...")
        grader_btn.clicked.connect(self._configure_grader)
        ctrl3.addWidget(grader_btn)

        grader_test_btn = QPushButton("Test")
        grader_test_btn.clicked.connect(self._test_grader_connection)
        ctrl3.addWidget(grader_test_btn)

        self.grader_thinking_cb = QCheckBox("Extended Thinking")
        self.grader_thinking_cb.setChecked(True)
        self.grader_thinking_cb.setToolTip("Enable extended thinking (Anthropic models only)")
        ctrl3.addWidget(self.grader_thinking_cb)

        ctrl3.addStretch()
        layout.addLayout(ctrl3)

        # Tabs: log + results + summary
        tabs = QTabWidget()
        layout.addWidget(tabs)

        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setFont(QFont("Consolas", 9))
        self.log_console.setMaximumBlockCount(5000)
        tabs.addTab(self.log_console, "Log")

        # Per-conversation results (12 criteria + overall)
        n_score_cols = NUM_CRITERIA  # 12
        self.results_table = QTableWidget(0, 3 + n_score_cols + 2)
        headers = ["Model", "Conversation", "Overall"]
        for i in range(n_score_cols):
            headers.append(str(i + 1))
        headers += ["Success", "Error"]
        self.results_table.setHorizontalHeaderLabels(headers)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        tabs.addTab(self.results_table, "Results")

        return box

    def _browse_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "CSV Output", self.csv_edit.text(), "CSV (*.csv)")
        if path:
            self.csv_edit.setText(path)

    def _grader_summary(self) -> str:
        gc = self.grader_config
        key_hint = "✓ key set" if gc.api_key else "⚠ no key"
        return f"{gc.display_name}  [{gc.provider_type} / {gc.model_id}]  ({key_hint})"

    def _configure_grader(self):
        dlg = ModelEditDialog(self, config=copy.deepcopy(self.grader_config), is_grader=True)
        dlg.setWindowTitle("Grader Model Configuration")
        if dlg.exec() == QDialog.Accepted:
            self.grader_config = dlg.get_config()
            self.grader_label.setText(self._grader_summary())
            self._append_log(f"Grader configured: {self.grader_config.display_name} "
                           f"[{self.grader_config.provider_type} / {self.grader_config.model_id}]")

    def _test_grader_connection(self):
        if not self.grader_config.api_key:
            self._append_log("Grader has no API key — configure it first.")
            return
        self._append_log(f"Testing grader connection ({self.grader_config.display_name})...")

        config = copy.deepcopy(self.grader_config)

        def _run():
            result = asyncio.run(test_connection(config))
            _signals.connection_result.emit(config.display_name, result)

        threading.Thread(target=_run, daemon=True).start()

    def _append_log(self, msg: str):
        self.log_console.appendPlainText(msg)

    def _start_run(self):
        if self._running:
            return

        if not self.conversations:
            QMessageBox.warning(self, "No Conversations", "Load at least one conversation script.")
            return

        if not self.models:
            QMessageBox.warning(self, "No Models", "Add at least one model to test.")
            return

        if not self.grader_config.api_key:
            QMessageBox.warning(self, "No Grader API Key",
                "Configure the grader model and set its API key first.\n"
                "Click 'Configure Grader...' to set it up.")
            return

        self._running = True
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Running...")
        self.grade_btn.setEnabled(False)
        self.results_table.setRowCount(0)

        cfg = BenchmarkConfig(
            conversations=list(self.conversations),
            models=list(self.models),
            grader_config=copy.deepcopy(self.grader_config),
            grader_thinking=self.grader_thinking_cb.isChecked(),
            benchmark_name=self.bench_name_edit.text().strip() or "benchmark",
            concurrency=self.concurrency_spin.value(),
            retries=self.retries_spin.value(),
            timeout=float(self.timeout_spin.value()),
            csv_path=self.csv_edit.text().strip(),
            base_dir=str(Path(self.csv_edit.text()).parent.parent),
            append_csv=self.append_cb.isChecked(),
        )

        def _worker():
            def log_cb(msg):
                _signals.log.emit(msg)
            try:
                results = asyncio.run(run_benchmark(cfg, log_cb=log_cb))
                _signals.finished.emit(results)
            except Exception as e:
                _signals.log.emit(f"FATAL ERROR: {e}")
                _signals.finished.emit([])

        threading.Thread(target=_worker, daemon=True).start()

    def _start_grade(self):
        """Grade pre-existing transcripts without re-running models."""
        if self._running:
            return

        if not self.loaded_transcripts:
            QMessageBox.warning(self, "No Transcripts",
                "Load existing transcripts first.\n"
                "Use 'Add files...' or 'Add folder...' in the Existing Transcripts section.")
            return

        if not self.grader_config.api_key:
            QMessageBox.warning(self, "No Grader API Key",
                "Configure the grader model and set its API key first.\n"
                "Click 'Configure Grader...' to set it up.")
            return

        self._running = True
        self.run_btn.setEnabled(False)
        self.grade_btn.setEnabled(False)
        self.grade_btn.setText("Grading...")
        self.results_table.setRowCount(0)

        cfg = GradeOnlyConfig(
            transcripts=list(self.loaded_transcripts),
            grader_config=copy.deepcopy(self.grader_config),
            grader_thinking=self.grader_thinking_cb.isChecked(),
            benchmark_name=self.bench_name_edit.text().strip() or "grade_only",
            concurrency=self.concurrency_spin.value(),
            retries=self.retries_spin.value(),
            csv_path=self.csv_edit.text().strip(),
            base_dir=str(Path(self.csv_edit.text()).parent.parent),
            append_csv=self.append_cb.isChecked(),
        )

        def _worker():
            def log_cb(msg):
                _signals.log.emit(msg)
            try:
                results = asyncio.run(run_grade_only(cfg, log_cb=log_cb))
                _signals.finished.emit(results)
            except Exception as e:
                _signals.log.emit(f"FATAL ERROR: {e}")
                _signals.finished.emit([])

        threading.Thread(target=_worker, daemon=True).start()

    def _on_finished(self, results):
        self._running = False
        self.run_btn.setEnabled(True)
        self.run_btn.setText("▶  Run Benchmark")
        self.grade_btn.setEnabled(True)
        self.grade_btn.setText("▶  Grade Transcripts")

        # Populate results table
        self.results_table.setRowCount(len(results))
        for i, r in enumerate(results):
            name = r.model_config.display_name if r.model_config else "?"
            conv_name = r.conversation_name or "?"

            self.results_table.setItem(i, 0, QTableWidgetItem(name))
            self.results_table.setItem(i, 1, QTableWidgetItem(conv_name))

            if r.success and r.grade and r.grade.success:
                self.results_table.setItem(i, 2, QTableWidgetItem(str(r.grade.overall_score)))
                for j, s in enumerate(r.grade.scores[:NUM_CRITERIA]):
                    self.results_table.setItem(i, 3 + j, QTableWidgetItem(str(s)))
                self.results_table.setItem(i, 3 + NUM_CRITERIA, QTableWidgetItem("✓"))
            else:
                self.results_table.setItem(i, 2, QTableWidgetItem("—"))
                self.results_table.setItem(i, 3 + NUM_CRITERIA, QTableWidgetItem("✗"))
                self.results_table.setItem(i, 3 + NUM_CRITERIA + 1, QTableWidgetItem(
                    r.error_message[:100] if r.error_message else ""
                ))


# ── Launch ────────────────────────────────────────────────────────────

def gui_main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
