# llama.py
import sys
import os
import re
import time
import json
import markdown
import shutil
import inspect
from collections import OrderedDict
from datetime import datetime

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QApplication,
    QPushButton, QTextEdit, QLineEdit, QLabel, QComboBox, QSplitter,
    QMessageBox, QListWidget, QFileDialog,
    QListWidgetItem, QProgressBar, QScrollArea, QToolButton,
    QSizePolicy, QCheckBox, QGroupBox
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QIcon

from llama_cpp import Llama
from config import config as MODEL_CONFIG

from rag import HybridRAG

# --- OpenAI SDK (ChatGPT) ---
from openai import OpenAI


# -------------------- Your proven budget (Local Llama) --------------------
MAX_CONTEXT_TOKENS = 3500
MAX_RESPONSE_TOKENS = 2500
RESERVED_TOKENS = 1000  # headroom


PRE_PROMPT = """You are a helpful, accurate assistant.

CRITICAL RULES WHEN CONTEXT CONTAINS EVIDENCE/SOURCES:
- You MUST answer using ONLY the provided SOURCES / EVIDENCE.
- You MUST cite like [1], [2] for any factual claim.
- If the answer is not explicitly present, say you cannot find it in the provided documents. Do NOT guess.

BEHAVIOR:
- Answer ONLY what the user asked. Do not add unrelated extra items.
"""

# Used only for multi-pass extraction (generic, not domain-specific)
EXTRACT_PROMPT = """You are an information extraction engine.

You will receive:
- the user's QUESTION
- SOURCES: numbered blocks like [12] filename p.X

TASK:
- Extract ONLY information that directly answers the QUESTION from the SOURCES.
- Do NOT invent or infer beyond the SOURCES.
- Keep answers concise and relevant to the QUESTION.
- Return JSON ONLY in this exact schema:

{
  "items": [
    {"answer": "string", "cite": [12, 15]}
  ]
}

Rules for JSON:
- "cite" must contain the source ids you used (numbers in brackets).
- If no answers in this batch, return {"items": []}.
- Do not output any other text besides JSON.
"""

# Used for overview / summarization when no explicit single fact exists
SUMMARY_PROMPT = """You are a document summarization assistant.

You will receive:
- the user's QUESTION
- SOURCES: numbered blocks like [12] filename p.X

TASK:
- Answer the QUESTION by summarizing ONLY what is supported by the SOURCES.
- Do NOT invent.
- Keep it concise and practical.
- You MUST cite sources like [12] for any claim (even in summaries).
"""

# Used for final synthesis (merge sparse+dense extracted results)
SYNTH_PROMPT = """You are a careful QA assistant.

You will receive:
- the user's QUESTION
- CANDIDATE_EXTRACTS: bullet items already extracted from SOURCES with citations
- SOURCES: numbered blocks like [12] filename p.X

TASK:
- Write the FINAL answer to the QUESTION using ONLY the SOURCES.
- You MAY use the CANDIDATE_EXTRACTS to help, but verify against SOURCES.
- You MUST cite like [12] for any factual claim.
- If the answer is not supported by SOURCES, say you cannot find it in the provided documents.
- Keep the answer focused: answer ONLY what the user asked.
"""

# ChatGPT system prompt (agentic: decide docs/web/own knowledge)
CHATGPT_SYSTEM_PROMPT = """You are a company assistant (“Company ChatGPT”).

You can use:
1) Internal company documents if provided in the conversation (DOCUMENTS block or RAG SOURCES).
2) Web search tool when enabled by the user (WEB SEARCH is ON) for external/up-to-date info.
3) Your intrinsic knowledge when documents are not relevant and web search is OFF.

Rules:
- If the user asks about company-specific info, prefer documents/RAG SOURCES.
- If the user asks for up-to-date/external facts (prices, news, “today”, current events), use web search when it is ON.
- If uncertain which source to use, ask a clarifying question.
- Follow safety: refuse harmful/illegal requests; otherwise be helpful.
"""

SETTINGS_FILE = "chatgpt_settings.json"
RAG_HISTORY_FILE = "rag_history.json"


def _filter_kwargs_for_callable(fn, kwargs: dict) -> dict:
    sig = inspect.signature(fn)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in (kwargs or {}).items() if k in allowed}


def _abs_path_here(*parts) -> str:
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, *parts)


class BuildRAGWorker(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(bool, str)

    def __init__(self, rag: HybridRAG, doc_paths: list):
        super().__init__()
        self.rag = rag
        self.doc_paths = doc_paths

    def run(self):
        try:
            def cb(pct, msg):
                self.progress.emit(int(pct), msg)

            self.rag.create(
                doc_paths=self.doc_paths,
                progress_cb=cb,
                record_max_chars=1400,
                normalize_embeddings=True,
            )
            self.finished.emit(True, "RAG created successfully.")
        except Exception as e:
            self.finished.emit(False, f"Failed to create RAG: {str(e)}")


class MessageItem(QWidget):
    def __init__(self, role: str, text: str, copy_icon: QIcon, check_icon: QIcon, on_copy_callback, parent=None):
        super().__init__(parent)
        self.role = role
        self._text = text
        self.copy_icon = copy_icon
        self.check_icon = check_icon
        self.on_copy_callback = on_copy_callback

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 4)
        root.setSpacing(2)

        self.label = QLabel()
        self.label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.RichText)
        self.label.setContentsMargins(0, 0, 0, 0)

        if self.role == "user":
            self.label.setAlignment(Qt.AlignRight | Qt.AlignTop)
            # user text in visible light-blue
            self.label.setStyleSheet("QLabel { margin: 0px; padding: 0px; color: #6bb6ff; }")
        else:
            self.label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            self.label.setStyleSheet("QLabel { margin: 0px; padding: 0px; }")

        root.addWidget(self.label)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(0)

        self.copy_btn = QToolButton()
        self.copy_btn.setCursor(Qt.PointingHandCursor)
        self.copy_btn.setAutoRaise(True)

        if not self.copy_icon.isNull():
            self.copy_btn.setIcon(self.copy_icon)
        else:
            self.copy_btn.setText("Copy")

        self.copy_btn.clicked.connect(self._on_copy_clicked)

        # copy/check alignment:
        # - user messages: right
        # - assistant messages: left
        if self.role == "assistant":
            bottom.addWidget(self.copy_btn)
            bottom.addStretch(1)
        else:
            bottom.addStretch(1)
            bottom.addWidget(self.copy_btn)

        root.addLayout(bottom)

        self.set_text(text)

    def set_text(self, text: str):
        self._text = text
        html = markdown.markdown(text)

        html = f"""
        <div style="margin:0; padding:0;">
            <style>
                p {{ margin: 0 0 8px 0; }}
                ul, ol {{ margin: 6px 0 6px 18px; padding: 0; }}
                li {{ margin: 2px 0; }}
                code {{ white-space: pre-wrap; }}
                pre {{ white-space: pre-wrap; }}
            </style>
            {html}
        </div>
        """
        self.label.setText(html)
        self.label.adjustSize()
        self.adjustSize()

    def _on_copy_clicked(self):
        if callable(self.on_copy_callback):
            self.on_copy_callback(self._text)

        if not self.check_icon.isNull():
            self.copy_btn.setIcon(self.check_icon)
            QTimer.singleShot(1200, self._restore_copy_icon)
        else:
            self.copy_btn.setText("✔")
            QTimer.singleShot(1200, self._restore_copy_icon)

    def _restore_copy_icon(self):
        if not self.copy_icon.isNull():
            self.copy_btn.setIcon(self.copy_icon)
            self.copy_btn.setText("")
        else:
            self.copy_btn.setText("Copy")


class ChatbotWindow(QMainWindow):
    TOKEN_OVERHEAD_PER_MESSAGE = 12
    TOKEN_OVERHEAD_FINAL = 24

    def __init__(self):
        super().__init__()

        self.setWindowTitle(f"LocalChat powered by {MODEL_CONFIG.get('name', 'Llama')}")
        self.setGeometry(100, 100, 1500, 900)

        # conversation memory (shared UI)
        self.chat_history = []
        self.prompts = {"default": "", "alternative": ""}
        self.current_prompt = "default"

        # docs
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)
        self.selected_documents = []

        # ChatGPT docs buffer (filled ONLY when user toggles "Read Selected" ON)
        self.chatgpt_docs_context = ""
        self.chatgpt_docs_loaded_at = 0.0
        self.chatgpt_docs_fingerprint = ""

        # icons
        self.copy_icon_path = _abs_path_here("icons", "copy.svg")
        self.check_icon_path = _abs_path_here("icons", "check.svg")
        self.copy_icon = QIcon(self.copy_icon_path) if os.path.exists(self.copy_icon_path) else QIcon()
        self.check_icon = QIcon(self.check_icon_path) if os.path.exists(self.check_icon_path) else QIcon()

        # Layout base
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)

        self.splitter = QSplitter(Qt.Horizontal)
        self.main_layout.addWidget(self.splitter)

        self.chat_widget = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_widget)
        self.splitter.addWidget(self.chat_widget)

        self.sidebar = QWidget()
        self.sidebar_layout = QVBoxLayout(self.sidebar)
        self.splitter.addWidget(self.sidebar)

        self.splitter.setSizes([800, 450])

        # ---- RAG safe init (unchanged) ----
        self.rag = HybridRAG(project_dir=os.path.dirname(os.path.abspath(__file__)))
        self.rag_loaded = False
        self.rag_worker = None

        if self.rag.has_index():
            try:
                self.rag_loaded = self.rag.load()
            except Exception:
                self.rag_loaded = False

        # ---- LLM init (Local Llama unchanged) ----
        self.load_llm()

        # ---- OpenAI client (lazy) ----
        self.openai_client = None
        self.openai_api_key = ""
        self.openai_base_url = ""  # optional
        self.openai_model = "gpt-4.1-mini"
        self.openai_web_search_enabled = False

        # UI
        self.setup_chat_area()
        self.setup_input_area()
        self.setup_sidebar()
        self.load_prompts()
        self.load_chatgpt_settings()
        self.refresh_document_list()
        self._load_rag_history_into_ui()

        self.assistant_response_buffer = ""
        self.current_assistant_item = None

        self._update_rag_buttons_state()
        self._update_chatgpt_controls_state()

        if self.rag.has_index() and not self.rag_loaded:
            QTimer.singleShot(0, lambda: self.statusBar().showMessage(
                "Old/invalid RAG detected. Please click 'Delete RAG' then 'Create RAG' again.", 8000
            ))

    # ---------------- Token helpers (Local Llama tokenizer) ----------------

    def _llama_tokenize(self, text: str):
        tok_fn = getattr(self.llm, "tokenize", None)
        if tok_fn is None:
            return None
        b = (text or "").encode("utf-8", errors="ignore")

        try:
            sig = inspect.signature(tok_fn)
            kwargs = {}
            if "add_bos" in sig.parameters:
                kwargs["add_bos"] = False
            if "special" in sig.parameters:
                kwargs["special"] = True
            return tok_fn(b, **kwargs)
        except Exception:
            try:
                return tok_fn(b)
            except Exception:
                return None

    def _count_tokens_text(self, text: str) -> int:
        toks = self._llama_tokenize(text)
        if toks is None:
            return int((len(text or "") / 3.0) + 40)
        try:
            return int(len(toks))
        except Exception:
            return int((len(text or "") / 3.0) + 40)

    def count_tokens(self, messages) -> int:
        total = self.TOKEN_OVERHEAD_FINAL
        for m in messages or []:
            total += self._count_tokens_text(m.get("content", "") or "")
            total += self.TOKEN_OVERHEAD_PER_MESSAGE
        return int(total)

    def _budget_tokens(self) -> int:
        return int(MAX_CONTEXT_TOKENS - RESERVED_TOKENS)

    def _truncate_text_to_token_limit(self, text: str, token_limit: int):
        token_limit = int(max(64, token_limit))
        original_tokens = self._count_tokens_text(text)
        if original_tokens <= token_limit:
            return text, False, original_tokens, original_tokens

        ratio = token_limit / max(1, original_tokens)
        new_len = max(1, int(len(text) * ratio))
        candidate = text[:new_len]

        for _ in range(40):
            cand_tokens = self._count_tokens_text(candidate)
            if cand_tokens <= token_limit:
                candidate = candidate.rstrip() + "\n...(TRUNCATED)"
                return candidate, True, original_tokens, self._count_tokens_text(candidate)
            new_len = max(1, int(new_len * 0.90))
            candidate = text[:new_len]

        candidate = text[: max(1, int(len(text) * 0.25))].rstrip() + "\n...(TRUNCATED)"
        return candidate, True, original_tokens, self._count_tokens_text(candidate)

    # ---------------- UI ----------------

    def setup_chat_area(self):
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)

        self.chat_container = QWidget()
        self.chat_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        self.chat_messages_layout = QVBoxLayout(self.chat_container)
        self.chat_messages_layout.setAlignment(Qt.AlignTop)
        self.chat_messages_layout.setContentsMargins(6, 6, 6, 6)
        self.chat_messages_layout.setSpacing(6)

        self.chat_scroll.setWidget(self.chat_container)
        self.chat_layout.addWidget(self.chat_scroll)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        self.chat_layout.addWidget(self.progress_bar)

    def setup_input_area(self):
        input_layout = QHBoxLayout()

        self.input_field = QLineEdit()
        self.input_field.returnPressed.connect(self.send_message)
        input_layout.addWidget(self.input_field)

        # Web Search moved here (next to input). Hidden on Local Llama.
        self.web_search_checkbox = QCheckBox("Web Search")
        self.web_search_checkbox.stateChanged.connect(self._on_web_search_toggled)
        input_layout.addWidget(self.web_search_checkbox)

        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send_message)
        input_layout.addWidget(self.send_button)

        self.chat_layout.addLayout(input_layout)

        self.input_warning = QLabel("")
        self.input_warning.setWordWrap(True)
        self.input_warning.setVisible(False)
        self.input_warning.setStyleSheet("QLabel { color: #d18b00; margin-top: 4px; }")
        self.chat_layout.addWidget(self.input_warning)

    def setup_sidebar(self):
        # ---------------- DOCUMENTS ----------------
        docs_group = QGroupBox("DOCUMENTS")
        docs_layout = QVBoxLayout(docs_group)

        self.document_list = QListWidget()
        self.document_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.document_list.itemSelectionChanged.connect(self.update_selected_documents)
        docs_layout.addWidget(self.document_list)

        doc_buttons_layout = QHBoxLayout()

        self.upload_button = QPushButton("Upload Documents")
        self.upload_button.clicked.connect(self.upload_document)
        doc_buttons_layout.addWidget(self.upload_button)

        self.delete_button = QPushButton("Delete Selected")
        self.delete_button.clicked.connect(self.delete_selected_documents)
        doc_buttons_layout.addWidget(self.delete_button)

        docs_layout.addLayout(doc_buttons_layout)

        # Read Selected (checkable ON/OFF) - ChatGPT only
        self.read_selected_toggle = QPushButton("Read Selected")
        self.read_selected_toggle.setCheckable(True)
        self.read_selected_toggle.setChecked(False)
        self.read_selected_toggle.clicked.connect(self._on_read_selected_toggled)
        docs_layout.addWidget(self.read_selected_toggle)

        self.sidebar_layout.addWidget(docs_group)

        # ---------------- RAG ----------------
        rag_group = QGroupBox("RAG")
        rag_layout = QVBoxLayout(rag_group)

        rag_buttons_layout = QHBoxLayout()

        self.create_rag_button = QPushButton("Create RAG")
        self.create_rag_button.clicked.connect(self.create_rag_from_selected)
        rag_buttons_layout.addWidget(self.create_rag_button)

        self.delete_rag_button = QPushButton("Delete RAG")
        self.delete_rag_button.clicked.connect(self.delete_rag)
        rag_buttons_layout.addWidget(self.delete_rag_button)

        rag_layout.addLayout(rag_buttons_layout)

        self.use_rag_button = QPushButton("Use RAG")
        self.use_rag_button.setCheckable(True)
        self.use_rag_button.setChecked(False)
        rag_layout.addWidget(self.use_rag_button)

        rag_layout.addWidget(QLabel("<b>RAG History (by date)</b>"))
        self.rag_history_list = QListWidget()
        rag_layout.addWidget(self.rag_history_list)

        self.sidebar_layout.addWidget(rag_group)

        # ---------------- ENGINE ----------------
        engine_group = QGroupBox("ENGINE")
        engine_layout = QVBoxLayout(engine_group)

        self.engine_selector = QComboBox()
        self.engine_selector.addItems(["Local Llama", "ChatGPT (API)"])
        self.engine_selector.currentIndexChanged.connect(self._on_engine_changed)
        engine_layout.addWidget(self.engine_selector)

        self.sidebar_layout.addWidget(engine_group)

        # ---------------- ChatGPT API Key ----------------
        key_group = QGroupBox("ChatGPT API Key")
        key_layout = QVBoxLayout(key_group)

        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText("Paste your API key here (saved locally)")
        key_layout.addWidget(self.api_key_input)

        key_btns = QHBoxLayout()
        self.save_key_button = QPushButton("Save Key")
        self.save_key_button.clicked.connect(self.save_chatgpt_settings)
        key_btns.addWidget(self.save_key_button)

        self.clear_key_button = QPushButton("Clear Key")
        self.clear_key_button.clicked.connect(self.clear_chatgpt_key)
        key_btns.addWidget(self.clear_key_button)
        key_layout.addLayout(key_btns)

        self.sidebar_layout.addWidget(key_group)

        # ---------------- PROMPT ----------------
        prompt_group = QGroupBox("PROMPT")
        prompt_layout = QVBoxLayout(prompt_group)

        self.prompt_selector = QComboBox()
        self.prompt_selector.addItems(["System Prompt", "RAG Prompt"])
        self.prompt_selector.currentIndexChanged.connect(self.change_prompt)
        prompt_layout.addWidget(self.prompt_selector)

        self.prompt_text = QTextEdit()
        self.prompt_text.textChanged.connect(self.update_prompt)
        prompt_layout.addWidget(self.prompt_text)

        self.restore_prompt_button = QPushButton("Restore Prompt")
        self.restore_prompt_button.clicked.connect(self.restore_prompt)
        prompt_layout.addWidget(self.restore_prompt_button)

        self.clear_button = QPushButton("Clear Conversation")
        self.clear_button.clicked.connect(self.clear_conversation)
        prompt_layout.addWidget(self.clear_button)

        self.sidebar_layout.addWidget(prompt_group)

        self.sidebar_layout.addStretch(1)

    def _scroll_to_bottom(self):
        sb = self.chat_scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _add_message_item(self, role: str, text: str) -> MessageItem:
        item = MessageItem(
            role=role,
            text=text,
            copy_icon=self.copy_icon,
            check_icon=self.check_icon,
            on_copy_callback=self.copy_text_to_clipboard,
            parent=self.chat_container
        )
        self.chat_messages_layout.addWidget(item, 0)
        QTimer.singleShot(0, self._scroll_to_bottom)
        return item

    def copy_text_to_clipboard(self, text: str):
        QApplication.clipboard().setText(text)
        self.statusBar().showMessage("Message copied to clipboard", 1200)

    # ---------------- Documents ----------------

    def upload_document(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Upload Document", "",
            "Documenti (*.txt *.pdf);;File di testo (*.txt);;File PDF (*.pdf);;Tutti i file (*)"
        )
        if not file_paths:
            return

        for file_path in file_paths:
            file_name = os.path.basename(file_path)
            destination_path = os.path.join(self.data_dir, file_name)
            try:
                shutil.copy2(file_path, destination_path)
                self.statusBar().showMessage(f"Document uploaded: {file_name}", 3000)
                self.refresh_document_list()
                self._invalidate_chatgpt_docs_context()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to upload document: {str(e)}")

    def refresh_document_list(self):
        self.document_list.clear()
        if os.path.exists(self.data_dir):
            for file_name in os.listdir(self.data_dir):
                if file_name.lower().endswith(('.txt', '.pdf')):
                    item = QListWidgetItem(file_name)
                    item.setText(f"📄 {file_name}" if file_name.lower().endswith('.pdf') else f"📝 {file_name}")
                    self.document_list.addItem(item)

    def update_selected_documents(self):
        self.selected_documents = [
            item.text().split(" ", 1)[-1]
            for item in self.document_list.selectedItems()
        ]
        status = (
            "Selected documents: " + ", ".join(self.selected_documents)
            if self.selected_documents else "No documents selected"
        )
        self.statusBar().showMessage(status, 3000)

        # If Read Selected is ON, re-read (only on ChatGPT)
        if self.read_selected_toggle.isChecked() and self._using_chatgpt():
            self.chatgpt_read_selected_documents()

    def delete_selected_documents(self):
        items = self.document_list.selectedItems()
        if not items:
            return

        reply = QMessageBox.question(
            self, 'Confirm Deletion',
            f"Are you sure you want to delete {len(items)} selected document(s)?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        for item in items:
            file_name = item.text().split(" ", 1)[-1]
            file_path = os.path.join(self.data_dir, file_name)
            try:
                os.remove(file_path)
            except Exception as e:
                QMessageBox.warning(self, "Warning", f"Failed to delete {file_name}: {str(e)}")

        self.refresh_document_list()
        self._invalidate_chatgpt_docs_context()

    # ---------------- RAG Actions ----------------

    def _update_rag_buttons_state(self):
        has = self.rag.has_index()
        self.delete_rag_button.setEnabled(has)
        self.use_rag_button.setEnabled(has and self.rag_loaded)
        if not (has and self.rag_loaded):
            self.use_rag_button.setChecked(False)

    def create_rag_from_selected(self):
        if not self.selected_documents:
            QMessageBox.information(self, "RAG", "Select one or more documents first.")
            return

        doc_paths = [os.path.join(self.data_dir, fn) for fn in self.selected_documents]
        missing = [p for p in doc_paths if not os.path.exists(p)]
        if missing:
            QMessageBox.warning(self, "RAG", "Missing files:\n" + "\n".join(missing))
            return

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Creating RAG...")

        self.create_rag_button.setEnabled(False)
        self.delete_rag_button.setEnabled(False)
        self.use_rag_button.setEnabled(False)

        self.rag_worker = BuildRAGWorker(self.rag, doc_paths)
        self.rag_worker.progress.connect(self._on_rag_progress)
        self.rag_worker.finished.connect(self._on_rag_finished)
        self.rag_worker.start()

    def _on_rag_progress(self, pct: int, msg: str):
        self.progress_bar.setValue(pct)
        self.progress_bar.setFormat(msg)

    def _on_rag_finished(self, ok: bool, msg: str):
        self.progress_bar.setVisible(False)
        self.create_rag_button.setEnabled(True)

        if ok:
            try:
                self.rag_loaded = self.rag.load()
                self.statusBar().showMessage(msg, 4000)
                # log into history
                self._append_rag_history_entry(self.selected_documents)
                self._load_rag_history_into_ui()
            except Exception as e:
                self.rag_loaded = False
                QMessageBox.warning(self, "RAG", f"RAG created but failed to load: {str(e)}")
        else:
            self.rag_loaded = False
            QMessageBox.critical(self, "RAG", msg)

        self._update_rag_buttons_state()

    def delete_rag(self):
        reply = QMessageBox.question(
            self, "Delete RAG",
            "Are you sure you want to delete the current RAG index?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        try:
            self.rag.delete_index()
            self.rag_loaded = False
            self.statusBar().showMessage("RAG deleted.", 3000)
        except Exception as e:
            QMessageBox.warning(self, "RAG", f"Failed to delete RAG: {str(e)}")

        self._update_rag_buttons_state()

    # ---------------- Model (Local Llama unchanged) ----------------

    def load_llm(self):
        print("Loading model from config.py")
        model_path = "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"

        if not os.path.exists(model_path):
            QMessageBox.critical(
                self, "Error",
                f"Model not found at {model_path}\n\nPlease download Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf and place it in the models/ directory."
            )
            sys.exit(1)

        load_params = MODEL_CONFIG.get("load_params", {})
        safe_load_params = _filter_kwargs_for_callable(Llama.__init__, load_params)
        self.llm = Llama(model_path=model_path, **safe_load_params)
        print("Model Loaded:", MODEL_CONFIG.get("name", "Llama"))

    def load_prompts(self):
        # System Prompt: generic but effective (requested)
        system_prompt = """You are a helpful, accurate assistant.

Follow these rules:
- Be concise, but do not omit key steps when the user asks for procedures.
- If the user asks for code, produce runnable code and keep it consistent with the existing project style.
- If you are not sure, ask a short clarifying question.
"""
        # RAG Prompt: keep same prompt (your previous behavior)
        rag_prompt = PRE_PROMPT

        self.prompts["default"] = system_prompt
        self.prompts["alternative"] = rag_prompt
        self.original_prompts = self.prompts.copy()
        self.prompt_text.setText(self.prompts[self.current_prompt])

    # ---------------- ChatGPT settings (UI-saved) ----------------

    def load_chatgpt_settings(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), SETTINGS_FILE)
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f) or {}
            self.openai_api_key = (data.get("api_key") or "").strip()
            self.openai_model = (data.get("model") or self.openai_model).strip()
            self.openai_base_url = (data.get("base_url") or "").strip()
            if self.openai_api_key:
                self.api_key_input.setText(self.openai_api_key)
        except Exception:
            return

    def save_chatgpt_settings(self):
        key = (self.api_key_input.text() or "").strip()
        if not key:
            QMessageBox.warning(self, "ChatGPT", "API key is empty.")
            return

        base_url = ""
        if key.startswith("sk-or-"):
            base_url = "https://openrouter.ai/api/v1"
            self.statusBar().showMessage("Detected OpenRouter key (sk-or-*). Using OpenRouter base_url.", 5000)

        self.openai_api_key = key
        self.openai_base_url = base_url

        data = {
            "api_key": self.openai_api_key,
            "model": self.openai_model,
            "base_url": self.openai_base_url,
            "saved_at": time.time(),
        }
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), SETTINGS_FILE)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            QMessageBox.warning(self, "ChatGPT", f"Failed to save settings: {e}")
            return

        self.openai_client = None
        self.statusBar().showMessage("ChatGPT settings saved.", 2500)
        self._update_chatgpt_controls_state()

    def clear_chatgpt_key(self):
        self.api_key_input.setText("")
        self.openai_api_key = ""
        self.openai_base_url = ""
        self.openai_client = None
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), SETTINGS_FILE)
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
        self.statusBar().showMessage("ChatGPT key cleared.", 2000)
        self._update_chatgpt_controls_state()

    def _get_openai_client(self) -> OpenAI:
        if self.openai_client is not None:
            return self.openai_client
        if not self.openai_api_key:
            raise RuntimeError("Missing API key. Paste it in UI and click Save Key.")

        if self.openai_base_url:
            self.openai_client = OpenAI(api_key=self.openai_api_key, base_url=self.openai_base_url)
        else:
            self.openai_client = OpenAI(api_key=self.openai_api_key)
        return self.openai_client

    def _on_web_search_toggled(self, state: int):
        self.openai_web_search_enabled = bool(state == Qt.Checked)

    def _invalidate_chatgpt_docs_context(self):
        self.chatgpt_docs_context = ""
        self.chatgpt_docs_loaded_at = 0.0
        self.chatgpt_docs_fingerprint = ""

    # ---------------- Read Selected (toggle) ----------------

    def _on_read_selected_toggled(self):
        if not self._using_chatgpt():
            # in local llama this shouldn't happen because disabled, but safe guard
            self.read_selected_toggle.setChecked(False)
            return

        if self.read_selected_toggle.isChecked():
            self.chatgpt_read_selected_documents()
        else:
            self._invalidate_chatgpt_docs_context()
            self.statusBar().showMessage("Read Selected: OFF (documents unloaded).", 2500)

    def chatgpt_read_selected_documents(self):
        """
        Reads ONLY selected documents into a single big context string,
        but ONLY when toggle is ON (to avoid wasting tokens).
        """
        if not self.selected_documents:
            QMessageBox.information(self, "Read Selected", "Select one or more documents first.")
            self.read_selected_toggle.setChecked(False)
            return

        # fingerprint only for selected docs
        files = []
        for fn in sorted(self.selected_documents):
            p = os.path.join(self.data_dir, fn)
            if not os.path.exists(p):
                continue
            try:
                files.append((fn, os.path.getmtime(p), os.path.getsize(p)))
            except Exception:
                files.append((fn, 0, 0))
        fingerprint = json.dumps(files)

        if not files:
            QMessageBox.information(self, "Read Selected", "Selected documents not found in /data.")
            self.read_selected_toggle.setChecked(False)
            return

        if self.chatgpt_docs_fingerprint == fingerprint and self.chatgpt_docs_context:
            self.statusBar().showMessage("Read Selected: already loaded (no changes).", 2500)
            return

        from pypdf import PdfReader

        parts = []
        total_chars = 0
        hard_char_cap = 300_000

        for fn, _, _ in files:
            path = os.path.join(self.data_dir, fn)
            ext = os.path.splitext(fn)[1].lower()

            try:
                if ext == ".txt":
                    txt = ""
                    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
                        try:
                            with open(path, "r", encoding=enc, errors="ignore") as f:
                                txt = f.read()
                            break
                        except Exception:
                            continue
                    txt = (txt or "").strip()
                    block = f"### {fn}\n\n{txt}\n"
                else:
                    reader = PdfReader(path)
                    pages = []
                    for i, page in enumerate(reader.pages, start=1):
                        try:
                            t = page.extract_text() or ""
                        except Exception:
                            t = ""
                        t = (t or "").strip()
                        if t:
                            pages.append(f"#### {fn} - page {i}\n{t}\n")
                    block = "\n".join(pages) if pages else f"### {fn}\n\n(empty pdf text)\n"

                if total_chars + len(block) > hard_char_cap:
                    remaining = max(0, hard_char_cap - total_chars - 200)
                    if remaining > 0:
                        block = block[:remaining] + "\n...(DOCUMENTS TRUNCATED)\n"
                        parts.append(block)
                    break

                parts.append(block)
                total_chars += len(block)

            except Exception as e:
                parts.append(f"### {fn}\n\n(FAILED TO READ: {e})\n")

        self.chatgpt_docs_context = (
            "DOCUMENTS (selected internal documents; cite facts from here when relevant):\n\n"
            + "\n\n---\n\n".join(parts)
        )
        self.chatgpt_docs_loaded_at = time.time()
        self.chatgpt_docs_fingerprint = fingerprint

        self.statusBar().showMessage(f"Read Selected: loaded {len(files)} file(s) ({total_chars} chars).", 5000)

    # ---------------- Engine selection ----------------

    def _on_engine_changed(self, idx: int):
        # if switching away from ChatGPT, force turn off Read Selected
        if not self._using_chatgpt():
            self.read_selected_toggle.setChecked(False)
            self._invalidate_chatgpt_docs_context()
        self._update_chatgpt_controls_state()

    def _using_chatgpt(self) -> bool:
        return self.engine_selector.currentIndex() == 1

    def _update_chatgpt_controls_state(self):
        chatgpt = self._using_chatgpt()

        self.api_key_input.setEnabled(chatgpt)
        self.save_key_button.setEnabled(chatgpt)
        self.clear_key_button.setEnabled(chatgpt)

        # Read Selected: enabled ONLY on ChatGPT
        self.read_selected_toggle.setEnabled(chatgpt)

        # Web Search: visible only on ChatGPT (and it sits next to input)
        # (setVisible/hide is the canonical Qt way) :contentReference[oaicite:1]{index=1}
        self.web_search_checkbox.setVisible(chatgpt)
        if not chatgpt:
            self.web_search_checkbox.setChecked(False)
            self.openai_web_search_enabled = False

    # ---------------- Chat core helpers (Local Llama recycling) ----------------

    def _build_messages(self, prompt: str, rag_msg: dict | None):
        if rag_msg and len(self.chat_history) >= 1:
            return (
                [{"role": "system", "content": prompt}]
                + self.chat_history[:-1]
                + [rag_msg]
                + [self.chat_history[-1]]
            )
        return [{"role": "system", "content": prompt}] + self.chat_history

    def _recycle_until_fit(self, prompt: str, rag_msg: dict | None):
        budget = self._budget_tokens()
        messages = self._build_messages(prompt, rag_msg)
        while self.count_tokens(messages) > budget:
            if len(self.chat_history) > 1:
                self.chat_history.pop(0)
                messages = self._build_messages(prompt, rag_msg)
            else:
                break
        return messages

    # ---------------- Multi-pass helpers (Local Llama RAG) ----------------
    # (UNCHANGED from your code: kept fully)
    def _build_sources_block_global(self, chunks, ids, max_chars: int = 9000) -> str:
        parts = []
        used = 0
        for gid, c in zip(ids, chunks):
            header = f"[{gid}] {c.doc_name} p.{c.page}\n"
            body = (c.text or "").strip()
            block = header + body

            if used + len(block) > max_chars:
                remaining = max(0, max_chars - used - len(header) - 30)
                body = body[:remaining].rstrip() + "\n...(truncated)"
                block = header + body

            parts.append(block)
            used += len(block)
            if used >= max_chars:
                break

        return "SOURCES:\n\n" + "\n\n---\n\n".join(parts)

    def _safe_json_from_text(self, s: str) -> dict:
        s = (s or "").strip()
        try:
            return json.loads(s)
        except Exception:
            i = s.find("{")
            j = s.rfind("}")
            if i != -1 and j != -1 and j > i:
                try:
                    return json.loads(s[i:j+1])
                except Exception:
                    return {}
        return {}

    def _normalize_key(self, answer: str) -> str:
        a = (answer or "").strip().lower()
        a = re.sub(r"\s+", " ", a)
        a = re.sub(r"[^\w\s\-]+", "", a)
        return a

    def _llm_extract_batch_items(self, question: str, sources_block: str, max_tokens: int):
        inference_params = MODEL_CONFIG.get("inference_params", {})
        safe_inference_params = _filter_kwargs_for_callable(self.llm.create_chat_completion, inference_params)
        if "temperature" not in safe_inference_params:
            safe_inference_params["temperature"] = 0.0

        messages = [
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "system", "content": sources_block},
            {"role": "user", "content": question},
        ]

        budget = self._budget_tokens()
        prompt_tokens = self.count_tokens(messages)
        room = max(64, budget - prompt_tokens - 32)
        max_tokens = max(64, min(int(max_tokens), int(room)))

        resp = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            stream=False,
            **safe_inference_params
        )
        text = ""
        try:
            text = resp["choices"][0]["message"]["content"] or ""
        except Exception:
            try:
                text = resp["choices"][0]["text"] or ""
            except Exception:
                text = ""

        data = self._safe_json_from_text(text)
        items = data.get("items", []) if isinstance(data, dict) else []
        out = []
        for it in items:
            if not isinstance(it, dict):
                continue
            ans = (it.get("answer") or "").strip()
            cite = it.get("cite", [])
            if not ans:
                continue
            if not isinstance(cite, list):
                cite = []
            cite_clean = []
            for x in cite:
                try:
                    xi = int(x)
                    cite_clean.append(xi)
                except Exception:
                    pass
            out.append({"answer": ans, "cite": cite_clean})
        return out

    def _llm_summarize(self, question: str, sources_block: str, max_tokens: int = 900):
        inference_params = MODEL_CONFIG.get("inference_params", {})
        safe_inference_params = _filter_kwargs_for_callable(self.llm.create_chat_completion, inference_params)
        if "temperature" not in safe_inference_params:
            safe_inference_params["temperature"] = 0.2

        messages = [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "system", "content": sources_block},
            {"role": "user", "content": question},
        ]

        budget = self._budget_tokens()
        prompt_tokens = self.count_tokens(messages)
        room = max(128, budget - prompt_tokens - 32)
        max_tokens = max(128, min(int(max_tokens), int(room)))

        for token in self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
            **safe_inference_params
        ):
            token_text = token['choices'][0]['delta'].get('content', '')
            if token_text:
                self.update_chat_area(token_text)

    def _llm_synthesize_final(self, question: str, candidate_extracts_text: str, sources_block: str, max_tokens: int = 900):
        inference_params = MODEL_CONFIG.get("inference_params", {})
        safe_inference_params = _filter_kwargs_for_callable(self.llm.create_chat_completion, inference_params)
        if "temperature" not in safe_inference_params:
            safe_inference_params["temperature"] = 0.0

        messages = [
            {"role": "system", "content": SYNTH_PROMPT},
            {"role": "system", "content": "CANDIDATE_EXTRACTS:\n" + (candidate_extracts_text or "").strip()},
            {"role": "system", "content": sources_block},
            {"role": "user", "content": question},
        ]

        budget = self._budget_tokens()
        prompt_tokens = self.count_tokens(messages)
        room = max(128, budget - prompt_tokens - 32)
        max_tokens = max(128, min(int(max_tokens), int(room)))

        for token in self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
            **safe_inference_params
        ):
            token_text = token['choices'][0]['delta'].get('content', '')
            if token_text:
                self.update_chat_area(token_text)

    def _is_overview_question(self, q: str) -> bool:
        ql = (q or "").lower()
        triggers = [
            "di cosa parla", "di cosa tratta", "riassumi", "sintetizza", "sintesi",
            "che contiene", "cosa contiene", "overview", "summary",
            "si parla di", "argomento", "temi", "in generale"
        ]
        return any(t in ql for t in triggers)

    def _is_listall_question(self, q: str) -> bool:
        ql = (q or "").lower()
        triggers = ["elenca", "lista", "tutti", "tutte", "show all", "list all", "enumerate", "dammi tutti", "mostra tutti"]
        return any(t in ql for t in triggers)

    def _dedupe_chunks(self, chunks):
        out = []
        seen = set()
        for c in chunks or []:
            key = (getattr(c, "doc_name", ""), int(getattr(c, "page", 0)), (getattr(c, "text", "") or "").strip()[:300])
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out

    def _run_extraction_pass(
        self,
        pass_label: str,
        question: str,
        chunks_all: list,
        global_ids: list,
        acc: OrderedDict,
        id_to_chunk: dict,
        initial_batch_size: int = 40,
        max_answer_tokens_per_batch: int = 900,
        max_chars_sources: int = 9000
    ):
        total = len(chunks_all)
        if total <= 0:
            return

        def push(text):
            self.update_chat_area(text)

        push(f"\n\n## {pass_label}\n")
        push(f"- Record: **{total}**\n\n")

        i = 0
        batch_idx = 0

        while i < total:
            batch_idx += 1
            end = min(total, i + initial_batch_size)

            while True:
                subset = chunks_all[i:end]
                ids = global_ids[i:end]
                sources_block = self._build_sources_block_global(subset, ids, max_chars=max_chars_sources)

                test_msgs = [
                    {"role": "system", "content": EXTRACT_PROMPT},
                    {"role": "system", "content": sources_block},
                    {"role": "user", "content": question},
                ]
                if self.count_tokens(test_msgs) <= self._budget_tokens() or (end - i) <= 1:
                    break
                end = i + max(1, (end - i) // 2)

            num_in_batch = end - i
            self.statusBar().showMessage(f"{pass_label} - batch {batch_idx}: scanning {num_in_batch} records...", 1800)
            push(f"**Batch {batch_idx}**: analizzo record {i + 1}–{end}...\n")

            subset = chunks_all[i:end]
            ids = global_ids[i:end]
            sources_block = self._build_sources_block_global(subset, ids, max_chars=max_chars_sources)

            try:
                items = self._llm_extract_batch_items(
                    question=question,
                    sources_block=sources_block,
                    max_tokens=max_answer_tokens_per_batch
                )
            except Exception as e:
                push(f"⚠️ Errore estrazione batch {batch_idx}: {e}\n")
                items = []

            new_count = 0
            for it in items:
                key = self._normalize_key(it["answer"])
                if not key:
                    continue
                cites = set(int(x) for x in (it.get("cite") or []) if isinstance(x, int) or str(x).isdigit())
                if key not in acc:
                    acc[key] = {"answer": it["answer"], "cite": set()}
                    new_count += 1
                acc[key]["cite"].update(cites)

            if new_count == 0:
                push(f"- Nessuna nuova risposta in questo batch.\n\n")
            else:
                push(f"- Nuove risposte trovate: **{new_count}**\n\n")

            i = end
            QApplication.processEvents()

    def _build_candidate_extracts_text(self, acc: OrderedDict) -> str:
        lines = []
        for _, v in acc.items():
            cite_sorted = sorted(list(v["cite"]))
            cite_txt = " ".join([f"[{x}]" for x in cite_sorted]) if cite_sorted else ""
            lines.append(f"- {v['answer']} {cite_txt}".rstrip())
        return "\n".join(lines)

    def _build_used_sources_block(self, id_to_chunk: dict, used_ids: list, max_chars: int = 9000) -> str:
        used_chunks = []
        used_gid = []
        for gid in used_ids:
            c = id_to_chunk.get(gid)
            if c is None:
                continue
            used_chunks.append(c)
            used_gid.append(gid)
        return self._build_sources_block_global(used_chunks, used_gid, max_chars=max_chars)

    def _answer_dualpass_multipass(self, question: str):
        if self.rag.faiss_index is None or self.rag.bm25 is None:
            self.rag_loaded = self.rag.load()

        sparse_pack = self.rag.retrieve(
            question,
            force_exhaustive=True,
            exhaustive_max_records=20000,
            context_dense_k=0,
            context_max_records=0,
            context_bm25_k=0,
        )

        dense_pack = self.rag.retrieve(
            question,
            force_exhaustive=False,
            context_dense_k=500,
            context_max_records=350,
            context_expand_window=1,
            context_bm25_k=0,
            colbert_rerank_top_m=0,
        )

        sparse_chunks = sparse_pack.get("chunks_sparse") or sparse_pack.get("chunks") or []
        dense_chunks = dense_pack.get("chunks_dense") or []

        sparse_chunks = self._dedupe_chunks(sparse_chunks)
        dense_chunks = self._dedupe_chunks(dense_chunks)

        if not sparse_chunks and not dense_chunks:
            return "Non ho trovato corrispondenze nei documenti selezionati."

        sparse_keys = set((c.doc_name, int(c.page), (c.text or "").strip()[:300]) for c in sparse_chunks)
        dense_only = []
        for c in dense_chunks:
            k = (c.doc_name, int(c.page), (c.text or "").strip()[:300])
            if k not in sparse_keys:
                dense_only.append(c)

        id_to_chunk = {}
        sparse_ids = list(range(1, len(sparse_chunks) + 1))
        dense_ids = list(range(len(sparse_chunks) + 1, len(sparse_chunks) + 1 + len(dense_only)))

        for gid, c in zip(sparse_ids, sparse_chunks):
            id_to_chunk[gid] = c
        for gid, c in zip(dense_ids, dense_only):
            id_to_chunk[gid] = c

        self.assistant_response_buffer = ""
        self.current_assistant_item = self._add_message_item("assistant", "")

        def push(text):
            self.update_chat_area(text)

        total_sparse = len(sparse_chunks)
        total_dense = len(dense_only)
        push(f"🔎 RAG (Dual Pass):\n- Sparse records: **{total_sparse}**\n- Dense context records: **{total_dense}**\n")

        acc = OrderedDict()

        if total_sparse > 0:
            self._run_extraction_pass(
                pass_label="PASS 1 — Sparse (keyword/exact)",
                question=question,
                chunks_all=sparse_chunks,
                global_ids=sparse_ids,
                acc=acc,
                id_to_chunk=id_to_chunk,
                initial_batch_size=40,
                max_answer_tokens_per_batch=900,
                max_chars_sources=9000
            )

        if total_dense > 0:
            self._run_extraction_pass(
                pass_label="PASS 2 — Dense Context (semantic/overview)",
                question=question,
                chunks_all=dense_only,
                global_ids=dense_ids,
                acc=acc,
                id_to_chunk=id_to_chunk,
                initial_batch_size=30,
                max_answer_tokens_per_batch=900,
                max_chars_sources=9000
            )

        if self._is_listall_question(question) or len(acc) >= 35:
            push("\n---\n\n### Risultati complessivi\n")
            if not acc:
                push("Non ho trovato risposte nei documenti selezionati.\n")
            else:
                for _, v in acc.items():
                    cite_sorted = sorted(list(v["cite"]))
                    cite_txt = " ".join([f"[{x}]" for x in cite_sorted]) if cite_sorted else ""
                    push(f"- {v['answer']} {cite_txt}\n")

            used_ids = sorted(set().union(*[v["cite"] for v in acc.values()]) if acc else [])
            if used_ids:
                push("\n\n### SOURCES\n")
                for sid in used_ids:
                    c = id_to_chunk.get(sid)
                    if c is None:
                        continue
                    push(f"[{sid}] {c.doc_name} p.{c.page}\n")

            out = self.assistant_response_buffer
            self.current_assistant_item = None
            return out

        if self._is_overview_question(question) or not acc:
            push("\n---\n\n### Risposta (sintesi basata sui documenti)\n\n")

            summary_chunks = dense_only if dense_only else sparse_chunks
            summary_ids = dense_ids if dense_only else sparse_ids

            max_chars = 9000
            for _ in range(6):
                sources_block = self._build_sources_block_global(summary_chunks, summary_ids, max_chars=max_chars)
                test_msgs = [
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "system", "content": sources_block},
                    {"role": "user", "content": question},
                ]
                if self.count_tokens(test_msgs) <= self._budget_tokens():
                    break
                max_chars = int(max(2500, max_chars * 0.75))

            self._llm_summarize(question=question, sources_block=sources_block, max_tokens=900)

            out = self.assistant_response_buffer
            self.current_assistant_item = None
            return out

        push("\n---\n\n### Risposta finale\n\n")

        candidate_extracts_text = self._build_candidate_extracts_text(acc)

        used_ids = sorted(set().union(*[v["cite"] for v in acc.values()]) if acc else [])
        if not used_ids:
            push("Non ho trovato informazioni supportate dai documenti per rispondere.\n")
            out = self.assistant_response_buffer
            self.current_assistant_item = None
            return out

        max_chars = 9000
        for _ in range(6):
            sources_block = self._build_used_sources_block(id_to_chunk, used_ids, max_chars=max_chars)
            test_msgs = [
                {"role": "system", "content": SYNTH_PROMPT},
                {"role": "system", "content": "CANDIDATE_EXTRACTS:\n" + candidate_extracts_text},
                {"role": "system", "content": sources_block},
                {"role": "user", "content": question},
            ]
            if self.count_tokens(test_msgs) <= self._budget_tokens():
                break
            max_chars = int(max(2500, max_chars * 0.75))

        self._llm_synthesize_final(
            question=question,
            candidate_extracts_text=candidate_extracts_text,
            sources_block=sources_block,
            max_tokens=900
        )

        push("\n\n### SOURCES\n")
        for sid in used_ids:
            c = id_to_chunk.get(sid)
            if c is None:
                continue
            push(f"[{sid}] {c.doc_name} p.{c.page}\n")

        out = self.assistant_response_buffer
        self.current_assistant_item = None
        return out

    # ---------------- Chat ----------------

    def send_message(self):
        user_input = self.input_field.text()
        if not user_input.strip():
            return

        # user bubble must appear immediately (already does)
        self._add_message_item("user", user_input)
        self.chat_history.append({"role": "user", "content": user_input})
        self.input_field.clear()

        if self._using_chatgpt():
            self.generate_response_chatgpt()
        else:
            self.generate_response_local_llama()

    def generate_response_local_llama(self):
        prompt = self.get_current_prompt()
        use_rag = self.use_rag_button.isChecked() and self.rag_loaded and self.rag.has_index()

        if use_rag:
            try:
                if self.rag.faiss_index is None or self.rag.bm25 is None:
                    self.rag_loaded = self.rag.load()

                last_user_text = self.chat_history[-1]["content"] if self.chat_history else ""
                out = self._answer_dualpass_multipass(last_user_text)
                self.chat_history.append({"role": "assistant", "content": out})
                return
            except Exception as e:
                print("RAG error:", e)
                self.statusBar().showMessage(f"RAG error: {e}", 4000)

        budget = self._budget_tokens()
        max_user_tokens = max(256, int(budget * 0.60))
        last_user = self.chat_history[-1]["content"]
        truncated_text, was_truncated, orig_toks, new_toks = self._truncate_text_to_token_limit(last_user, max_user_tokens)
        if was_truncated:
            self.chat_history[-1]["content"] = truncated_text
            self.input_warning.setText(
                f"⚠️ Prompt troppo lungo per questo modello in locale: troncato automaticamente "
                f"({orig_toks} → {new_toks} token circa)."
            )
            self.input_warning.setVisible(True)
            QTimer.singleShot(6000, lambda: self.input_warning.setVisible(False))
        else:
            self.input_warning.setVisible(False)

        messages = self._recycle_until_fit(prompt, rag_msg=None)

        self.assistant_response_buffer = ""
        self.current_assistant_item = self._add_message_item("assistant", "")

        inference_params = MODEL_CONFIG.get("inference_params", {})
        safe_inference_params = _filter_kwargs_for_callable(self.llm.create_chat_completion, inference_params)
        if "temperature" not in safe_inference_params:
            safe_inference_params["temperature"] = 0.0

        for token in self.llm.create_chat_completion(
            messages=messages,
            max_tokens=MAX_RESPONSE_TOKENS,
            stream=True,
            **safe_inference_params
        ):
            token_text = token['choices'][0]['delta'].get('content', '')
            if token_text:
                self.update_chat_area(token_text)

        self.chat_history.append({"role": "assistant", "content": self.assistant_response_buffer})
        self.assistant_response_buffer = ""
        self.current_assistant_item = None

    def generate_response_chatgpt(self):
        # Stream like local llama
        self.assistant_response_buffer = ""
        self.current_assistant_item = self._add_message_item("assistant", "")

        try:
            client = self._get_openai_client()
        except Exception as e:
            self.update_chat_area(f"⚠️ OpenAI error: {e}\n")
            self.current_assistant_item = None
            return

        last_user_text = self.chat_history[-1]["content"] if self.chat_history else ""

        # Base system messages
        msgs = [{"role": "system", "content": CHATGPT_SYSTEM_PROMPT}]
        msgs.append({"role": "system", "content": self.get_current_prompt()})

        # Include docs context ONLY if Read Selected is ON and already loaded
        if self.read_selected_toggle.isChecked() and (self.chatgpt_docs_context or "").strip():
            msgs.append({"role": "system", "content": self.chatgpt_docs_context})

        # Optional RAG for ChatGPT: single retrieve and provide SOURCES
        if self.use_rag_button.isChecked() and self.rag_loaded and self.rag.has_index():
            try:
                pack = self.rag.retrieve(
                    last_user_text,
                    force_exhaustive=self.rag.is_exhaustive_query(last_user_text),
                    exhaustive_max_records=20000,
                    context_dense_k=500,
                    context_max_records=350,
                    context_expand_window=1,
                    context_bm25_k=0,
                    colbert_rerank_top_m=0,
                )
                chunks = pack.get("chunks") or []
                if chunks:
                    sources_lines = []
                    for i, c in enumerate(chunks, start=1):
                        header = f"[{i}] {c.doc_name} p.{c.page}\n"
                        body = (c.text or "").strip()
                        sources_lines.append(header + body)

                    rag_block = (
                        "RAG SOURCES (use these for company-specific answers; cite like [1]):\n\n"
                        + "\n\n---\n\n".join(sources_lines)
                    )
                    msgs.append({"role": "system", "content": rag_block})
            except Exception as e:
                self.update_chat_area(f"⚠️ RAG error (ChatGPT path): {e}\n")

        # Conversation turns
        for m in self.chat_history:
            if m.get("role") in ("user", "assistant"):
                msgs.append({"role": m["role"], "content": m.get("content", "")})

        # Helpers to read events across SDK variants
        def _evt_type(ev):
            if isinstance(ev, dict):
                return ev.get("type") or ""
            return getattr(ev, "type", "") or ""

        def _evt_text(ev):
            # common fields: delta/text
            if isinstance(ev, dict):
                return ev.get("delta") or ev.get("text") or ""
            return getattr(ev, "delta", "") or getattr(ev, "text", "") or ""

        def _evt_error(ev):
            if isinstance(ev, dict):
                return ev.get("error")
            return getattr(ev, "error", None)

        # IMPORTANT: never send tools=None (OpenRouter rejects null). Omit tools unless enabled.
        stream_kwargs = {
            "model": self.openai_model,
            "input": msgs,
            "stream": True,
        }
        if self.openai_web_search_enabled:
            stream_kwargs["tools"] = [{"type": "web_search"}]

        try:
            stream = client.responses.create(**stream_kwargs)

            got_any_text = False

            for event in stream:
                et = _evt_type(event)

                # streaming deltas
                if et in ("response.output_text.delta", "response.output_text"):
                    delta = _evt_text(event)
                    if delta:
                        got_any_text = True
                        self.update_chat_area(delta)

                # error event
                elif et == "error":
                    err = _evt_error(event)
                    self.update_chat_area(f"\n⚠️ OpenAI error: {err}\n")

                # ignore other events
                else:
                    pass

            # Fallback: if no deltas were received, do a non-stream request
            if not got_any_text:
                fallback_kwargs = {
                    "model": self.openai_model,
                    "input": msgs,
                }
                if self.openai_web_search_enabled:
                    fallback_kwargs["tools"] = [{"type": "web_search"}]

                resp = client.responses.create(**fallback_kwargs)
                text = getattr(resp, "output_text", "") or ""
                if text:
                    self.update_chat_area(text)
                else:
                    self.update_chat_area("⚠️ OpenAI: empty response.\n")

            # Save assistant message to history
            self.chat_history.append({"role": "assistant", "content": self.assistant_response_buffer})
            self.assistant_response_buffer = ""
            self.current_assistant_item = None
            return

        except Exception as e:
            # Show error and still push what we have (if any)
            self.update_chat_area(f"⚠️ OpenAI error: {e}\n")
            self.chat_history.append({"role": "assistant", "content": self.assistant_response_buffer})
            self.assistant_response_buffer = ""
            self.current_assistant_item = None
            return



    def update_chat_area(self, new_token: str):
        self.assistant_response_buffer += new_token
        if self.current_assistant_item is not None:
            self.current_assistant_item.set_text(self.assistant_response_buffer)
            QTimer.singleShot(0, self._scroll_to_bottom)
        QApplication.processEvents()

    def clear_conversation(self):
        while self.chat_messages_layout.count():
            item = self.chat_messages_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        self.chat_history.clear()
        self.current_assistant_item = None
        self.assistant_response_buffer = ""

    def change_prompt(self, index):
        self.current_prompt = "default" if index == 0 else "alternative"
        self.prompt_text.setText(self.prompts[self.current_prompt])

    def update_prompt(self):
        self.prompts[self.current_prompt] = self.prompt_text.toPlainText()

    def restore_prompt(self):
        self.prompts[self.current_prompt] = self.original_prompts[self.current_prompt]
        self.prompt_text.setText(self.prompts[self.current_prompt])

    def get_current_prompt(self):
        return self.prompts[self.current_prompt]

    # ---------------- RAG history (UI list) ----------------

    def _rag_history_path(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), RAG_HISTORY_FILE)

    def _read_rag_history(self) -> list:
        p = self._rag_history_path()
        if not os.path.exists(p):
            return []
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f) or []
            if isinstance(data, list):
                return data
        except Exception:
            pass
        return []

    def _write_rag_history(self, items: list):
        p = self._rag_history_path()
        try:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _append_rag_history_entry(self, selected_docs: list):
        items = self._read_rag_history()
        entry = {
            "created_at": time.time(),
            "created_at_iso": datetime.now().isoformat(timespec="seconds"),
            "docs": list(selected_docs or []),
        }
        items.append(entry)
        self._write_rag_history(items)

    def _load_rag_history_into_ui(self):
        self.rag_history_list.clear()
        items = self._read_rag_history()
        # sort by created_at desc
        items.sort(key=lambda x: float(x.get("created_at", 0)), reverse=True)

        for it in items:
            iso = (it.get("created_at_iso") or "").strip()
            docs = it.get("docs") or []
            docs_txt = ", ".join(docs) if docs else "(no docs)"
            self.rag_history_list.addItem(f"{iso} — {docs_txt}")

    def closeEvent(self, event):
        try:
            if hasattr(self, 'llm') and self.llm is not None:
                self.llm.close()
                self.llm = None
        except Exception as e:
            print("Error closing Llama: ", e)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = ChatbotWindow()
    w.show()
    sys.exit(app.exec_())
