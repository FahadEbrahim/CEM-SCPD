#!/usr/bin/env python3
"""End-to-end L1-L6 plagiarism study pipeline for IR-Plag and ConPlag datasets."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Iterable

import sys

PACKAGE_ROOT = Path(__file__).resolve().parent


def configure_matplotlib_cache() -> None:
    if os.environ.get("MPLCONFIGDIR"):
        return
    cache_dir = PACKAGE_ROOT / ".cache" / "matplotlib"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)
    except Exception:
        pass


configure_matplotlib_cache()

# Optional import roots can be supplied when dependencies are vendored outside
# the active environment, for example:
# CEM_SCPD_EXTRA_IMPORT_ROOTS=/path/a:/path/b
extra_import_roots_env = os.environ.get("CEM_SCPD_EXTRA_IMPORT_ROOTS", "")
EXTRA_IMPORT_ROOTS = [entry for entry in extra_import_roots_env.split(os.pathsep) if entry.strip()]
for _root in EXTRA_IMPORT_ROOTS:
    if Path(_root).exists():
        sys.path.insert(0, _root)

import numpy as np
import pandas as pd
import torch
from apted import APTED, PerEditOperationConfig
from bert_score import BERTScorer, score as bert_score
from codebleu import bleu as codebleu_bleu
from codebleu import dataflow_match as codebleu_dataflow_match
from codebleu import syntax_match as codebleu_syntax_match
from codebleu import weighted_ngram_match as codebleu_weighted_ngram_match
from codebleu.codebleu import PACKAGE_DIR as CODEBLEU_PACKAGE_DIR
from codebleu.utils import AVAILABLE_LANGS as CODEBLEU_AVAILABLE_LANGS
from codebleu.utils import get_tree_sitter_language as codebleu_get_tree_sitter_language
from crystalbleu import SmoothingFunction as CrystalSmoothingFunction
from crystalbleu import sentence_bleu as crystal_sentence_bleu
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import CHRF
from scipy.stats import friedmanchisquare, kruskal, spearmanr, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tree_sitter_language_pack import get_parser

MATHEEL_IMPORT_ERROR: str | None = None
_matheel_code_metrics_mod = None
try:
    import matheel.code_metrics as _matheel_code_metrics_mod
except Exception as exc:  # pragma: no cover - optional dependency
    MATHEEL_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    env_candidate = os.environ.get("MATHEEL_CODE_METRICS_PATH")
    candidate_paths = [
        Path(env_candidate) if env_candidate else None,
        PACKAGE_ROOT / "vendor" / "matheel" / "matheel" / "code_metrics.py",
        PACKAGE_ROOT.parent / "external_repos" / "matheel" / "matheel" / "code_metrics.py",
    ]
    for candidate in candidate_paths:
        if candidate is None or not candidate.exists():
            continue
        try:
            spec = importlib.util.spec_from_file_location("matheel_code_metrics_local", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _matheel_code_metrics_mod = module
            MATHEEL_IMPORT_ERROR = None
            break
        except Exception as local_exc:  # pragma: no cover - optional dependency
            MATHEEL_IMPORT_ERROR = f"{type(local_exc).__name__}: {local_exc}"

matheel_prepare_ruby_context = getattr(_matheel_code_metrics_mod, "prepare_ruby_context", None)
matheel_score_code_metric_pair = getattr(_matheel_code_metrics_mod, "score_code_metric_pair", None)
matheel_ruby_graph_similarity = getattr(_matheel_code_metrics_mod, "_ruby_graph_similarity", None)
matheel_ruby_string_similarity_from_tokens = getattr(
    _matheel_code_metrics_mod,
    "_ruby_string_similarity_from_tokens",
    None,
)
matheel_ruby_tree_similarity = getattr(_matheel_code_metrics_mod, "_ruby_tree_similarity", None)
matheel_tokenize_for_ruby = getattr(_matheel_code_metrics_mod, "_tokenize_for_ruby", None)
matheel_tsed_get_tree = getattr(_matheel_code_metrics_mod, "_tsed_get_tree", None)
matheel_normalize_code_language = getattr(_matheel_code_metrics_mod, "normalize_code_language", None)
matheel_func_timeout = getattr(_matheel_code_metrics_mod, "func_timeout", None)


LEVELS = [f"L{i}" for i in range(1, 7)]
SUPPORTED_DATASETS = ["conplag1", "conplag2", "irplag", "progpedia19"]
LEVEL_TO_INT = {level: i for i, level in enumerate(LEVELS, start=1)}
RUBY_MODE_AUTO_AND_STRING = "auto_and_string"
RUBY_MODE_STRING_ONLY = "string_only"
RUBY_AUTO_METRIC_COL = "metric_ruby_auto"
RUBY_STRING_METRIC_COL = "metric_ruby_string"
RUBY_AUTO_MODE_COL = "metric_ruby_auto_mode"
RUBY_LEGACY_METRIC_COL = "metric_ruby"
CODEBLEU_COMPONENT_COLS = [
    "metric_codebleu_ngram",
    "metric_codebleu_weighted_ngram",
    "metric_codebleu_syntax",
    "metric_codebleu_dataflow",
]
CODE_FOCUSED_METRIC_COLS = [
    "metric_codebleu",
    "metric_codebleu_ngram",
    "metric_codebleu_weighted_ngram",
    "metric_codebleu_syntax",
    "metric_codebleu_dataflow",
    "metric_crystalbleu",
    RUBY_AUTO_METRIC_COL,
    RUBY_STRING_METRIC_COL,
    "metric_codebertscore",
    "metric_tsed",
    "metric_dolos",
    "metric_jplag",
]
NLG_METRIC_COLS = [
    "metric_bleu",
    "metric_meteor",
    "metric_rouge",
    "metric_chrf",
]
FUSION_CODE_METRIC_CANDIDATES = [
    "metric_codebleu",
    "metric_crystalbleu",
    RUBY_AUTO_METRIC_COL,
    RUBY_STRING_METRIC_COL,
    "metric_codebertscore",
    "metric_tsed",
]
FUSION_MIN_VALID_COMPONENTS = 2
JAVA_KEYWORDS = {
    "abstract",
    "assert",
    "boolean",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extends",
    "final",
    "finally",
    "float",
    "for",
    "goto",
    "if",
    "implements",
    "import",
    "instanceof",
    "int",
    "interface",
    "long",
    "native",
    "new",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "short",
    "static",
    "strictfp",
    "super",
    "switch",
    "synchronized",
    "this",
    "throw",
    "throws",
    "transient",
    "try",
    "void",
    "volatile",
    "while",
}
TOKEN_REGEX = re.compile(
    r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||[{}()\[\];,.\+\-\*/%<>!=?:]"
)
IDENTIFIER_REGEX = re.compile(r"^[A-Za-z_]\w*$")
CANON_ID_REGEX = re.compile(r"^v\d+$")


@dataclass
class MetricSpec:
    name: str
    higher_is_plagiarism: bool = True


@dataclass
class ExternalSimilarityRunners:
    include_dolos: bool
    include_jplag: bool
    dolos_cmd: str | None
    dolos_version: str | None
    dolos_reason: str
    dolos_timeout_sec: int
    external_max_chars: int
    jplag_runner: list[str] | None
    jplag_runner_desc: str | None
    jplag_version: str | None
    jplag_reason: str
    jplag_timeout_sec: int
    jplag_min_tokens: int


@dataclass
class CodeBERTScoreRuntime:
    requested: bool
    requested_device: str
    resolved_device: str | None
    status: str
    error: str | None
    n_scored_pairs: int


@dataclass
class RubyRuntime:
    auto_requested: bool
    auto_backend_available: bool
    auto_backend_reason: str
    auto_context_ready: bool
    auto_mode_counts: dict[str, int]


DISPLAY_METRIC_NAMES = {
    "metric_fusion_top3": "Fusion-top3",
    "metric_cem_fusion": "CEM-Fusion",
    "metric_codebleu": "CodeBLEU",
    "metric_crystalbleu": "CrystalBLEU",
    RUBY_AUTO_METRIC_COL: "RUBY-auto",
    RUBY_STRING_METRIC_COL: "RUBY",
    "metric_tsed": "TSED",
    "metric_codebertscore": "CodeBERTScore",
    "metric_dolos": "Dolos",
    "metric_jplag": "JPlag",
    "metric_codebleu_ngram": "CodeBLEU-ngram",
    "metric_codebleu_weighted_ngram": "CodeBLEU-wngram",
    "metric_codebleu_syntax": "CodeBLEU-syntax",
    "metric_codebleu_dataflow": "CodeBLEU-dataflow",
}


def display_metric_name(metric: str) -> str:
    return DISPLAY_METRIC_NAMES.get(metric, metric)


def display_metric_names(metrics: list[str]) -> list[str]:
    return [display_metric_name(str(metric)) for metric in metrics]


def _humanize_metric_list_text(value: object) -> object:
    if not isinstance(value, str):
        return value
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if not tokens:
        return value
    return ", ".join(display_metric_name(token) for token in tokens)


def humanize_metric_fields(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in ["metric", "metric_a", "metric_b", "fusion_metric"]:
        if col in out.columns:
            out[col] = out[col].map(lambda value: display_metric_name(str(value)) if pd.notna(value) else value)
    if "top3_source_metrics" in out.columns:
        out["top3_source_metrics"] = out["top3_source_metrics"].map(_humanize_metric_list_text)
    return out


def humanize_metric_axes(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.index = [display_metric_name(str(value)) for value in out.index]
    out.columns = [display_metric_name(str(value)) for value in out.columns]
    return out


class TSEDNode:
    def __init__(self, name: str, path: str):
        self.id = path
        self.name = name
        self.children: list[TSEDNode] = []
        self.len_sexp = 0

    def add_child(self, node: "TSEDNode") -> None:
        self.children.append(node)


class NoWordNet:
    """Disable WordNet synonym matching for deterministic, no-download METEOR."""

    @staticmethod
    def synsets(_word: str) -> list:
        return []


NO_WORDNET = NoWordNet()
CHRF_SCORER = CHRF()
OPTIONAL_RUBY_AVAILABLE = matheel_score_code_metric_pair is not None
MATHEEL_GRAPH_STAGE_ENABLED = bool(matheel_func_timeout is not None)
OPTIONAL_CODESCORE_AVAILABLE = False
if OPTIONAL_RUBY_AVAILABLE:
    if MATHEEL_GRAPH_STAGE_ENABLED:
        OPTIONAL_RUBY_REASON = "matheel RUBY auto backend available (graph/tree/string)."
    else:
        OPTIONAL_RUBY_REASON = (
            "matheel RUBY backend available, but graph stage disabled (func_timeout missing); "
            "using tree/string fallback."
        )
else:
    OPTIONAL_RUBY_REASON = (
        f"matheel RUBY backend unavailable ({MATHEEL_IMPORT_ERROR})."
        if MATHEEL_IMPORT_ERROR
        else "matheel RUBY backend unavailable."
    )
OPTIONAL_CODESCORE_REASON = "Unavailable in this Python 3.14 environment."
TSED_TREE_CACHE: dict[str, TSEDNode | None] = {}
TSED_DISTANCE_CACHE: dict[tuple[object, ...], float] = {}
TSED_PARSER_CACHE: dict[str, object] = {}
TSED_MAX_NODES = 180
TSED_MAX_DEPTH = 10
TSED_MAX_CHILDREN = 8
DOLOS_PAIR_CACHE: dict[tuple[object, ...], float] = {}
JPLAG_PAIR_CACHE: dict[tuple[object, ...], float] = {}
CODEBLEU_FAILURE_REASON: str | None = None
CODEBLEU_DATAFLOW_FAILURE_REASON: str | None = None
CODEBLEU_COMPONENT_WEIGHTS = {
    "ngram": 0.25,
    "weighted_ngram": 0.25,
    "syntax": 0.25,
    "dataflow": 0.25,
}
CODEBLEU_MISSING_COMPONENT_POLICY = "renormalize_available"
CODEBLEU_KEYWORDS_CACHE: dict[str, list[str]] = {}
CODEBLEU_TREE_SITTER_LANGUAGE_CACHE: dict[str, object] = {}
TSED_PERSISTENT_CACHE: dict[str, float] = {}
TSED_PERSISTENT_CACHE_PATH: Path | None = None
TSED_PERSISTENT_CACHE_DIRTY = False
TSED_PERSISTENT_CACHE_READONLY = False
TSED_PERSISTENT_CACHE_HITS = 0
TSED_PERSISTENT_CACHE_MISSES = 0
TSED_PERSISTENT_CACHE_INITIAL_ENTRIES = 0
CODEBERTSCORE_PERSISTENT_CACHE: dict[str, float] = {}
CODEBERTSCORE_PERSISTENT_CACHE_PATH: Path | None = None
CODEBERTSCORE_PERSISTENT_CACHE_DIRTY = False
CODEBERTSCORE_PERSISTENT_CACHE_READONLY = False
CODEBERTSCORE_PERSISTENT_CACHE_HITS = 0
CODEBERTSCORE_PERSISTENT_CACHE_MISSES = 0
CODEBERTSCORE_PERSISTENT_CACHE_INITIAL_ENTRIES = 0


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    seed_i = int(seed)
    random.seed(seed_i)
    np.random.seed(seed_i)
    try:
        torch.manual_seed(seed_i)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_i)
        # Warn-only avoids backend-specific failures in deterministic mode.
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def configure_codebleu_runtime(policy: str) -> None:
    global CODEBLEU_FAILURE_REASON
    global CODEBLEU_DATAFLOW_FAILURE_REASON
    global CODEBLEU_MISSING_COMPONENT_POLICY
    CODEBLEU_FAILURE_REASON = None
    CODEBLEU_DATAFLOW_FAILURE_REASON = None
    normalized = str(policy).strip().lower()
    if normalized not in {"renormalize_available", "zero_missing", "drop_missing"}:
        normalized = "renormalize_available"
    CODEBLEU_MISSING_COMPONENT_POLICY = normalized


def pair_code_hash_key(code_1: str, code_2: str) -> tuple[str, str]:
    h1 = hashlib.sha1((code_1 or "").encode("utf-8")).hexdigest()
    h2 = hashlib.sha1((code_2 or "").encode("utf-8")).hexdigest()
    return (h1, h2) if h1 <= h2 else (h2, h1)


def external_tool_cache_key(
    tool_name: str,
    tool_signature: str,
    code_1: str,
    code_2: str,
    external_max_chars: int,
    extra_tokens: tuple[object, ...] = (),
) -> tuple[object, ...]:
    h_left, h_right = pair_code_hash_key(code_1, code_2)
    return (
        tool_name,
        tool_signature,
        int(external_max_chars),
        *extra_tokens,
        h_left,
        h_right,
    )


def tsed_distance_cache_key(
    language: str,
    code_1: str,
    code_2: str,
    deletion_weight: float,
    insertion_weight: float,
    rename_weight: float,
) -> tuple[object, ...]:
    h_left, h_right = pair_code_hash_key(code_1, code_2)
    return (
        "tsed",
        str(language),
        float(deletion_weight),
        float(insertion_weight),
        float(rename_weight),
        int(TSED_MAX_NODES),
        int(TSED_MAX_DEPTH),
        int(TSED_MAX_CHILDREN),
        h_left,
        h_right,
    )


def tsed_disk_cache_key(cache_key: tuple[object, ...]) -> str:
    key_json = json.dumps(list(cache_key), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha1(key_json.encode("utf-8")).hexdigest()


def configure_tsed_persistent_cache(cache_path: Path | None, readonly: bool) -> None:
    global TSED_PERSISTENT_CACHE
    global TSED_PERSISTENT_CACHE_PATH
    global TSED_PERSISTENT_CACHE_DIRTY
    global TSED_PERSISTENT_CACHE_READONLY
    global TSED_PERSISTENT_CACHE_HITS
    global TSED_PERSISTENT_CACHE_MISSES
    global TSED_PERSISTENT_CACHE_INITIAL_ENTRIES

    TSED_PERSISTENT_CACHE = {}
    TSED_PERSISTENT_CACHE_PATH = None
    TSED_PERSISTENT_CACHE_DIRTY = False
    TSED_PERSISTENT_CACHE_READONLY = bool(readonly)
    TSED_PERSISTENT_CACHE_HITS = 0
    TSED_PERSISTENT_CACHE_MISSES = 0
    TSED_PERSISTENT_CACHE_INITIAL_ENTRIES = 0

    if cache_path is None:
        return

    path = Path(cache_path).expanduser()
    TSED_PERSISTENT_CACHE_PATH = path
    if not path.exists():
        print(f"TSED persistent cache: no existing file at {path}", flush=True)
        return
    try:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        if isinstance(payload, dict):
            out: dict[str, float] = {}
            for key, value in payload.items():
                try:
                    score = float(value)
                except Exception:
                    continue
                if np.isfinite(score):
                    out[str(key)] = score
            TSED_PERSISTENT_CACHE = out
            TSED_PERSISTENT_CACHE_INITIAL_ENTRIES = len(out)
            print(
                f"TSED persistent cache loaded: {len(out)} entries from {path} "
                f"(readonly={bool(readonly)}).",
                flush=True,
            )
    except Exception as exc:
        print(
            f"TSED persistent cache load failed at {path}: {type(exc).__name__}: {exc}. "
            "Continuing with empty cache.",
            flush=True,
        )
        TSED_PERSISTENT_CACHE = {}
        TSED_PERSISTENT_CACHE_INITIAL_ENTRIES = 0


def tsed_persistent_cache_stats() -> dict[str, object]:
    return {
        "path": str(TSED_PERSISTENT_CACHE_PATH) if TSED_PERSISTENT_CACHE_PATH is not None else None,
        "readonly": bool(TSED_PERSISTENT_CACHE_READONLY),
        "entries_loaded": int(TSED_PERSISTENT_CACHE_INITIAL_ENTRIES),
        "entries_final": int(len(TSED_PERSISTENT_CACHE)),
        "hits": int(TSED_PERSISTENT_CACHE_HITS),
        "misses": int(TSED_PERSISTENT_CACHE_MISSES),
        "dirty": bool(TSED_PERSISTENT_CACHE_DIRTY),
    }


def save_tsed_persistent_cache() -> None:
    global TSED_PERSISTENT_CACHE_DIRTY
    if TSED_PERSISTENT_CACHE_PATH is None:
        return
    if TSED_PERSISTENT_CACHE_READONLY:
        return
    if not TSED_PERSISTENT_CACHE_DIRTY:
        return
    path = TSED_PERSISTENT_CACHE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("wb") as fh:
            pickle.dump(TSED_PERSISTENT_CACHE, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(path)
        TSED_PERSISTENT_CACHE_DIRTY = False
        print(
            f"TSED persistent cache saved: {len(TSED_PERSISTENT_CACHE)} entries to {path}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"TSED persistent cache save failed at {path}: {type(exc).__name__}: {exc}",
            flush=True,
        )


def codebertscore_disk_cache_key(
    model_type: str,
    num_layers: int,
    max_length: int,
    code_1: str,
    code_2: str,
) -> str:
    h1 = hashlib.sha1((code_1 or "").encode("utf-8")).hexdigest()
    h2 = hashlib.sha1((code_2 or "").encode("utf-8")).hexdigest()
    key_payload = {
        "metric": "codebertscore_f1",
        "model_type": str(model_type),
        "num_layers": int(num_layers),
        "max_length": int(max_length),
        "code_1_hash": h1,
        "code_2_hash": h2,
    }
    raw = json.dumps(key_payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def configure_codebertscore_persistent_cache(cache_path: Path | None, readonly: bool) -> None:
    global CODEBERTSCORE_PERSISTENT_CACHE
    global CODEBERTSCORE_PERSISTENT_CACHE_PATH
    global CODEBERTSCORE_PERSISTENT_CACHE_DIRTY
    global CODEBERTSCORE_PERSISTENT_CACHE_READONLY
    global CODEBERTSCORE_PERSISTENT_CACHE_HITS
    global CODEBERTSCORE_PERSISTENT_CACHE_MISSES
    global CODEBERTSCORE_PERSISTENT_CACHE_INITIAL_ENTRIES

    CODEBERTSCORE_PERSISTENT_CACHE = {}
    CODEBERTSCORE_PERSISTENT_CACHE_PATH = None
    CODEBERTSCORE_PERSISTENT_CACHE_DIRTY = False
    CODEBERTSCORE_PERSISTENT_CACHE_READONLY = bool(readonly)
    CODEBERTSCORE_PERSISTENT_CACHE_HITS = 0
    CODEBERTSCORE_PERSISTENT_CACHE_MISSES = 0
    CODEBERTSCORE_PERSISTENT_CACHE_INITIAL_ENTRIES = 0

    if cache_path is None:
        return

    path = Path(cache_path).expanduser()
    CODEBERTSCORE_PERSISTENT_CACHE_PATH = path
    if not path.exists():
        print(f"CodeBERTScore persistent cache: no existing file at {path}", flush=True)
        return
    try:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        if isinstance(payload, dict):
            out: dict[str, float] = {}
            for key, value in payload.items():
                try:
                    score = float(value)
                except Exception:
                    continue
                if np.isfinite(score):
                    out[str(key)] = score
            CODEBERTSCORE_PERSISTENT_CACHE = out
            CODEBERTSCORE_PERSISTENT_CACHE_INITIAL_ENTRIES = len(out)
            print(
                f"CodeBERTScore persistent cache loaded: {len(out)} entries from {path} "
                f"(readonly={bool(readonly)}).",
                flush=True,
            )
    except Exception as exc:
        print(
            f"CodeBERTScore persistent cache load failed at {path}: {type(exc).__name__}: {exc}. "
            "Continuing with empty cache.",
            flush=True,
        )
        CODEBERTSCORE_PERSISTENT_CACHE = {}
        CODEBERTSCORE_PERSISTENT_CACHE_INITIAL_ENTRIES = 0


def codebertscore_persistent_cache_stats() -> dict[str, object]:
    return {
        "path": (
            str(CODEBERTSCORE_PERSISTENT_CACHE_PATH)
            if CODEBERTSCORE_PERSISTENT_CACHE_PATH is not None
            else None
        ),
        "readonly": bool(CODEBERTSCORE_PERSISTENT_CACHE_READONLY),
        "entries_loaded": int(CODEBERTSCORE_PERSISTENT_CACHE_INITIAL_ENTRIES),
        "entries_final": int(len(CODEBERTSCORE_PERSISTENT_CACHE)),
        "hits": int(CODEBERTSCORE_PERSISTENT_CACHE_HITS),
        "misses": int(CODEBERTSCORE_PERSISTENT_CACHE_MISSES),
        "dirty": bool(CODEBERTSCORE_PERSISTENT_CACHE_DIRTY),
    }


def save_codebertscore_persistent_cache() -> None:
    global CODEBERTSCORE_PERSISTENT_CACHE_DIRTY
    if CODEBERTSCORE_PERSISTENT_CACHE_PATH is None:
        return
    if CODEBERTSCORE_PERSISTENT_CACHE_READONLY:
        return
    if not CODEBERTSCORE_PERSISTENT_CACHE_DIRTY:
        return
    path = CODEBERTSCORE_PERSISTENT_CACHE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("wb") as fh:
            pickle.dump(CODEBERTSCORE_PERSISTENT_CACHE, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(path)
        CODEBERTSCORE_PERSISTENT_CACHE_DIRTY = False
        print(
            f"CodeBERTScore persistent cache saved: "
            f"{len(CODEBERTSCORE_PERSISTENT_CACHE)} entries to {path}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"CodeBERTScore persistent cache save failed at {path}: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )


def first_nonempty_line(text: str) -> str | None:
    for line in (text or "").splitlines():
        token = line.strip()
        if token:
            return token
    return None


def extract_semver_token(text: str) -> str | None:
    if not text:
        return None
    match = re.search(r"\b\d+\.\d+(?:\.\d+)?\b", text)
    if match:
        return match.group(0)
    return None


def run_command(
    cmd: list[str],
    timeout_sec: int,
) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout_sec)),
        )
        return int(completed.returncode), completed.stdout or "", completed.stderr or ""
    except Exception as exc:
        return 1, "", str(exc)


def extract_manifest_version(jar_path: Path) -> str | None:
    try:
        with zipfile.ZipFile(jar_path, "r") as zf:
            raw = zf.read("META-INF/MANIFEST.MF").decode("utf-8", errors="ignore")
        for line in raw.splitlines():
            if line.startswith("Implementation-Version:"):
                value = line.split(":", 1)[1].strip()
                return value or None
    except Exception:
        return None
    return None


def detect_default_jplag_jar() -> Path | None:
    candidates = [
        PACKAGE_ROOT / "tools" / "jplag.jar",
        Path("tools/jplag.jar"),
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def resolve_external_similarity_runners(
    include_dolos: bool,
    include_jplag: bool,
    dolos_command: str,
    dolos_timeout_sec: int,
    external_max_chars: int,
    jplag_command: str,
    jplag_jar: Path | None,
    jplag_timeout_sec: int,
    jplag_min_tokens: int,
) -> ExternalSimilarityRunners:
    dolos_cmd: str | None = None
    dolos_version: str | None = None
    dolos_reason = "Dolos was excluded from this run."
    if include_dolos:
        resolved = shutil.which(dolos_command)
        if resolved is None:
            dolos_reason = f"Dolos command not found: {dolos_command}"
        else:
            dolos_cmd = resolved
            rc, out, err = run_command([dolos_cmd, "--version"], timeout_sec=10)
            merged = "\n".join([out, err]).strip()
            line = first_nonempty_line(merged)
            dolos_version = line
            if rc == 0 and line:
                dolos_reason = f"Dolos available via {dolos_cmd}."
            else:
                dolos_reason = f"Dolos command resolved but version check failed via {dolos_cmd}."

    jplag_runner: list[str] | None = None
    jplag_runner_desc: str | None = None
    jplag_version: str | None = None
    jplag_reason = "JPlag was excluded from this run."
    if include_jplag:
        jar = jplag_jar if jplag_jar is not None else detect_default_jplag_jar()
        if jar is not None and jar.exists() and jar.is_file():
            jplag_runner = ["java", "-jar", str(jar)]
            jplag_runner_desc = f"java -jar {jar}"
            manifest_version = extract_manifest_version(jar)
            if manifest_version:
                jplag_version = manifest_version
                jplag_reason = f"JPlag available via jar: {jar}"
            else:
                rc, out, err = run_command([*jplag_runner, "--help"], timeout_sec=15)
                merged = "\n".join([out, err]).strip()
                jplag_version = extract_semver_token(merged)
                if rc == 0:
                    jplag_reason = f"JPlag available via jar: {jar}"
                else:
                    jplag_reason = f"JPlag jar found but help command failed: {jar}"
        else:
            resolved = shutil.which(jplag_command)
            if resolved is None:
                jplag_reason = (
                    f"JPlag command not found: {jplag_command}. "
                    "Provide --jplag-jar to enable it."
                )
            else:
                jplag_runner = [resolved]
                jplag_runner_desc = resolved
                rc, out, err = run_command([resolved, "--help"], timeout_sec=15)
                merged = "\n".join([out, err]).strip()
                jplag_version = extract_semver_token(merged)
                if rc == 0:
                    jplag_reason = f"JPlag available via command: {resolved}"
                else:
                    jplag_reason = f"JPlag command resolved but help failed: {resolved}"

    return ExternalSimilarityRunners(
        include_dolos=bool(include_dolos),
        include_jplag=bool(include_jplag),
        dolos_cmd=dolos_cmd,
        dolos_version=dolos_version,
        dolos_reason=dolos_reason,
        dolos_timeout_sec=max(5, int(dolos_timeout_sec)),
        external_max_chars=max(500, int(external_max_chars)),
        jplag_runner=jplag_runner,
        jplag_runner_desc=jplag_runner_desc,
        jplag_version=jplag_version,
        jplag_reason=jplag_reason,
        jplag_timeout_sec=max(5, int(jplag_timeout_sec)),
        jplag_min_tokens=max(1, int(jplag_min_tokens)),
    )


def tokenize(code: str) -> list[str]:
    return TOKEN_REGEX.findall(code or "")


def preprocess_code_text(
    code: str,
    language: str,
    remove_comments: bool,
    remove_imports: bool,
    strip_line_right_ws: bool,
    collapse_blank_lines: bool,
) -> str:
    out = code or ""
    if remove_comments:
        out = re.sub(r"//.*?$|/\*[\s\S]*?\*/", "", out, flags=re.MULTILINE)
    if remove_imports:
        if language == "java":
            out = re.sub(r"^\s*(import\s+.*?;|package\s+.*?;)\s*$", "", out, flags=re.MULTILINE)
        elif language == "c":
            out = re.sub(r"^\s*#\s*include\s+.*?$", "", out, flags=re.MULTILINE)
    if collapse_blank_lines:
        out = re.sub(r"\n\s*\n+", "\n", out)
    if strip_line_right_ws:
        out = "\n".join(line.rstrip() for line in out.splitlines())
    return out.strip()


def tokenize_tranx_like(code: str) -> list[str]:
    code = code or ""
    code = re.sub(r"([^A-Za-z0-9_])", r" \1 ", code)
    code = re.sub(r"([a-z])([A-Z])", r"\1 \2", code)
    code = re.sub(r"\s+", " ", code)
    code = code.replace('"', "`").replace("'", "`")
    return [t for t in code.split(" ") if t]


def normalize_code_token_for_codemeteor(token: str) -> str:
    if token in JAVA_KEYWORDS:
        return token
    if token.isdigit():
        return "<NUM>"
    if IDENTIFIER_REGEX.fullmatch(token):
        return "<ID>"
    return token


def canonicalize_identifiers(tokens: list[str]) -> list[str]:
    mapping: dict[str, str] = {}
    next_idx = 1
    out: list[str] = []
    for tok in tokens:
        if IDENTIFIER_REGEX.fullmatch(tok) and tok not in JAVA_KEYWORDS:
            if tok not in mapping:
                mapping[tok] = f"v{next_idx}"
                next_idx += 1
            out.append(mapping[tok])
        else:
            out.append(tok)
    return out


def codemeteor_v1_core(code_1: str, code_2: str) -> tuple[float, float, float, float]:
    """Return (score, weighted_matches, chunks, total_matches)."""

    hyp = tokenize(code_1)
    ref = tokenize(code_2)
    if not hyp and not ref:
        return 1.0, 0.0, 0.0, 0.0
    if not hyp or not ref:
        return 0.0, 0.0, 0.0, 0.0

    used_hyp: set[int] = set()
    used_ref: set[int] = set()
    exact_pairs: list[tuple[int, int]] = []
    norm_pairs: list[tuple[int, int]] = []

    # Phase 1: exact token matches (one-to-one, left-to-right greedy).
    ref_by_token: dict[str, list[int]] = {}
    for j, tok in enumerate(ref):
        ref_by_token.setdefault(tok, []).append(j)
    ref_ptr_exact: dict[str, int] = {k: 0 for k in ref_by_token}

    for i, tok in enumerate(hyp):
        arr = ref_by_token.get(tok)
        if not arr:
            continue
        p = ref_ptr_exact[tok]
        while p < len(arr) and arr[p] in used_ref:
            p += 1
        if p >= len(arr):
            ref_ptr_exact[tok] = p
            continue
        j = arr[p]
        ref_ptr_exact[tok] = p + 1
        used_hyp.add(i)
        used_ref.add(j)
        exact_pairs.append((i, j))

    # Phase 2: normalized matches for unmatched tokens.
    ref_by_norm: dict[str, list[int]] = {}
    for j, tok in enumerate(ref):
        if j in used_ref:
            continue
        key = normalize_code_token_for_codemeteor(tok)
        ref_by_norm.setdefault(key, []).append(j)
    ref_ptr_norm: dict[str, int] = {k: 0 for k in ref_by_norm}

    for i, tok in enumerate(hyp):
        if i in used_hyp:
            continue
        key = normalize_code_token_for_codemeteor(tok)
        arr = ref_by_norm.get(key)
        if not arr:
            continue
        p = ref_ptr_norm[key]
        while p < len(arr) and arr[p] in used_ref:
            p += 1
        if p >= len(arr):
            ref_ptr_norm[key] = p
            continue
        j = arr[p]
        ref_ptr_norm[key] = p + 1
        used_hyp.add(i)
        used_ref.add(j)
        norm_pairs.append((i, j))

    all_pairs = sorted(exact_pairs + norm_pairs, key=lambda x: x[0])
    exact_count = len(exact_pairs)
    norm_count = len(norm_pairs)
    total_matches = exact_count + norm_count
    if total_matches == 0:
        return 0.0, 0.0, 0.0, 0.0

    # METEOR-style weighted match count.
    weighted_matches = exact_count + 0.6 * norm_count
    precision = weighted_matches / len(hyp)
    recall = weighted_matches / len(ref)
    if precision + recall == 0.0:
        return 0.0, weighted_matches, 0.0, float(total_matches)

    # METEOR recall-heavy F-mean: (10PR)/(R+9P)
    f_mean = (10.0 * precision * recall) / (recall + 9.0 * precision)

    chunks = 1
    for k in range(1, len(all_pairs)):
        prev_i, prev_j = all_pairs[k - 1]
        cur_i, cur_j = all_pairs[k]
        if not (cur_i == prev_i + 1 and cur_j == prev_j + 1):
            chunks += 1

    frag = chunks / total_matches
    penalty = 0.5 * (frag**3)
    score = f_mean * (1.0 - penalty)
    return float(max(0.0, min(1.0, score))), float(weighted_matches), float(chunks), float(total_matches)


def codemeteor_structure_surrogate(tokens_1: list[str], tokens_2: list[str]) -> float:
    structure_set = JAVA_KEYWORDS | {"{", "}", "(", ")", "[", "]", ";", ",", "."}
    s1 = [t for t in tokens_1 if t in structure_set]
    s2 = [t for t in tokens_2 if t in structure_set]
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0

    if len(s1) >= 2:
        grams_1 = [tuple(s1[i : i + 2]) for i in range(len(s1) - 1)]
    else:
        grams_1 = [(s1[0],)]
    if len(s2) >= 2:
        grams_2 = [tuple(s2[i : i + 2]) for i in range(len(s2) - 1)]
    else:
        grams_2 = [(s2[0],)]

    set_1 = set(grams_1)
    set_2 = set(grams_2)
    if not set_1 and not set_2:
        return 1.0
    if not set_1 or not set_2:
        return 0.0
    inter = len(set_1 & set_2)
    return float((2.0 * inter) / (len(set_1) + len(set_2)))


def codemeteor_dataflow_edges(canon_tokens: list[str]) -> set[tuple[str, str]]:
    assign_ops = {"=", "+=", "-=", "*=", "/=", "%="}
    edges: set[tuple[str, str]] = set()

    stmt: list[str] = []
    for tok in canon_tokens + [";"]:
        if tok == ";":
            if stmt:
                for i, op in enumerate(stmt):
                    if op in assign_ops:
                        if i == 0:
                            continue
                        lhs = stmt[i - 1]
                        if not CANON_ID_REGEX.fullmatch(lhs):
                            continue
                        rhs_ids = [t for t in stmt[i + 1 :] if CANON_ID_REGEX.fullmatch(t)]
                        for rid in rhs_ids:
                            edges.add((rid, lhs))
                        for j in range(1, len(rhs_ids)):
                            edges.add((rhs_ids[j - 1], rhs_ids[j]))
            stmt = []
            continue
        stmt.append(tok)

    if not edges:
        ids = [t for t in canon_tokens if CANON_ID_REGEX.fullmatch(t)]
        for i in range(1, len(ids)):
            edges.add((ids[i - 1], ids[i]))
    return edges


def codemeteor_dataflow_surrogate(tokens_1: list[str], tokens_2: list[str]) -> float:
    c1 = canonicalize_identifiers(tokens_1)
    c2 = canonicalize_identifiers(tokens_2)
    e1 = codemeteor_dataflow_edges(c1)
    e2 = codemeteor_dataflow_edges(c2)
    if not e1 and not e2:
        return 1.0
    if not e1 or not e2:
        return 0.0
    inter = len(e1 & e2)
    return float((2.0 * inter) / (len(e1) + len(e2)))


def codemeteor_order_surrogate(tokens_1: list[str], tokens_2: list[str]) -> float:
    n1 = [normalize_code_token_for_codemeteor(t) for t in tokens_1]
    n2 = [normalize_code_token_for_codemeteor(t) for t in tokens_2]
    return float(SequenceMatcher(a=" ".join(n1), b=" ".join(n2)).ratio())


def codemeteor_control_surrogate(tokens_1: list[str], tokens_2: list[str]) -> float:
    control_keywords = {
        "if",
        "else",
        "for",
        "while",
        "switch",
        "case",
        "try",
        "catch",
        "finally",
        "return",
        "throw",
        "break",
        "continue",
    }
    c1 = [t for t in tokens_1 if t in control_keywords]
    c2 = [t for t in tokens_2 if t in control_keywords]
    if not c1 and not c2:
        return 1.0
    if not c1 or not c2:
        return 0.0

    bag_1 = Counter(c1)
    bag_2 = Counter(c2)
    overlap = sum((bag_1 & bag_2).values())
    bag_f1 = (2.0 * overlap) / (len(c1) + len(c2))
    seq_ratio = SequenceMatcher(a=" ".join(c1), b=" ".join(c2)).ratio()
    return float(0.6 * bag_f1 + 0.4 * seq_ratio)


def levenshtein_distance_tokens(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ta in enumerate(a, start=1):
        current = [i]
        for j, tb in enumerate(b, start=1):
            cost = 0 if ta == tb else 1
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def tsed_parse_tree_string(tree_string: str) -> TSEDNode | None:
    stack: list[TSEDNode] = []
    current_node: TSEDNode | None = None
    tokens = tree_string.replace("(", " ( ").replace(")", " ) ").split()

    for token in tokens:
        if token == "(":
            if current_node is not None:
                stack.append(current_node)
            current_node = TSEDNode("", "")
        elif token == ")":
            if stack and current_node is not None:
                parent = stack.pop()
                parent.add_child(current_node)
                current_node = parent
            else:
                continue
        else:
            if current_node is None:
                current_node = TSEDNode("", "")
            name = token.strip("()")
            if name:
                current_node.name = name
            else:
                current_node.name = " "

    return current_node


def tsed_from_tree_sitter_node(
    ts_node: object,
    depth: int,
    path: str,
    remaining_budget: list[int],
) -> tuple[TSEDNode, int]:
    out = TSEDNode(getattr(ts_node, "type", "unknown"), path)
    total = 1
    if depth >= TSED_MAX_DEPTH or remaining_budget[0] <= 0:
        return out, total

    children = list(getattr(ts_node, "children", []))
    if len(children) > TSED_MAX_CHILDREN:
        step = max(1, len(children) // TSED_MAX_CHILDREN)
        children = children[::step][:TSED_MAX_CHILDREN]

    for i, child in enumerate(children):
        if remaining_budget[0] <= 0:
            break
        remaining_budget[0] -= 1
        child_node, child_count = tsed_from_tree_sitter_node(
            child,
            depth=depth + 1,
            path=f"{path}.{i}",
            remaining_budget=remaining_budget,
        )
        out.add_child(child_node)
        total += child_count
    return out, total


def tsed_get_tree(language: str, code: str) -> TSEDNode | None:
    if language not in TSED_PARSER_CACHE:
        try:
            TSED_PARSER_CACHE[language] = get_parser(language)
        except Exception:
            return None
    parser = TSED_PARSER_CACHE[language]
    tree = parser.parse(bytes(code or "", encoding="utf-8"))
    root = getattr(tree, "root_node", None)
    if root is None:
        return None

    remaining_budget = [max(TSED_MAX_NODES - 1, 0)]
    tree_node, node_count = tsed_from_tree_sitter_node(
        root,
        depth=0,
        path="0",
        remaining_budget=remaining_budget,
    )
    tree_node.len_sexp = node_count
    return tree_node


def get_tsed_tree_cached(language: str, code: str) -> TSEDNode | None:
    key = f"{language}|||{code or ''}"
    if key not in TSED_TREE_CACHE:
        TSED_TREE_CACHE[key] = tsed_get_tree(language, code)
    return TSED_TREE_CACHE[key]


def compute_tsed_metric(
    code_1: str,
    code_2: str,
    language: str = "java",
    deletion_weight: float = 1.0,
    insertion_weight: float = 1.0,
    rename_weight: float = 1.0,
) -> float:
    global TSED_PERSISTENT_CACHE_DIRTY
    global TSED_PERSISTENT_CACHE_HITS
    global TSED_PERSISTENT_CACHE_MISSES

    if not code_1 and not code_2:
        return 1.0
    if not code_1 or not code_2:
        return 0.0

    left = code_1 or ""
    right = code_2 or ""
    cache_key = tsed_distance_cache_key(
        language=language,
        code_1=left,
        code_2=right,
        deletion_weight=deletion_weight,
        insertion_weight=insertion_weight,
        rename_weight=rename_weight,
    )
    if cache_key in TSED_DISTANCE_CACHE:
        return TSED_DISTANCE_CACHE[cache_key]
    disk_key = tsed_disk_cache_key(cache_key)
    if disk_key in TSED_PERSISTENT_CACHE:
        cached_score = float(TSED_PERSISTENT_CACHE[disk_key])
        TSED_DISTANCE_CACHE[cache_key] = cached_score
        TSED_PERSISTENT_CACHE_HITS += 1
        return cached_score
    TSED_PERSISTENT_CACHE_MISSES += 1

    tree_1 = get_tsed_tree_cached(language, left)
    tree_2 = get_tsed_tree_cached(language, right)
    if tree_1 is None or tree_2 is None:
        return float("nan")

    max_len = max(tree_1.len_sexp, tree_2.len_sexp)
    try:
        apted = APTED(
            tree_1,
            tree_2,
            PerEditOperationConfig(deletion_weight, insertion_weight, rename_weight),
        )
        edit_distance = float(apted.compute_edit_distance())
    except Exception:
        return float("nan")

    if max_len <= 0:
        score = 1.0
    elif edit_distance > max_len:
        score = 0.0
    else:
        score = (max_len - edit_distance) / max_len
    score = float(max(0.0, min(1.0, score)))
    TSED_DISTANCE_CACHE[cache_key] = score
    if not TSED_PERSISTENT_CACHE_READONLY:
        prev = TSED_PERSISTENT_CACHE.get(disk_key)
        if prev is None or float(prev) != score:
            TSED_PERSISTENT_CACHE[disk_key] = score
            TSED_PERSISTENT_CACHE_DIRTY = True
    return score


def extract_level_from_note(note: str) -> str | None:
    if not isinstance(note, str):
        return None
    match = re.search(r"\b(L[1-6])\b", note, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    if note.strip().upper() == "EM":
        return "EM"
    return None


def extract_level_from_filename(filename: str) -> str | None:
    if not isinstance(filename, str):
        return None
    match = re.search(r"(?:^|[^A-Za-z0-9])(L[1-6])(?:[^A-Za-z0-9]|$)", filename, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r"-plagiarized-(L[1-6])-", filename, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def normalize_level_label(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    token = value.strip().upper()
    if token in LEVELS or token == "EM":
        return token
    return None


def pair_key(filename_1: str, filename_2: str) -> str:
    left = str(filename_1).strip().lower()
    right = str(filename_2).strip().lower()
    return f"{left}|||{right}"


def _clean_text_series(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NA": pd.NA})
    )


def _coalesce_columns(frame: pd.DataFrame, candidates: list[str], default: object = pd.NA) -> pd.Series:
    out = pd.Series(pd.NA, index=frame.index, dtype="object")
    for column in candidates:
        if column not in frame.columns:
            continue
        cleaned = _clean_text_series(frame[column])
        mask = out.isna() & cleaned.notna()
        if bool(mask.any()):
            out.loc[mask] = cleaned.loc[mask]
    if default is not pd.NA:
        out = out.fillna(default)
    return out


def _normalize_split_frame(
    frame: pd.DataFrame,
    dataset_name: str,
    split_name: str,
    source: Path | str,
) -> pd.DataFrame:
    required_cols = ["filename_1", "filename_2", "code_1", "code_2", "labels"]
    missing = set(required_cols) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {source}: {missing}")

    frame = frame.copy()
    frame["notes"] = _coalesce_columns(frame, ["notes"], default="")
    frame["plag_level"] = _coalesce_columns(frame, ["working_plag_level", "plag_level"])
    frame["level_source"] = _coalesce_columns(
        frame,
        ["level_source", "plag_level_source", "working_plag_level_status"],
    )
    frame["level_confidence"] = _coalesce_columns(frame, ["level_confidence", "plag_level_confidence"])
    frame["level_note"] = _coalesce_columns(
        frame,
        [
            "level_note",
            "plag_level_note",
            "plag_level_review_reason",
            "candidate_plag_level_manual_review_reason",
        ],
    )
    frame["scenario_primary"] = _coalesce_columns(
        frame,
        ["scenario_primary", "plag_scenario_detail", "plag_scenario", "plag_scenario_family"],
    )
    frame["scenario_family"] = _coalesce_columns(frame, ["scenario_family", "plag_scenario_family"])
    frame["scenario_detail"] = _coalesce_columns(frame, ["scenario_detail", "plag_scenario_detail"])
    frame["scenario_signature"] = _coalesce_columns(frame, ["scenario_signature", "plag_scenario_signature"])
    frame["scenario_active_flags"] = _coalesce_columns(
        frame,
        ["scenario_active_flags", "plag_scenario_active_flags"],
        default="0",
    )
    frame["token_seq_ratio"] = _coalesce_columns(frame, ["token_seq_ratio", "plag_similarity_token_seq_ratio"])
    frame["canonical_seq_ratio"] = _coalesce_columns(
        frame,
        ["canonical_seq_ratio", "plag_similarity_canonical_seq_ratio"],
    )
    frame["token_set_jaccard"] = _coalesce_columns(
        frame,
        ["token_set_jaccard", "plag_similarity_token_set_jaccard"],
    )
    frame["token_multiset_f1"] = _coalesce_columns(
        frame,
        ["token_multiset_f1", "plag_similarity_token_multiset_f1"],
    )
    frame["identifier_jaccard"] = _coalesce_columns(
        frame,
        ["identifier_jaccard", "plag_similarity_identifier_jaccard"],
    )
    frame["calls_jaccard"] = _coalesce_columns(frame, ["calls_jaccard", "plag_similarity_calls_jaccard"])
    frame["control_f1"] = _coalesce_columns(frame, ["control_f1", "plag_similarity_control_f1"])
    frame["numbers_jaccard"] = _coalesce_columns(
        frame,
        ["numbers_jaccard", "plag_similarity_numbers_jaccard"],
    )
    frame["strings_jaccard"] = _coalesce_columns(
        frame,
        ["strings_jaccard", "plag_similarity_strings_jaccard"],
    )
    frame["length_ratio"] = _coalesce_columns(frame, ["length_ratio", "plag_length_ratio"])
    frame["dataset"] = dataset_name
    frame["split"] = split_name
    frame["labels"] = pd.to_numeric(frame["labels"], errors="coerce").fillna(0).astype(int)
    frame["level_confidence"] = pd.to_numeric(frame["level_confidence"], errors="coerce")
    frame["scenario_active_flags"] = pd.to_numeric(frame["scenario_active_flags"], errors="coerce").fillna(0).astype(int)
    frame["pair_key"] = [pair_key(a, b) for a, b in zip(frame["filename_1"], frame["filename_2"], strict=False)]
    return frame


def load_split(path: Path, dataset_name: str, split_name: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return _normalize_split_frame(
        frame=frame,
        dataset_name=dataset_name,
        split_name=split_name,
        source=path,
    )


def load_flat_dataset_with_splits(path: Path, dataset_name: str, split_names: list[str]) -> list[pd.DataFrame]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "split" not in frame.columns:
        return [
            _normalize_split_frame(
                frame=frame,
                dataset_name=dataset_name,
                split_name="full",
                source=f"{path} [split=full]",
            )
        ]
    split_tokens = frame["split"].astype(str).str.strip().str.lower()
    expected = {sp.lower() for sp in split_names}
    unknown = sorted({token for token in split_tokens.unique().tolist() if token not in expected})
    if unknown:
        print(
            f"Warning: ignoring unknown split values in {path}: {unknown}",
            flush=True,
        )

    frames: list[pd.DataFrame] = []
    for split_name in split_names:
        mask = split_tokens == split_name.lower()
        if not bool(mask.any()):
            raise ValueError(f"Missing split='{split_name}' rows in {path}")
        split_frame = frame.loc[mask].copy()
        frames.append(
            _normalize_split_frame(
                frame=split_frame,
                dataset_name=dataset_name,
                split_name=split_name,
                source=f"{path} [split={split_name}]",
            )
        )
    return frames


def load_all_datasets(dataset_root: Path, dataset_names: list[str] | None = None) -> pd.DataFrame:
    datasets = dataset_names or ["conplag1", "conplag2", "irplag"]
    unknown = [d for d in datasets if d not in SUPPORTED_DATASETS]
    if unknown:
        raise ValueError(f"Unsupported dataset(s): {unknown}. Supported: {SUPPORTED_DATASETS}")
    splits = ["train", "validation", "test"]
    frames: list[pd.DataFrame] = []
    for dataset_name in datasets:
        split_dir = dataset_root / dataset_name
        flat_path = dataset_root / f"{dataset_name}.csv"
        if split_dir.is_dir():
            for split_name in splits:
                path = split_dir / f"{split_name}.csv"
                if not path.exists():
                    raise FileNotFoundError(f"Missing dataset split: {path}")
                frames.append(load_split(path, dataset_name, split_name))
            continue
        if flat_path.exists():
            frames.extend(load_flat_dataset_with_splits(flat_path, dataset_name, splits))
            continue
        raise FileNotFoundError(
            f"Missing dataset files for '{dataset_name}'. "
            f"Expected either split files under {split_dir} or flat file {flat_path}."
        )
    data = pd.concat(frames, ignore_index=True)
    data["row_id"] = np.arange(len(data))
    return data


def token_jaccard(code_1: str, code_2: str) -> float:
    t1 = set(tokenize(code_1))
    t2 = set(tokenize(code_2))
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


def token_overlap(code_1: str, code_2: str) -> float:
    t1 = set(tokenize(code_1))
    t2 = set(tokenize(code_2))
    if not t1 and not t2:
        return 1.0
    denom = min(len(t1), len(t2))
    if denom == 0:
        return 0.0
    return len(t1 & t2) / denom


def keyword_jaccard(code_1: str, code_2: str) -> float:
    t1 = {t for t in tokenize(code_1) if t in JAVA_KEYWORDS}
    t2 = {t for t in tokenize(code_2) if t in JAVA_KEYWORDS}
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


def length_ratio(code_1: str, code_2: str) -> float:
    l1 = len(code_1 or "")
    l2 = len(code_2 or "")
    denom = max(l1, l2)
    if denom == 0:
        return 1.0
    return min(l1, l2) / denom


def line_jaccard(code_1: str, code_2: str) -> float:
    lines_1 = {line.strip() for line in (code_1 or "").splitlines() if line.strip()}
    lines_2 = {line.strip() for line in (code_2 or "").splitlines() if line.strip()}
    if not lines_1 and not lines_2:
        return 1.0
    if not lines_1 or not lines_2:
        return 0.0
    return len(lines_1 & lines_2) / len(lines_1 | lines_2)


def sequence_ratio(code_1: str, code_2: str) -> float:
    return SequenceMatcher(a=code_1 or "", b=code_2 or "").ratio()


def compute_basic_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["feat_token_jaccard"] = [
        token_jaccard(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    out["feat_token_overlap"] = [
        token_overlap(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    out["feat_keyword_jaccard"] = [
        keyword_jaccard(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    out["feat_length_ratio"] = [
        length_ratio(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    out["feat_line_jaccard"] = [
        line_jaccard(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    out["feat_seq_ratio"] = [
        sequence_ratio(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    return out


def assign_levels_manual_only(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    for col in ["plag_level", "level_source", "level_note"]:
        if col in out.columns:
            out[col] = _clean_text_series(out[col])
    out["plag_level"] = out["plag_level"].map(normalize_level_label)

    non_plag_mask = out["labels"] == 0
    out.loc[non_plag_mask, "plag_level"] = "NONE"
    if "level_source" in out.columns:
        out.loc[non_plag_mask & out["level_source"].isna(), "level_source"] = "non_plag"
    else:
        out["level_source"] = pd.NA
        out.loc[non_plag_mask, "level_source"] = "non_plag"
    if "level_confidence" in out.columns:
        out.loc[non_plag_mask & out["level_confidence"].isna(), "level_confidence"] = 1.0
    else:
        out["level_confidence"] = np.nan
        out.loc[non_plag_mask, "level_confidence"] = 1.0

    ir_mask = (out["dataset"] == "irplag") & (out["labels"] == 1)
    ir_needs_fill = ir_mask & out["plag_level"].isna()
    ir_levels = out.loc[ir_needs_fill, "filename_2"].map(extract_level_from_filename)
    out.loc[ir_needs_fill, "plag_level"] = ir_levels
    out.loc[ir_mask & out["level_source"].isna(), "level_source"] = "irplag_filename"
    out.loc[ir_mask & out["level_confidence"].isna(), "level_confidence"] = 1.0

    for dataset_name in ["conplag1", "conplag2"]:
        plag_mask = (out["dataset"] == dataset_name) & (out["labels"] == 1)
        missing_mask = plag_mask & (~out["plag_level"].isin(LEVELS + ["EM"]))
        if missing_mask.any():
            n_missing = int(missing_mask.sum())
            examples = (
                out.loc[missing_mask, ["split", "filename_1", "filename_2"]]
                .head(5)
                .to_dict(orient="records")
            )
            raise ValueError(
                f"Manual level labels missing for {dataset_name} ({n_missing} rows). "
                f"Provide plag_level in {{L1..L6, EM}}. Examples: {examples}"
            )
        if "working_plag_level_status" in out.columns:
            status_fill = _clean_text_series(out["working_plag_level_status"])
            out.loc[plag_mask & out["level_source"].isna() & status_fill.notna(), "level_source"] = status_fill
        out.loc[plag_mask & out["level_source"].isna(), "level_source"] = "manual_level"
        out.loc[plag_mask & out["level_confidence"].isna(), "level_confidence"] = 1.0

    return out


def compute_bleu_metric(code_1: str, code_2: str) -> float:
    hyp = tokenize(code_1)
    ref = tokenize(code_2)
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0
    return sentence_bleu(
        [ref],
        hyp,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=SmoothingFunction().method1,
    )


def top_ngrams(codes: Iterable[str], n: int = 3, k: int = 500) -> set[tuple[str, ...]]:
    counts: Counter[tuple[str, ...]] = Counter()
    for code in codes:
        toks = tokenize(code)
        if len(toks) < n:
            continue
        for i in range(0, len(toks) - n + 1):
            counts[tuple(toks[i : i + n])] += 1
    return {ng for ng, _ in counts.most_common(k)}


def compute_crystalbleu_metric(code_1: str, code_2: str, ignoring: set[tuple[str, ...]]) -> float:
    hyp = tokenize(code_1)
    ref = tokenize(code_2)
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0
    return crystal_sentence_bleu(
        [ref],
        hyp,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=CrystalSmoothingFunction().method1,
        ignoring=ignoring,
    )


def _codebleu_tokenizer(text: str) -> list[str]:
    return str(text or "").split()


def _codebleu_keywords(lang: str) -> list[str]:
    key = str(lang).lower()
    if key in CODEBLEU_KEYWORDS_CACHE:
        return CODEBLEU_KEYWORDS_CACHE[key]
    keywords_path = CODEBLEU_PACKAGE_DIR / "keywords" / f"{key}.txt"
    if not keywords_path.exists():
        raise FileNotFoundError(f"CodeBLEU keywords file not found: {keywords_path}")
    keywords = [line.strip() for line in keywords_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    CODEBLEU_KEYWORDS_CACHE[key] = keywords
    return keywords


def _codebleu_tree_sitter_language(lang: str):
    key = str(lang).lower()
    if key in CODEBLEU_TREE_SITTER_LANGUAGE_CACHE:
        return CODEBLEU_TREE_SITTER_LANGUAGE_CACHE[key]
    tree_lang = codebleu_get_tree_sitter_language(key)
    CODEBLEU_TREE_SITTER_LANGUAGE_CACHE[key] = tree_lang
    return tree_lang


def _compose_codebleu_score(
    components: dict[str, float],
    policy: str,
) -> tuple[float, int]:
    weight_items = {
        "ngram": float(CODEBLEU_COMPONENT_WEIGHTS["ngram"]),
        "weighted_ngram": float(CODEBLEU_COMPONENT_WEIGHTS["weighted_ngram"]),
        "syntax": float(CODEBLEU_COMPONENT_WEIGHTS["syntax"]),
        "dataflow": float(CODEBLEU_COMPONENT_WEIGHTS["dataflow"]),
    }
    values = {
        "ngram": float(components["metric_codebleu_ngram"]),
        "weighted_ngram": float(components["metric_codebleu_weighted_ngram"]),
        "syntax": float(components["metric_codebleu_syntax"]),
        "dataflow": float(components["metric_codebleu_dataflow"]),
    }
    available = {k: v for k, v in values.items() if np.isfinite(v)}
    n_used = int(len(available))
    if n_used == 0:
        return float("nan"), 0

    policy_norm = str(policy).strip().lower()
    if policy_norm == "drop_missing" and n_used < 4:
        return float("nan"), n_used

    if policy_norm == "zero_missing":
        total = 0.0
        for key, weight in weight_items.items():
            total += float(weight) * float(values[key] if np.isfinite(values[key]) else 0.0)
        return float(total), n_used

    # Default: renormalize across available components.
    weight_sum = float(sum(weight_items[k] for k in available.keys()))
    if weight_sum <= 0.0:
        return float("nan"), n_used
    total = float(sum(weight_items[k] * available[k] for k in available.keys()))
    return float(total / weight_sum), n_used


def compute_codebleu_components(code_1: str, code_2: str) -> dict[str, float]:
    global CODEBLEU_FAILURE_REASON
    global CODEBLEU_DATAFLOW_FAILURE_REASON

    out = {
        "metric_codebleu": float("nan"),
        "metric_codebleu_ngram": float("nan"),
        "metric_codebleu_weighted_ngram": float("nan"),
        "metric_codebleu_syntax": float("nan"),
        "metric_codebleu_dataflow": float("nan"),
        "metric_codebleu_n_components_used": 0,
        "metric_codebleu_dataflow_missing": 1,
    }
    lang = "java"
    if lang not in CODEBLEU_AVAILABLE_LANGS:
        if CODEBLEU_FAILURE_REASON is None:
            CODEBLEU_FAILURE_REASON = f"CodeBLEU lang not supported: {lang}"
        return out

    references = [[str(code_2 or "").strip()]]
    hypothesis = [str(code_1 or "").strip()]
    tokenized_hyps = [_codebleu_tokenizer(hypothesis[0])]
    tokenized_refs = [[_codebleu_tokenizer(references[0][0])]]
    component_errors: dict[str, str] = {}

    try:
        out["metric_codebleu_ngram"] = float(codebleu_bleu.corpus_bleu(tokenized_refs, tokenized_hyps))
    except Exception as exc:
        component_errors["ngram"] = f"{type(exc).__name__}: {exc}"

    try:
        keywords = _codebleu_keywords(lang)

        def make_weights(reference_tokens: list[str], key_word_list: list[str]) -> dict[str, float]:
            return {token: 1.0 if token in key_word_list else 0.2 for token in reference_tokens}

        tokenized_refs_with_weights = [
            [[reference_tokens, make_weights(reference_tokens, keywords)] for reference_tokens in reference]
            for reference in tokenized_refs
        ]
        out["metric_codebleu_weighted_ngram"] = float(
            codebleu_weighted_ngram_match.corpus_bleu(tokenized_refs_with_weights, tokenized_hyps)
        )
    except Exception as exc:
        component_errors["weighted_ngram"] = f"{type(exc).__name__}: {exc}"

    tree_sitter_language = None
    try:
        tree_sitter_language = _codebleu_tree_sitter_language(lang)
    except Exception as exc:
        tree_err = f"{type(exc).__name__}: {exc}"
        component_errors["syntax"] = tree_err
        component_errors["dataflow"] = tree_err

    if tree_sitter_language is not None:
        try:
            out["metric_codebleu_syntax"] = float(
                codebleu_syntax_match.corpus_syntax_match(
                    references,
                    hypothesis,
                    lang,
                    tree_sitter_language=tree_sitter_language,
                )
            )
        except Exception as exc:
            component_errors["syntax"] = f"{type(exc).__name__}: {exc}"
        try:
            out["metric_codebleu_dataflow"] = float(
                codebleu_dataflow_match.corpus_dataflow_match(
                    references,
                    hypothesis,
                    lang,
                    tree_sitter_language=tree_sitter_language,
                )
            )
        except Exception as exc:
            component_errors["dataflow"] = f"{type(exc).__name__}: {exc}"

    score, n_used = _compose_codebleu_score(out, policy=CODEBLEU_MISSING_COMPONENT_POLICY)
    out["metric_codebleu"] = float(score)
    out["metric_codebleu_n_components_used"] = int(n_used)
    out["metric_codebleu_dataflow_missing"] = int(not np.isfinite(out["metric_codebleu_dataflow"]))

    if CODEBLEU_FAILURE_REASON is None and not np.isfinite(out["metric_codebleu"]):
        if component_errors:
            first_key = sorted(component_errors.keys())[0]
            CODEBLEU_FAILURE_REASON = f"{first_key}: {component_errors[first_key]}"
        else:
            CODEBLEU_FAILURE_REASON = "CodeBLEU returned no finite components."

    if CODEBLEU_DATAFLOW_FAILURE_REASON is None and "dataflow" in component_errors:
        CODEBLEU_DATAFLOW_FAILURE_REASON = component_errors["dataflow"]

    return out


def compute_meteor_metric(code_1: str, code_2: str) -> float:
    hyp = tokenize(code_1)
    ref = tokenize(code_2)
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0
    try:
        return float(meteor_score([ref], hyp, wordnet=NO_WORDNET))
    except Exception:
        return float("nan")


def compute_codemeteor_v1_metric(code_1: str, code_2: str) -> float:
    score, _, _, _ = codemeteor_v1_core(code_1, code_2)
    return score


def compute_codemeteor_v2_metric(code_1: str, code_2: str) -> float:
    """CodeMETEOR v2: v1 + structure/dataflow/order surrogates."""

    base_score, _, _, _ = codemeteor_v1_core(code_1, code_2)
    tokens_1 = tokenize(code_1)
    tokens_2 = tokenize(code_2)

    if not tokens_1 and not tokens_2:
        return 1.0
    if not tokens_1 or not tokens_2:
        return 0.0

    structure_score = codemeteor_structure_surrogate(tokens_1, tokens_2)
    dataflow_score = codemeteor_dataflow_surrogate(tokens_1, tokens_2)
    order_score = codemeteor_order_surrogate(tokens_1, tokens_2)

    # Weighted fusion chosen to preserve v1 while adding structure/flow sensitivity.
    score = (
        0.55 * base_score
        + 0.20 * structure_score
        + 0.20 * dataflow_score
        + 0.05 * order_score
    )
    return float(max(0.0, min(1.0, score)))


def compute_codemeteor_v3_metric(code_1: str, code_2: str) -> float:
    """CodeMETEOR v3: v2 + control-flow channel + TSED structural channel."""

    base_score, _, _, _ = codemeteor_v1_core(code_1, code_2)
    tokens_1 = tokenize(code_1)
    tokens_2 = tokenize(code_2)

    if not tokens_1 and not tokens_2:
        return 1.0
    if not tokens_1 or not tokens_2:
        return 0.0

    structure_score = codemeteor_structure_surrogate(tokens_1, tokens_2)
    dataflow_score = codemeteor_dataflow_surrogate(tokens_1, tokens_2)
    order_score = codemeteor_order_surrogate(tokens_1, tokens_2)
    control_score = codemeteor_control_surrogate(tokens_1, tokens_2)
    tsed_score = compute_tsed_metric(code_1, code_2)
    if not np.isfinite(tsed_score):
        tsed_score = 0.5 * structure_score + 0.5 * order_score

    # v3 improves robustness to deep rewrites by blending token/flow channels
    # with explicit tree-edit structural similarity.
    score = (
        0.38 * base_score
        + 0.14 * structure_score
        + 0.14 * dataflow_score
        + 0.08 * order_score
        + 0.10 * control_score
        + 0.16 * tsed_score
    )
    return float(max(0.0, min(1.0, score)))


def compute_rouge_metric(code_1: str, code_2: str) -> float:
    hyp = tokenize(code_1)
    ref = tokenize(code_2)
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0
    hyp_counter = Counter(hyp)
    ref_counter = Counter(ref)
    overlap = sum((hyp_counter & ref_counter).values())
    precision = overlap / len(hyp)
    recall = overlap / len(ref)
    if precision + recall == 0:
        return 0.0
    return float((2.0 * precision * recall) / (precision + recall))


def compute_chrf_metric(code_1: str, code_2: str) -> float:
    if not code_1 and not code_2:
        return 1.0
    if not code_1 or not code_2:
        return 0.0
    # sacreBLEU returns CHRF in [0, 100]; normalize to [0, 1] for consistency.
    return float(CHRF_SCORER.sentence_score(code_1, [code_2]).score / 100.0)


def compute_ruby_string_metric(_code_1: str, _code_2: str) -> float:
    # Reproduce RUBY string mode (used when graph/tree parsing is unavailable).
    # On Java datasets this matches practical behavior of codegen-metrics RUBY.
    t1 = tokenize_tranx_like(_code_1)
    t2 = tokenize_tranx_like(_code_2)
    if not t1 and not t2:
        return 1.0
    denom = max(len(t1), len(t2))
    if denom == 0:
        return 1.0
    dist = levenshtein_distance_tokens(t1, t2)
    return float(max(0.0, min(1.0, 1.0 - (dist / denom))))


def _clip_similarity(value: float) -> float:
    try:
        return float(max(0.0, min(1.0, float(value))))
    except Exception:
        return float("nan")


def compute_ruby_auto_metric_with_mode(
    code_1: str,
    code_2: str,
    ruby_context: dict[str, object] | None = None,
    left_index: int | None = None,
    right_index: int | None = None,
) -> tuple[float, str]:
    """Compute RUBY auto score and report which fallback stage was used."""
    if not OPTIONAL_RUBY_AVAILABLE:
        return compute_ruby_string_metric(code_1, code_2), "string"

    if (
        matheel_ruby_graph_similarity is None
        or matheel_ruby_tree_similarity is None
        or matheel_ruby_string_similarity_from_tokens is None
        or matheel_tsed_get_tree is None
    ):
        if matheel_score_code_metric_pair is not None:
            try:
                score = matheel_score_code_metric_pair(
                    code_1,
                    code_2,
                    metric_name="ruby",
                    language="java",
                    ruby_mode="auto",
                    ruby_tokenizer="tranx",
                    ruby_denominator="max",
                    ruby_graph_timeout_seconds=1.0,
                    ruby_graph_use_edge_cost=True,
                    ruby_graph_include_leaf_edges=True,
                    ruby_tree_max_nodes=180,
                    ruby_tree_max_depth=10,
                    ruby_tree_max_children=8,
                )
                return _clip_similarity(float(score)), "auto_unknown"
            except Exception:
                pass
        return compute_ruby_string_metric(code_1, code_2), "string"

    try:
        normalized_language = "java"
        if matheel_normalize_code_language is not None:
            normalized_language = str(matheel_normalize_code_language("java"))

        if matheel_tokenize_for_ruby is not None:
            left_tokens = list(matheel_tokenize_for_ruby(code_1, tokenizer="tranx"))
            right_tokens = list(matheel_tokenize_for_ruby(code_2, tokenizer="tranx"))
        else:
            left_tokens = tokenize_tranx_like(code_1)
            right_tokens = tokenize_tranx_like(code_2)

        left_tree = None
        right_tree = None
        if ruby_context is not None and left_index is not None and right_index is not None:
            token_source = ruby_context.get("tranx_tokens_by_doc", [])
            if isinstance(token_source, list):
                if 0 <= int(left_index) < len(token_source):
                    left_tokens = list(token_source[int(left_index)] or [])
                if 0 <= int(right_index) < len(token_source):
                    right_tokens = list(token_source[int(right_index)] or [])
            trees = ruby_context.get("trees", [])
            if isinstance(trees, list):
                if 0 <= int(left_index) < len(trees):
                    left_tree = trees[int(left_index)]
                if 0 <= int(right_index) < len(trees):
                    right_tree = trees[int(right_index)]

        if left_tree is None or right_tree is None:
            left_tree = matheel_tsed_get_tree(
                normalized_language,
                code_1,
                max_nodes=180,
                max_depth=10,
                max_children=8,
            )
            right_tree = matheel_tsed_get_tree(
                normalized_language,
                code_2,
                max_nodes=180,
                max_depth=10,
                max_children=8,
            )

        graph_score = None
        if MATHEEL_GRAPH_STAGE_ENABLED:
            graph_score = matheel_ruby_graph_similarity(
                left_tree,
                right_tree,
                timeout_seconds=1.0,
                use_edge_cost=True,
                include_leaf_edges=True,
            )
            if graph_score is not None:
                return _clip_similarity(float(graph_score)), "graph"

        tree_score = matheel_ruby_tree_similarity(left_tree, right_tree)
        if tree_score is not None:
            return _clip_similarity(float(tree_score)), "tree"

        string_score = matheel_ruby_string_similarity_from_tokens(
            left_tokens,
            right_tokens,
            denominator="max",
        )
        return _clip_similarity(float(string_score)), "string"
    except Exception:
        return compute_ruby_string_metric(code_1, code_2), "string"


def compute_ruby_auto_series(
    code_left: list[str],
    code_right: list[str],
) -> tuple[list[float], list[str], bool, dict[str, int]]:
    total = min(len(code_left), len(code_right))
    scores: list[float] = []
    modes: list[str] = []
    mode_counter: Counter[str] = Counter()

    ruby_context: dict[str, object] | None = None
    context_ready = False
    if OPTIONAL_RUBY_AVAILABLE and matheel_prepare_ruby_context is not None:
        try:
            all_codes = [str(x or "") for x in code_left] + [str(x or "") for x in code_right]
            ruby_context = matheel_prepare_ruby_context(
                all_codes,
                language="java",
                max_order=4,
                tokenizer="tranx",
                tree_max_nodes=180,
                tree_max_depth=10,
                tree_max_children=8,
                graph_include_leaf_edges=True,
            )
            context_ready = ruby_context is not None
        except Exception:
            ruby_context = None
            context_ready = False
    right_offset = len(code_left)
    for idx in range(total):
        score, mode = compute_ruby_auto_metric_with_mode(
            str(code_left[idx] or ""),
            str(code_right[idx] or ""),
            ruby_context=ruby_context,
            left_index=idx if context_ready else None,
            right_index=(right_offset + idx) if context_ready else None,
        )
        scores.append(float(score))
        modes.append(str(mode))
        mode_counter[str(mode)] += 1
    return scores, modes, context_ready, {k: int(v) for k, v in mode_counter.items()}


def compute_ruby_metric(_code_1: str, _code_2: str) -> float:
    # Backward-compatible alias kept for scripts that still expect metric_ruby.
    return compute_ruby_string_metric(_code_1, _code_2)


def compute_codescore_metric(_code_1: str, _code_2: str) -> float:
    if OPTIONAL_CODESCORE_AVAILABLE:
        return float("nan")
    return float("nan")


def compute_dolos_metric(
    code_1: str,
    code_2: str,
    runners: ExternalSimilarityRunners,
) -> float:
    if not runners.include_dolos or not runners.dolos_cmd:
        return float("nan")
    if not code_1 and not code_2:
        return 1.0
    if not code_1 or not code_2:
        return 0.0

    left_src = (code_1 or "")[: runners.external_max_chars]
    right_src = (code_2 or "")[: runners.external_max_chars]
    dolos_sig = "|".join(
        [
            str(runners.dolos_cmd or ""),
            str(runners.dolos_version or ""),
            str(int(runners.dolos_timeout_sec)),
        ]
    )
    cache_key = external_tool_cache_key(
        tool_name="dolos",
        tool_signature=dolos_sig,
        code_1=left_src,
        code_2=right_src,
        external_max_chars=runners.external_max_chars,
    )
    if cache_key in DOLOS_PAIR_CACHE:
        return DOLOS_PAIR_CACHE[cache_key]

    score = float("nan")
    try:
        with tempfile.TemporaryDirectory(prefix="dolos_pair_") as tmp_str:
            tmp = Path(tmp_str)
            file_a = tmp / "left.java"
            file_b = tmp / "right.java"
            out_dir = tmp / "dolos_out"
            file_a.write_text(left_src, encoding="utf-8")
            file_b.write_text(right_src, encoding="utf-8")
            cmd = [
                runners.dolos_cmd,
                "run",
                str(file_a),
                str(file_b),
                "-l",
                "java",
                "-f",
                "csv",
                "-o",
                str(out_dir),
                "-S",
                "0",
            ]
            run_command(cmd, timeout_sec=runners.dolos_timeout_sec)
            pairs_csv = out_dir / "pairs.csv"
            if pairs_csv.exists():
                pairs = pd.read_csv(pairs_csv)
                if not pairs.empty and "similarity" in pairs.columns:
                    score = float(pairs.loc[0, "similarity"])
    except Exception:
        score = float("nan")

    if np.isfinite(score):
        score = float(max(0.0, min(1.0, score)))
    DOLOS_PAIR_CACHE[cache_key] = score
    return score


def compute_jplag_metric(
    code_1: str,
    code_2: str,
    runners: ExternalSimilarityRunners,
) -> float:
    if not runners.include_jplag or not runners.jplag_runner:
        return float("nan")
    if not code_1 and not code_2:
        return 1.0
    if not code_1 or not code_2:
        return 0.0

    left_src = (code_1 or "")[: runners.external_max_chars]
    right_src = (code_2 or "")[: runners.external_max_chars]
    jplag_sig = "|".join(
        [
            str(runners.jplag_runner_desc or ""),
            str(runners.jplag_version or ""),
            str(int(runners.jplag_timeout_sec)),
        ]
    )
    cache_key = external_tool_cache_key(
        tool_name="jplag",
        tool_signature=jplag_sig,
        code_1=left_src,
        code_2=right_src,
        external_max_chars=runners.external_max_chars,
        extra_tokens=(int(runners.jplag_min_tokens),),
    )
    if cache_key in JPLAG_PAIR_CACHE:
        return JPLAG_PAIR_CACHE[cache_key]

    score = float("nan")
    try:
        with tempfile.TemporaryDirectory(prefix="jplag_pair_") as tmp_str:
            tmp = Path(tmp_str)
            root = tmp / "submissions"
            sub_a = root / "sub1"
            sub_b = root / "sub2"
            ensure_dir(sub_a)
            ensure_dir(sub_b)
            (sub_a / "Main.java").write_text(left_src, encoding="utf-8")
            (sub_b / "Main.java").write_text(right_src, encoding="utf-8")
            result_base = tmp / "results"
            cmd = [
                *runners.jplag_runner,
                "-l",
                "java",
                "--csv-export",
                "--cluster-skip",
                "-M",
                "RUN",
                "-t",
                str(runners.jplag_min_tokens),
                "-r",
                str(result_base),
                str(root),
            ]
            run_command(cmd, timeout_sec=runners.jplag_timeout_sec)
            results_csv = result_base / "results.csv"
            if results_csv.exists():
                pairs = pd.read_csv(results_csv)
                if not pairs.empty:
                    for col in ["averageSimilarity", "maxSimilarity"]:
                        if col in pairs.columns:
                            score = float(pairs.loc[0, col])
                            break
    except Exception:
        score = float("nan")

    if np.isfinite(score):
        score = float(max(0.0, min(1.0, score)))
    JPLAG_PAIR_CACHE[cache_key] = score
    return score


def compute_external_metric_series(
    code_left: list[str],
    code_right: list[str],
    metric_name: str,
    metric_fn,
    external_workers: int = 1,
) -> list[float]:
    total = len(code_left)
    if total == 0:
        return []
    workers = max(1, int(external_workers))
    print(
        f"Computing {metric_name} (external tool) for {total} pairs with {workers} worker(s)...",
        flush=True,
    )
    if workers == 1:
        scores: list[float] = []
        for idx, (left, right) in enumerate(zip(code_left, code_right, strict=False), start=1):
            try:
                scores.append(float(metric_fn(left, right)))
            except Exception:
                scores.append(float("nan"))
            if idx % 100 == 0 or idx == total:
                print(f"{metric_name}: {idx}/{total}", flush=True)
        return scores

    scores = [float("nan")] * total
    with cf.ThreadPoolExecutor(max_workers=workers) as executor:
        futures: dict[cf.Future, int] = {}
        for idx, (left, right) in enumerate(zip(code_left, code_right, strict=False)):
            futures[executor.submit(metric_fn, left, right)] = idx
        done = 0
        for future in cf.as_completed(futures):
            idx = futures[future]
            try:
                scores[idx] = float(future.result())
            except Exception:
                scores[idx] = float("nan")
            done += 1
            if done % 100 == 0 or done == total:
                print(f"{metric_name}: {done}/{total}", flush=True)
    return scores


def resolve_codebertscore_device(requested: str) -> str:
    token = (requested or "auto").strip().lower()
    if token == "cpu":
        return "cpu"
    if token != "mps" and torch.cuda.is_available():
        return "cuda"
    if (
        token != "cuda"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"
    return "cpu"


def compute_pair_metrics(
    data: pd.DataFrame,
    include_tsed: bool,
    include_codebertscore: bool,
    include_nlg_metrics: bool,
    external_runners: ExternalSimilarityRunners,
    external_workers: int,
    codebleu_only: bool,
    bert_batch_size: int,
    codebertscore_model: str,
    codebertscore_num_layers: int,
    codebertscore_device: str,
    codebertscore_fail_fast: bool,
    codebertscore_max_length: int,
    ruby_mode: str = RUBY_MODE_AUTO_AND_STRING,
    codebleu_missing_component_policy: str = "renormalize_available",
    external_code_left: list[str] | None = None,
    external_code_right: list[str] | None = None,
) -> tuple[pd.DataFrame, CodeBERTScoreRuntime, RubyRuntime]:
    global CODEBERTSCORE_PERSISTENT_CACHE_DIRTY
    global CODEBERTSCORE_PERSISTENT_CACHE_HITS
    global CODEBERTSCORE_PERSISTENT_CACHE_MISSES
    configure_codebleu_runtime(codebleu_missing_component_policy)
    out = data.copy()
    ruby_mode_normalized = str(ruby_mode).strip().lower()
    ruby_auto_enabled = (not bool(codebleu_only)) and (ruby_mode_normalized != RUBY_MODE_STRING_ONLY)
    metric_banner = ["CodeBLEU", "CrystalBLEU", "RUBY"]
    if ruby_auto_enabled:
        metric_banner.insert(2, "RUBY(auto)")
    if include_nlg_metrics and not codebleu_only:
        metric_banner.extend(["BLEU", "METEOR", "ROUGE", "CHRF"])
    if codebleu_only:
        metric_banner = ["CodeBLEU"]
    if include_tsed:
        metric_banner.append("TSED")
    if external_runners.include_dolos:
        metric_banner.append("Dolos")
    if external_runners.include_jplag:
        metric_banner.append("JPlag")
    if include_codebertscore:
        metric_banner.append("CodeBERTScore")
    print(f"Computing metrics: {', '.join(metric_banner)}")
    codebertscore_runtime = CodeBERTScoreRuntime(
        requested=bool(include_codebertscore),
        requested_device=str(codebertscore_device),
        resolved_device=None,
        status="excluded",
        error=None,
        n_scored_pairs=0,
    )
    ruby_runtime = RubyRuntime(
        auto_requested=bool(ruby_auto_enabled),
        auto_backend_available=bool(OPTIONAL_RUBY_AVAILABLE) if ruby_auto_enabled else False,
        auto_backend_reason=(
            str(OPTIONAL_RUBY_REASON) if ruby_auto_enabled else "RUBY auto disabled by configuration."
        ),
        auto_context_ready=False,
        auto_mode_counts={},
    )
    ignoring = top_ngrams(pd.concat([out["code_1"], out["code_2"]], ignore_index=True), n=3, k=500)

    if codebleu_only:
        out["metric_bleu"] = np.nan
        out["metric_crystalbleu"] = np.nan
    else:
        if include_nlg_metrics:
            out["metric_bleu"] = [
                compute_bleu_metric(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
            ]
        else:
            out["metric_bleu"] = np.nan
        out["metric_crystalbleu"] = [
            compute_crystalbleu_metric(a, b, ignoring) for a, b in zip(out["code_1"], out["code_2"], strict=False)
        ]
    codebleu_scores = [
        compute_codebleu_components(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    out["metric_codebleu"] = [d["metric_codebleu"] for d in codebleu_scores]
    out["metric_codebleu_ngram"] = [d["metric_codebleu_ngram"] for d in codebleu_scores]
    out["metric_codebleu_weighted_ngram"] = [
        d["metric_codebleu_weighted_ngram"] for d in codebleu_scores
    ]
    out["metric_codebleu_syntax"] = [d["metric_codebleu_syntax"] for d in codebleu_scores]
    out["metric_codebleu_dataflow"] = [d["metric_codebleu_dataflow"] for d in codebleu_scores]
    out["metric_codebleu_n_components_used"] = [
        int(d.get("metric_codebleu_n_components_used", 0)) for d in codebleu_scores
    ]
    out["metric_codebleu_dataflow_missing"] = [
        int(d.get("metric_codebleu_dataflow_missing", 1)) for d in codebleu_scores
    ]
    codebleu_valid = pd.to_numeric(out["metric_codebleu"], errors="coerce")
    dataflow_missing_count = int(
        pd.to_numeric(out["metric_codebleu_dataflow_missing"], errors="coerce").fillna(0).astype(int).sum()
    )
    if dataflow_missing_count > 0:
        print(
            "CodeBLEU dataflow unavailable for "
            f"{dataflow_missing_count}/{len(out)} pairs; "
            f"policy={CODEBLEU_MISSING_COMPONENT_POLICY}.",
            flush=True,
        )
        if CODEBLEU_DATAFLOW_FAILURE_REASON is not None:
            print(f"First dataflow failure reason: {CODEBLEU_DATAFLOW_FAILURE_REASON}", flush=True)
    if CODEBLEU_FAILURE_REASON is not None and codebleu_valid.notna().sum() == 0:
        print(
            "CodeBLEU unavailable for this run. "
            f"Reason: {CODEBLEU_FAILURE_REASON}",
            flush=True,
        )
    if codebleu_only:
        out["metric_meteor"] = np.nan
    elif include_nlg_metrics:
        out["metric_meteor"] = [
            compute_meteor_metric(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
        ]
    else:
        out["metric_meteor"] = np.nan
    if include_tsed:
        out["metric_tsed"] = [
            compute_tsed_metric(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
        ]
    else:
        out["metric_tsed"] = np.nan
    if codebleu_only:
        out["metric_rouge"] = np.nan
        out["metric_chrf"] = np.nan
        out[RUBY_STRING_METRIC_COL] = np.nan
    else:
        if include_nlg_metrics:
            out["metric_rouge"] = [
                compute_rouge_metric(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
            ]
            out["metric_chrf"] = [
                compute_chrf_metric(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
            ]
        else:
            out["metric_rouge"] = np.nan
            out["metric_chrf"] = np.nan
        out[RUBY_STRING_METRIC_COL] = [
            compute_ruby_string_metric(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
        ]
        if ruby_auto_enabled:
            ruby_auto_scores, ruby_auto_modes, ruby_context_ready, ruby_mode_counts = compute_ruby_auto_series(
                out["code_1"].astype(str).tolist(),
                out["code_2"].astype(str).tolist(),
            )
            out[RUBY_AUTO_METRIC_COL] = ruby_auto_scores
            out[RUBY_AUTO_MODE_COL] = ruby_auto_modes
            out[RUBY_LEGACY_METRIC_COL] = out[RUBY_STRING_METRIC_COL]
            ruby_runtime.auto_context_ready = bool(ruby_context_ready)
            ruby_runtime.auto_mode_counts = {str(k): int(v) for k, v in ruby_mode_counts.items()}
    ext_left = external_code_left if external_code_left is not None else out["code_1"].tolist()
    ext_right = external_code_right if external_code_right is not None else out["code_2"].tolist()
    if len(ext_left) != len(out) or len(ext_right) != len(out):
        ext_left = out["code_1"].tolist()
        ext_right = out["code_2"].tolist()

    if external_runners.include_dolos and external_runners.dolos_cmd:
        out["metric_dolos"] = compute_external_metric_series(
            ext_left,
            ext_right,
            metric_name="metric_dolos",
            metric_fn=lambda a, b: compute_dolos_metric(a, b, external_runners),
            external_workers=external_workers,
        )
    else:
        out["metric_dolos"] = np.nan

    if external_runners.include_jplag and external_runners.jplag_runner:
        out["metric_jplag"] = compute_external_metric_series(
            ext_left,
            ext_right,
            metric_name="metric_jplag",
            metric_fn=lambda a, b: compute_jplag_metric(a, b, external_runners),
            external_workers=external_workers,
        )
    else:
        out["metric_jplag"] = np.nan

    if include_codebertscore:
        resolved_device = resolve_codebertscore_device(codebertscore_device)
        codebertscore_runtime.resolved_device = resolved_device
        code_left = out["code_1"].astype(str).tolist()
        code_right = out["code_2"].astype(str).tolist()
        cache_keys = [
            codebertscore_disk_cache_key(
                model_type=codebertscore_model,
                num_layers=int(codebertscore_num_layers),
                max_length=int(codebertscore_max_length),
                code_1=left,
                code_2=right,
            )
            for left, right in zip(code_left, code_right, strict=False)
        ]
        score_arr = np.full(len(out), np.nan, dtype=float)
        missing_by_key: dict[str, list[int]] = {}
        for idx, cache_key in enumerate(cache_keys):
            if cache_key in CODEBERTSCORE_PERSISTENT_CACHE:
                score_arr[idx] = float(CODEBERTSCORE_PERSISTENT_CACHE[cache_key])
                CODEBERTSCORE_PERSISTENT_CACHE_HITS += 1
            else:
                CODEBERTSCORE_PERSISTENT_CACHE_MISSES += 1
                missing_by_key.setdefault(cache_key, []).append(idx)

        n_cached_pairs = int(np.isfinite(score_arr).sum())
        n_missing_unique = int(len(missing_by_key))
        n_missing_pairs = int(sum(len(v) for v in missing_by_key.values()))
        print(
            "Computing CodeBERTScore "
            f"(model={codebertscore_model}, layers={codebertscore_num_layers}, "
            f"device={resolved_device}, max_len={int(codebertscore_max_length)}; "
            f"cached_pairs={n_cached_pairs}, missing_pairs={n_missing_pairs}, "
            f"missing_unique={n_missing_unique})..."
        )

        codebertscore_exc: Exception | None = None
        if n_missing_unique > 0:
            unique_keys = list(missing_by_key.keys())
            query_idx = [missing_by_key[k][0] for k in unique_keys]
            query_left = [code_left[i] for i in query_idx]
            query_right = [code_right[i] for i in query_idx]
            try:
                scorer = BERTScorer(
                    model_type=codebertscore_model,
                    num_layers=codebertscore_num_layers,
                    batch_size=bert_batch_size,
                    device=resolved_device,
                )
                if int(codebertscore_max_length) > 0 and hasattr(scorer, "_tokenizer"):
                    try:
                        scorer._tokenizer.model_max_length = int(codebertscore_max_length)
                    except Exception:
                        pass
                _, _, f1 = scorer.score(
                    query_left,
                    query_right,
                    batch_size=bert_batch_size,
                    verbose=False,
                )
                unique_vals = [float(x) for x in f1.cpu().numpy()]
                for key, score in zip(unique_keys, unique_vals, strict=False):
                    idx_list = missing_by_key.get(key, [])
                    for idx in idx_list:
                        score_arr[idx] = score
                    if np.isfinite(score) and (not CODEBERTSCORE_PERSISTENT_CACHE_READONLY):
                        prev = CODEBERTSCORE_PERSISTENT_CACHE.get(key)
                        if prev is None or not np.isclose(float(prev), float(score), atol=1e-12):
                            CODEBERTSCORE_PERSISTENT_CACHE[key] = float(score)
                            CODEBERTSCORE_PERSISTENT_CACHE_DIRTY = True
            except Exception as exc:
                codebertscore_exc = exc

        out["metric_codebertscore"] = score_arr.tolist()
        scored_pairs = int(np.isfinite(score_arr).sum())
        codebertscore_runtime.n_scored_pairs = scored_pairs

        if codebertscore_exc is not None:
            error_msg = f"{type(codebertscore_exc).__name__}: {codebertscore_exc}"
            print(f"CodeBERTScore failed: {error_msg}")
            codebertscore_runtime.status = "failed_partial" if scored_pairs > 0 else "failed"
            codebertscore_runtime.error = error_msg
            if codebertscore_fail_fast:
                raise RuntimeError(
                    "CodeBERTScore failed and --codebertscore-fail-fast is enabled. "
                    f"{error_msg}"
                ) from codebertscore_exc
        else:
            codebertscore_runtime.status = "success" if scored_pairs > 0 else "empty"
    else:
        out["metric_codebertscore"] = np.nan
        codebertscore_runtime.status = "excluded"
    return out, codebertscore_runtime, ruby_runtime


def compute_pair_metrics_legacy(
    data: pd.DataFrame,
    include_codebertscore: bool,
    bert_batch_size: int,
    codebertscore_model: str,
    codebertscore_num_layers: int,
) -> pd.DataFrame:
    """Legacy stub retained only to keep patch history readable."""
    out = data.copy()
    out["metric_rouge"] = [
        compute_rouge_metric(a, b) for a, b in zip(out["code_1"], out["code_2"], strict=False)
    ]
    return out


def choose_threshold_for_best_f1(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1_vals = (2 * precision[:-1] * recall[:-1]) / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    idx = int(np.nanargmax(f1_vals))
    return float(thresholds[idx]), float(f1_vals[idx])


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    if len(fpr) == 0:
        return float("nan")
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(idx, 0)
    return float(tpr[idx])


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    values: list[float] = []
    for _ in range(n_bootstrap):
        sample = rng.choice(idx, size=len(idx), replace=True)
        y_b = y_true[sample]
        if len(np.unique(y_b)) < 2:
            continue
        s_b = y_score[sample]
        values.append(float(metric_fn(y_b, s_b)))
    if not values:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_metric_subset(
    subset: pd.DataFrame,
    metric_name: str,
    bootstrap_samples: int,
    seed_base: int,
    seed_offset: int = 0,
) -> dict[str, float] | None:
    valid = subset[["labels", metric_name]].dropna()
    if valid.empty or valid["labels"].nunique() < 2:
        return None

    y_true = valid["labels"].to_numpy(dtype=int)
    y_score = valid[metric_name].to_numpy(dtype=float)
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))
    threshold, best_f1 = choose_threshold_for_best_f1(y_true, y_score)
    y_pred = (y_score >= threshold).astype(int)
    f1 = float(f1_score(y_true, y_pred))
    tpr05 = tpr_at_fpr(y_true, y_score, target_fpr=0.05)
    auroc_ci = bootstrap_ci(
        y_true,
        y_score,
        roc_auc_score,
        n_bootstrap=bootstrap_samples,
        seed=int(seed_base + 123 + seed_offset),
    )
    auprc_ci = bootstrap_ci(
        y_true,
        y_score,
        average_precision_score,
        n_bootstrap=bootstrap_samples,
        seed=int(seed_base + 321 + seed_offset),
    )
    return {
        "n_rows": int(len(valid)),
        "n_pos": int((valid["labels"] == 1).sum()),
        "n_neg": int((valid["labels"] == 0).sum()),
        "auroc": auroc,
        "auroc_ci_low": auroc_ci[0],
        "auroc_ci_high": auroc_ci[1],
        "auprc": auprc,
        "auprc_ci_low": auprc_ci[0],
        "auprc_ci_high": auprc_ci[1],
        "f1_best_threshold": f1,
        "best_threshold": threshold,
        "best_f1_from_pr_curve": best_f1,
        "tpr_at_fpr_0_05": tpr05,
    }


def evaluate_metrics(
    frame: pd.DataFrame,
    metric_names: list[str],
    bootstrap_samples: int,
    seed_base: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rows: list[dict] = []
    level_rows: list[dict] = []
    datasets = sorted(frame["dataset"].unique().tolist()) + ["all"]
    for ds_idx, dataset_name in enumerate(datasets):
        data = frame if dataset_name == "all" else frame[frame["dataset"] == dataset_name]
        for metric_idx, metric_name in enumerate(metric_names):
            result = evaluate_metric_subset(
                data,
                metric_name,
                bootstrap_samples,
                seed_base=seed_base,
                seed_offset=ds_idx * 1000 + metric_idx * 31,
            )
            if result is None:
                continue
            result.update({"dataset": dataset_name, "metric": metric_name})
            overall_rows.append(result)

        for lv_idx, level in enumerate(LEVELS):
            level_pos = data[(data["labels"] == 1) & (data["plag_level"] == level)]
            negatives = data[data["labels"] == 0]
            eval_data = pd.concat([level_pos, negatives], ignore_index=True)
            for metric_idx, metric_name in enumerate(metric_names):
                result = evaluate_metric_subset(
                    eval_data,
                    metric_name,
                    bootstrap_samples,
                    seed_base=seed_base,
                    seed_offset=50000 + ds_idx * 10000 + lv_idx * 1000 + metric_idx * 31,
                )
                if result is None:
                    continue
                result.update({"dataset": dataset_name, "metric": metric_name, "level": level})
                level_rows.append(result)
    return pd.DataFrame(overall_rows), pd.DataFrame(level_rows)


def compute_level_trend_stats(frame: pd.DataFrame, metric_names: list[str]) -> pd.DataFrame:
    plag = frame[(frame["labels"] == 1) & (frame["plag_level"].isin(LEVELS))].copy()
    plag["level_num"] = plag["plag_level"].map(LEVEL_TO_INT)

    rows: list[dict] = []
    for metric_name in metric_names:
        valid = plag[["level_num", metric_name]].dropna()
        if valid.empty:
            continue
        rho, rho_p = spearmanr(valid["level_num"], valid[metric_name])
        by_level = [valid.loc[valid["level_num"] == i, metric_name].to_numpy() for i in range(1, 7)]
        by_level = [arr for arr in by_level if len(arr) > 0]
        if len(by_level) >= 2:
            kw_stat, kw_p = kruskal(*by_level)
        else:
            kw_stat, kw_p = np.nan, np.nan
        rows.append(
            {
                "metric": metric_name,
                "n_rows": int(len(valid)),
                "spearman_rho": float(rho),
                "spearman_pvalue": float(rho_p),
                "kruskal_stat": float(kw_stat),
                "kruskal_pvalue": float(kw_p),
            }
        )
    return pd.DataFrame(rows)


def holm_adjusted_pvalues(pvalues: list[float]) -> list[float]:
    arr = np.asarray(pvalues, dtype=float)
    adjusted = np.full(arr.shape, np.nan, dtype=float)
    valid = np.isfinite(arr)
    if valid.sum() == 0:
        return adjusted.tolist()

    valid_indices = np.where(valid)[0]
    p = arr[valid]
    order = np.argsort(p)
    running_max = 0.0
    m = len(p)
    for rank, pos in enumerate(order):
        idx = valid_indices[pos]
        candidate = float((m - rank) * p[pos])
        running_max = max(running_max, candidate)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted.tolist()


def _build_metric_block_matrix(
    frame: pd.DataFrame,
    block_cols: list[str],
    metric_names: list[str],
    value_col: str,
) -> pd.DataFrame:
    cols = [*block_cols, "metric", value_col]
    data = frame.loc[:, cols].copy()
    data = data[data["metric"].isin(metric_names)]
    if data.empty:
        return pd.DataFrame()

    if len(block_cols) == 1:
        data["block_id"] = data[block_cols[0]].astype(str)
    else:
        data["block_id"] = data[block_cols].astype(str).agg("::".join, axis=1)

    matrix = data.pivot_table(index="block_id", columns="metric", values=value_col, aggfunc="mean")
    ordered_cols = [m for m in metric_names if m in matrix.columns]
    if not ordered_cols:
        return pd.DataFrame()
    matrix = matrix[ordered_cols]
    matrix = matrix.dropna(axis=0, how="any")
    return matrix


def compute_nonparametric_significance(
    overall_metrics: pd.DataFrame,
    level_metrics: pd.DataFrame,
    metric_names: list[str],
    value_col: str = "auroc",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    contexts: list[tuple[str, pd.DataFrame, list[str]]] = [
        (
            "dataset_overall",
            overall_metrics[overall_metrics["dataset"] != "all"].copy(),
            ["dataset"],
        ),
        (
            "pooled_levels",
            level_metrics[level_metrics["dataset"] == "all"].copy(),
            ["level"],
        ),
        (
            "dataset_level",
            level_metrics[level_metrics["dataset"] != "all"].copy(),
            ["dataset", "level"],
        ),
    ]

    friedman_rows: list[dict] = []
    wilcoxon_rows: list[dict] = []

    for context_name, frame, block_cols in contexts:
        matrix = _build_metric_block_matrix(
            frame=frame,
            block_cols=block_cols,
            metric_names=metric_names,
            value_col=value_col,
        )
        if matrix.empty:
            continue
        n_blocks = int(matrix.shape[0])
        n_metrics = int(matrix.shape[1])
        if n_blocks < 2 or n_metrics < 3:
            continue

        metric_order = list(matrix.columns)
        chi2, pvalue = friedmanchisquare(*[matrix[m].to_numpy(dtype=float) for m in metric_order])
        kendall_w = float(chi2 / (n_blocks * max(n_metrics - 1, 1)))
        friedman_rows.append(
            {
                "context": context_name,
                "value_col": value_col,
                "n_blocks": n_blocks,
                "n_metrics": n_metrics,
                "friedman_chi2": float(chi2),
                "pvalue": float(pvalue),
                "kendall_w": kendall_w,
            }
        )

        context_pair_rows: list[dict] = []
        for metric_a, metric_b in combinations(metric_order, 2):
            x = matrix[metric_a].to_numpy(dtype=float)
            y = matrix[metric_b].to_numpy(dtype=float)
            deltas = x - y
            if np.allclose(deltas, 0.0):
                stat, p_raw = 0.0, 1.0
            else:
                try:
                    stat, p_raw = wilcoxon(
                        x,
                        y,
                        zero_method="pratt",
                        correction=False,
                        alternative="two-sided",
                        mode="auto",
                    )
                except ValueError:
                    stat, p_raw = np.nan, np.nan
            context_pair_rows.append(
                {
                    "context": context_name,
                    "value_col": value_col,
                    "metric_a": metric_a,
                    "metric_b": metric_b,
                    "n_blocks": n_blocks,
                    "mean_delta_a_minus_b": float(np.mean(deltas)),
                    "median_delta_a_minus_b": float(np.median(deltas)),
                    "wilcoxon_stat": float(stat),
                    "pvalue_raw": float(p_raw),
                }
            )

        adjusted = holm_adjusted_pvalues([r["pvalue_raw"] for r in context_pair_rows])
        for row, p_adj in zip(context_pair_rows, adjusted, strict=False):
            row["pvalue_holm"] = float(p_adj)
            row["significant_0_05"] = bool(np.isfinite(p_adj) and p_adj < 0.05)
        wilcoxon_rows.extend(context_pair_rows)

    return pd.DataFrame(friedman_rows), pd.DataFrame(wilcoxon_rows)


def plot_dataset_composition(frame: pd.DataFrame, out_path: Path) -> None:
    plot_df = frame.copy()
    plot_df["level_plot"] = np.where(plot_df["labels"] == 0, "NONE", plot_df["plag_level"].fillna("UNKNOWN"))
    counts = (
        plot_df.groupby(["dataset", "level_plot"], dropna=False)
        .size()
        .reset_index(name="count")
        .pivot(index="dataset", columns="level_plot", values="count")
        .fillna(0)
    )
    order = ["NONE", "L1", "L2", "L3", "L4", "L5", "L6", "EM", "UNKNOWN"]
    counts = counts[[c for c in order if c in counts.columns]]
    ax = counts.plot(kind="bar", stacked=True, figsize=(12, 6), colormap="tab20")
    ax.set_ylabel("Pair count")
    ax.set_title("Dataset composition by assigned plagiarism level")
    ax.legend(title="Level", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_score_distributions(frame: pd.DataFrame, metrics: list[str], out_path: Path) -> None:
    rows = frame[(frame["labels"] == 1) & (frame["plag_level"].isin(LEVELS))].copy()
    rows = rows[["plag_level"] + metrics].dropna()
    melted = rows.melt(id_vars=["plag_level"], value_vars=metrics, var_name="metric", value_name="score")

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5), sharey=True)
    if len(metrics) == 1:
        axes = [axes]
    for ax, metric in zip(axes, metrics, strict=False):
        m = melted[melted["metric"] == metric]
        data = [m.loc[m["plag_level"] == level, "score"].to_numpy() for level in LEVELS]
        ax.boxplot(data, tick_labels=LEVELS, showfliers=False)
        ax.set_title(display_metric_name(metric))
        ax.set_xlabel("Plagiarism level")
    axes[0].set_ylabel("Metric score")
    fig.suptitle("Plagiarism pair score distributions by level")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_curves(frame: pd.DataFrame, metrics: list[str], out_dir: Path) -> None:
    valid_metrics = [m for m in metrics if m in frame.columns]

    plt.figure(figsize=(8, 6))
    for metric_name in valid_metrics:
        subset = frame[["labels", metric_name]].dropna()
        if subset["labels"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(subset["labels"], subset[metric_name])
        auc = roc_auc_score(subset["labels"], subset[metric_name])
        plt.plot(fpr, tpr, label=f"{display_metric_name(metric_name)} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves (all datasets pooled)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_overall.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 6))
    for metric_name in valid_metrics:
        subset = frame[["labels", metric_name]].dropna()
        if subset["labels"].nunique() < 2:
            continue
        precision, recall, _ = precision_recall_curve(subset["labels"], subset[metric_name])
        ap = average_precision_score(subset["labels"], subset[metric_name])
        plt.plot(recall, precision, label=f"{display_metric_name(metric_name)} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR curves (all datasets pooled)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "pr_overall.png", dpi=220)
    plt.close()


def plot_metric_level_heatmap(level_metrics: pd.DataFrame, out_path: Path) -> None:
    pooled = level_metrics[level_metrics["dataset"] == "all"]
    if pooled.empty:
        return
    table = pooled.pivot(index="metric", columns="level", values="auroc")
    table = table[[c for c in LEVELS if c in table.columns]]

    plt.figure(figsize=(10, 6))
    plt.imshow(table.values, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    plt.xticks(np.arange(table.shape[1]), table.columns)
    plt.yticks(np.arange(table.shape[0]), [display_metric_name(metric) for metric in table.index])
    plt.colorbar(label="AUROC")
    plt.title("Metric effectiveness across plagiarism levels (AUROC)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_tpr_at_fixed_fpr(frame: pd.DataFrame, metrics: list[str], out_path: Path, fpr_target: float = 0.05) -> None:
    neg = frame[frame["labels"] == 0]
    positives = frame[(frame["labels"] == 1) & (frame["plag_level"].isin(LEVELS))]
    if neg.empty or positives.empty:
        return

    plt.figure(figsize=(8, 6))
    for metric_name in metrics:
        if metric_name not in frame.columns:
            continue
        neg_scores = neg[metric_name].dropna().to_numpy(dtype=float)
        if len(neg_scores) == 0:
            continue
        threshold = np.quantile(neg_scores, 1 - fpr_target)
        x: list[int] = []
        y: list[float] = []
        for level in LEVELS:
            scores = positives.loc[positives["plag_level"] == level, metric_name].dropna().to_numpy(dtype=float)
            if len(scores) == 0:
                continue
            x.append(LEVEL_TO_INT[level])
            y.append(float(np.mean(scores >= threshold)))
        if x:
            plt.plot(x, y, marker="o", label=display_metric_name(metric_name))
    plt.xticks(range(1, 7), LEVELS)
    plt.ylim(0, 1)
    plt.xlabel("Plagiarism level")
    plt.ylabel(f"TPR at FPR={fpr_target:.2f}")
    plt.title("Detection rate by level at fixed false-positive rate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_forest(overall_metrics: pd.DataFrame, out_path: Path) -> None:
    pooled = overall_metrics[overall_metrics["dataset"] == "all"].copy()
    if pooled.empty:
        return
    pooled = pooled.sort_values("auroc", ascending=True)
    y = np.arange(len(pooled))
    x = pooled["auroc"].to_numpy(dtype=float)
    lo = pooled["auroc_ci_low"].to_numpy(dtype=float)
    hi = pooled["auroc_ci_high"].to_numpy(dtype=float)

    plt.figure(figsize=(10, 6))
    plt.errorbar(
        x,
        y,
        xerr=[x - lo, hi - x],
        fmt="o",
        capsize=3,
    )
    plt.yticks(y, [display_metric_name(metric) for metric in pooled["metric"]])
    plt.xlim(0.0, 1.0)
    plt.xlabel("AUROC (95% bootstrap CI)")
    plt.title("Overall metric comparison")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def labeling_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["dataset", "labels", "plag_level"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["dataset", "labels", "plag_level"])
    )


def codebleu_component_availability_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    datasets = sorted(frame["dataset"].dropna().unique().tolist()) + ["all"]
    for dataset_name in datasets:
        subset = frame if dataset_name == "all" else frame[frame["dataset"] == dataset_name]
        n_pairs = int(len(subset))
        if n_pairs == 0:
            continue
        default_series = pd.Series(np.nan, index=subset.index, dtype=float)
        n_codebleu_nan = int(
            pd.to_numeric(subset.get("metric_codebleu", default_series), errors="coerce").isna().sum()
        )
        n_missing_ngram = int(
            pd.to_numeric(subset.get("metric_codebleu_ngram", default_series), errors="coerce").isna().sum()
        )
        n_missing_weighted_ngram = int(
            pd.to_numeric(
                subset.get("metric_codebleu_weighted_ngram", default_series), errors="coerce"
            ).isna().sum()
        )
        n_missing_syntax = int(
            pd.to_numeric(subset.get("metric_codebleu_syntax", default_series), errors="coerce").isna().sum()
        )
        n_missing_dataflow = int(
            pd.to_numeric(subset.get("metric_codebleu_dataflow", default_series), errors="coerce").isna().sum()
        )
        n_complete_4_components = int(
            (
                pd.to_numeric(subset.get("metric_codebleu_n_components_used", default_series), errors="coerce")
                .fillna(0)
                .astype(int)
                >= 4
            ).sum()
        )
        rows.append(
            {
                "dataset": dataset_name,
                "n_pairs": n_pairs,
                "n_codebleu_nan": n_codebleu_nan,
                "n_missing_ngram": n_missing_ngram,
                "n_missing_weighted_ngram": n_missing_weighted_ngram,
                "n_missing_syntax": n_missing_syntax,
                "n_missing_dataflow": n_missing_dataflow,
                "n_complete_4_components": n_complete_4_components,
                "pct_missing_dataflow": float(n_missing_dataflow / max(n_pairs, 1)),
            }
        )
    return pd.DataFrame(rows)


def write_run_metadata(
    out_path: Path,
    seed: int,
    include_tsed: bool,
    include_codebertscore: bool,
    include_nlg_metrics: bool,
    external_runners: ExternalSimilarityRunners,
    external_workers: int,
    tsed_cache_stats: dict[str, object],
    codebertscore_cache_stats: dict[str, object],
    codebleu_only: bool,
    codebertscore_model: str,
    codebertscore_num_layers: int,
    codebertscore_requested_device: str,
    codebertscore_resolved_device: str | None,
    codebertscore_status: str,
    codebertscore_error: str | None,
    codebertscore_fail_fast: bool,
    codebertscore_max_length: int,
    preprocess_enabled: bool,
    preprocess_mode: str,
    remove_comments: bool,
    remove_imports: bool,
    strip_line_right_ws: bool,
    collapse_blank_lines: bool,
    bootstrap_samples: int,
    ruby_mode: str,
    metric_names: list[str],
    fusion_top3_metrics: list[str],
    fusion_min_valid_components: int,
    codebleu_missing_component_policy: str,
    codebleu_component_stats: dict[str, object],
    ruby_runtime: RubyRuntime,
) -> None:
    safe_codebleu_component_stats: dict[str, object] = {}
    for key, value in (codebleu_component_stats or {}).items():
        if isinstance(value, np.integer):
            safe_codebleu_component_stats[str(key)] = int(value)
        elif isinstance(value, np.floating):
            safe_codebleu_component_stats[str(key)] = float(value)
        else:
            safe_codebleu_component_stats[str(key)] = value
    notes = [
        f"Reported metrics in this run: {', '.join(display_metric_names(metric_names))}.",
        "ConPlag levels are taken directly from the plag_level column in the dataset files.",
        "CodeBLEU computed with lang='java'.",
        "CodeBLEU components are exported separately: ngram, weighted_ngram, syntax, dataflow.",
        "When one or more CodeBLEU components are unavailable, "
        f"aggregate behavior is controlled by policy={codebleu_missing_component_policy}.",
        f"Dolos availability: {external_runners.dolos_cmd is not None} ({external_runners.dolos_reason})",
        f"Dolos version: {external_runners.dolos_version}",
        f"JPlag availability: {external_runners.jplag_runner is not None} ({external_runners.jplag_reason})",
        f"JPlag version: {external_runners.jplag_version}",
    ]
    if str(ruby_mode) == RUBY_MODE_STRING_ONLY:
        notes.append("RUBY uses token-level normalized Levenshtein (tranx tokenizer) for deterministic compatibility.")
        notes.append("RUBY auto backend was disabled for this run.")
    else:
        notes.append("RUBY-string uses token-level normalized Levenshtein (tranx tokenizer) for deterministic compatibility.")
        notes.append("RUBY-auto uses the staged backend graph -> tree -> string on Java code.")
        notes.append(
            f"RUBY-auto backend availability: {bool(ruby_runtime.auto_backend_available)} "
            f"({ruby_runtime.auto_backend_reason})"
        )
    if ruby_runtime.auto_requested:
        notes.append(f"RUBY-auto context prepared: {bool(ruby_runtime.auto_context_ready)}.")
        if ruby_runtime.auto_mode_counts:
            mode_text = ", ".join(
                f"{k}={int(v)}" for k, v in sorted(ruby_runtime.auto_mode_counts.items())
            )
            notes.append(f"RUBY-auto mode usage counts: {mode_text}.")
    if tsed_cache_stats.get("path") is not None:
        notes.append(
            "TSED persistent cache: "
            f"path={tsed_cache_stats.get('path')}, "
            f"readonly={tsed_cache_stats.get('readonly')}, "
            f"loaded={tsed_cache_stats.get('entries_loaded')}, "
            f"final={tsed_cache_stats.get('entries_final')}, "
            f"hits={tsed_cache_stats.get('hits')}, "
            f"misses={tsed_cache_stats.get('misses')}."
        )
    else:
        notes.append("TSED persistent cache disabled.")
    if codebertscore_cache_stats.get("path") is not None:
        notes.append(
            "CodeBERTScore persistent cache: "
            f"path={codebertscore_cache_stats.get('path')}, "
            f"readonly={codebertscore_cache_stats.get('readonly')}, "
            f"loaded={codebertscore_cache_stats.get('entries_loaded')}, "
            f"final={codebertscore_cache_stats.get('entries_final')}, "
            f"hits={codebertscore_cache_stats.get('hits')}, "
            f"misses={codebertscore_cache_stats.get('misses')}."
        )
    else:
        notes.append("CodeBERTScore persistent cache disabled.")
    if include_tsed:
        notes.append("TSED is AST-based normalized tree-edit similarity (higher means structurally closer code).")
        notes.append("TSED availability: True (apted + tree-sitter-language-pack available.)")
    else:
        notes.append("TSED was excluded from this run.")
    if include_nlg_metrics:
        notes.append("NLG-style metrics (BLEU, METEOR, ROUGE, chrF) were computed and archived in archived_nlg_metrics.csv.")
    else:
        notes.append("NLG-style metrics (BLEU, METEOR, ROUGE, chrF) were excluded from main experiments.")
    if codebleu_only:
        notes.append("CodeBLEU-only mode enabled: other metrics were intentionally skipped.")
    if CODEBLEU_FAILURE_REASON is not None:
        notes.append(f"CodeBLEU failure reason: {CODEBLEU_FAILURE_REASON}")
    if CODEBLEU_DATAFLOW_FAILURE_REASON is not None:
        notes.append(f"CodeBLEU dataflow failure reason (first): {CODEBLEU_DATAFLOW_FAILURE_REASON}")
    if safe_codebleu_component_stats:
        notes.append(
            "CodeBLEU component availability (all datasets): "
            f"n_pairs={safe_codebleu_component_stats.get('n_pairs')}, "
            f"n_missing_dataflow={safe_codebleu_component_stats.get('n_missing_dataflow')}, "
            f"pct_missing_dataflow={safe_codebleu_component_stats.get('pct_missing_dataflow')}."
        )
    if include_codebertscore:
        notes.append(
            "CodeBERTScore uses "
            f"model={codebertscore_model}, num_layers={codebertscore_num_layers}, "
            f"requested_device={codebertscore_requested_device}, "
            f"resolved_device={codebertscore_resolved_device}, "
            f"status={codebertscore_status}, "
            f"max_length={int(codebertscore_max_length)}, "
            f"fail_fast={bool(codebertscore_fail_fast)}."
        )
        if codebertscore_error:
            notes.append(f"CodeBERTScore error: {codebertscore_error}")
    else:
        notes.append("CodeBERTScore was excluded from this run.")
    if preprocess_enabled:
        notes.append(
            "Preprocessing enabled: "
            f"mode={preprocess_mode}, remove_comments={remove_comments}, "
            f"remove_imports={remove_imports}, strip_line_right_ws={strip_line_right_ws}, "
            f"collapse_blank_lines={collapse_blank_lines}."
        )
        if external_runners.include_dolos or external_runners.include_jplag:
            notes.append("JPlag/Dolos are computed on raw code (preprocessing is not applied to external tools).")
    else:
        notes.append("Preprocessing disabled.")
    if fusion_top3_metrics:
        notes.append(
            "Fusion metric uses arithmetic mean of top-3 code metrics "
            f"with NaN-tolerant row-wise averaging and at least "
            f"{int(fusion_min_valid_components)} valid component(s): "
            f"{', '.join(display_metric_names(fusion_top3_metrics))}."
        )
    else:
        notes.append("Fusion metric unavailable (fewer than 3 valid code metrics).")

    payload = {
        "seed": int(seed),
        "include_codebertscore": include_codebertscore,
        "include_tsed": include_tsed,
        "include_nlg_metrics": include_nlg_metrics,
        "codebleu_only": bool(codebleu_only),
        "tsed_cache": tsed_cache_stats,
        "codebertscore_cache": codebertscore_cache_stats,
        "include_dolos": bool(external_runners.include_dolos),
        "include_jplag": bool(external_runners.include_jplag),
        "dolos_command": external_runners.dolos_cmd,
        "dolos_version": external_runners.dolos_version,
        "dolos_reason": external_runners.dolos_reason,
        "dolos_timeout_sec": int(external_runners.dolos_timeout_sec),
        "external_max_chars": int(external_runners.external_max_chars),
        "jplag_runner": external_runners.jplag_runner_desc,
        "jplag_version": external_runners.jplag_version,
        "jplag_reason": external_runners.jplag_reason,
        "jplag_timeout_sec": int(external_runners.jplag_timeout_sec),
        "jplag_min_tokens": int(external_runners.jplag_min_tokens),
        "external_workers": int(max(1, external_workers)),
        "codebertscore_model": codebertscore_model,
        "codebertscore_num_layers": codebertscore_num_layers,
        "codebertscore_device": codebertscore_requested_device,
        "codebertscore_requested_device": codebertscore_requested_device,
        "codebertscore_resolved_device": codebertscore_resolved_device,
        "codebertscore_status": codebertscore_status,
        "codebertscore_error": codebertscore_error,
        "codebertscore_fail_fast": bool(codebertscore_fail_fast),
        "codebertscore_max_length": int(codebertscore_max_length),
        "preprocess_enabled": bool(preprocess_enabled),
        "preprocess_mode": preprocess_mode,
        "remove_comments": bool(remove_comments),
        "remove_imports": bool(remove_imports),
        "strip_line_right_ws": bool(strip_line_right_ws),
        "collapse_blank_lines": bool(collapse_blank_lines),
        "bootstrap_samples": bootstrap_samples,
        "fusion_top3_metrics": fusion_top3_metrics,
        "fusion_top3_display_names": display_metric_names(fusion_top3_metrics),
        "fusion_min_valid_components": int(fusion_min_valid_components),
        "metric_columns": metric_names,
        "metric_display_names": display_metric_names(metric_names),
        "codebleu_missing_component_policy": codebleu_missing_component_policy,
        "codebleu_component_stats_all": safe_codebleu_component_stats,
        "codebleu_failure_reason": CODEBLEU_FAILURE_REASON,
        "codebleu_dataflow_failure_reason": CODEBLEU_DATAFLOW_FAILURE_REASON,
        "ruby_mode": str(ruby_mode),
        "ruby_metric_column": RUBY_STRING_METRIC_COL,
        "ruby_display_name": display_metric_name(RUBY_STRING_METRIC_COL),
        "notes": notes,
    }
    if ruby_runtime.auto_requested:
        payload["ruby_runtime"] = {
            "mode": RUBY_MODE_AUTO_AND_STRING,
            "auto_requested": bool(ruby_runtime.auto_requested),
            "auto_backend_available": bool(ruby_runtime.auto_backend_available),
            "auto_backend_reason": str(ruby_runtime.auto_backend_reason),
            "auto_context_ready": bool(ruby_runtime.auto_context_ready),
            "auto_mode_counts": {str(k): int(v) for k, v in ruby_runtime.auto_mode_counts.items()},
        }
    else:
        payload["ruby_runtime"] = {
            "mode": RUBY_MODE_STRING_ONLY,
            "metric_column": RUBY_STRING_METRIC_COL,
            "display_name": display_metric_name(RUBY_STRING_METRIC_COL),
        }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def select_metric_specs(frame: pd.DataFrame) -> list[MetricSpec]:
    candidates = [*CODE_FOCUSED_METRIC_COLS, *NLG_METRIC_COLS, "metric_fusion_top3"]
    seen: set[str] = set()
    ordered: list[str] = []
    for col in candidates:
        if col in seen:
            continue
        seen.add(col)
        ordered.append(col)
    return [MetricSpec(name=c) for c in ordered if c in frame.columns and frame[c].notna().any()]


def split_main_vs_archived_metrics(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    nlg_cols = [c for c in NLG_METRIC_COLS if c in frame.columns]
    main_df = frame.copy()

    key_cols = [c for c in ["row_id", "dataset", "split", "pair_key", "filename_1", "filename_2", "labels", "plag_level"] if c in frame.columns]
    archived_df = frame.loc[:, key_cols + nlg_cols].copy() if nlg_cols else pd.DataFrame(columns=key_cols)
    return main_df, archived_df


def select_fusion_top3_metrics(overall_metrics: pd.DataFrame, frame: pd.DataFrame) -> list[str]:
    if overall_metrics.empty:
        return []
    candidates = [m for m in FUSION_CODE_METRIC_CANDIDATES if m in frame.columns and frame[m].notna().any()]
    if RUBY_AUTO_METRIC_COL in candidates and RUBY_STRING_METRIC_COL in candidates:
        candidates = [m for m in candidates if m != RUBY_STRING_METRIC_COL]
    if not candidates:
        return []
    pooled = overall_metrics[(overall_metrics["dataset"] == "all") & (overall_metrics["metric"].isin(candidates))]
    pooled = pooled.sort_values("auroc", ascending=False)
    top3 = pooled["metric"].astype(str).tolist()[:3]
    return top3


def run_pipeline(
    dataset_root: Path,
    dataset_names: list[str],
    output_dir: Path,
    seed: int,
    include_tsed: bool,
    include_codebertscore: bool,
    include_nlg_metrics: bool,
    codebleu_only: bool,
    include_dolos: bool,
    include_jplag: bool,
    dolos_command: str,
    dolos_timeout_sec: int,
    external_max_chars: int,
    jplag_command: str,
    jplag_jar: Path | None,
    jplag_timeout_sec: int,
    jplag_min_tokens: int,
    tsed_cache_path: Path | None,
    tsed_cache_readonly: bool,
    codebertscore_cache_path: Path | None,
    codebertscore_cache_readonly: bool,
    external_workers: int,
    bert_batch_size: int,
    codebertscore_model: str,
    codebertscore_num_layers: int,
    codebertscore_device: str,
    codebertscore_fail_fast: bool,
    codebertscore_max_length: int,
    ruby_mode: str,
    codebleu_missing_component_policy: str,
    preprocess_enabled: bool,
    preprocess_mode: str,
    remove_comments: bool,
    remove_imports: bool,
    strip_line_right_ws: bool,
    collapse_blank_lines: bool,
    bootstrap_samples: int,
) -> None:
    ensure_dir(output_dir)
    set_global_seed(seed)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    ensure_dir(tables_dir)
    ensure_dir(figures_dir)

    print("Loading datasets...")
    raw = load_all_datasets(dataset_root, dataset_names=dataset_names)
    raw_external = raw.copy()

    if preprocess_enabled:
        print(
            "Applying preprocessing "
            f"(mode={preprocess_mode}, remove_comments={remove_comments}, "
            f"remove_imports={remove_imports}, strip_line_right_ws={strip_line_right_ws}, "
            f"collapse_blank_lines={collapse_blank_lines})..."
        )
        raw = raw.copy()
        raw["code_1"] = [
            preprocess_code_text(
                str(x or ""),
                language="java",
                remove_comments=remove_comments,
                remove_imports=remove_imports,
                strip_line_right_ws=strip_line_right_ws,
                collapse_blank_lines=collapse_blank_lines,
            )
            for x in raw["code_1"]
        ]
        raw["code_2"] = [
            preprocess_code_text(
                str(x or ""),
                language="java",
                remove_comments=remove_comments,
                remove_imports=remove_imports,
                strip_line_right_ws=strip_line_right_ws,
                collapse_blank_lines=collapse_blank_lines,
            )
            for x in raw["code_2"]
        ]

    print("Assigning plagiarism levels from dataset labels...")
    scored_levels = assign_levels_manual_only(raw)

    effective_include_dolos = bool(include_dolos and not codebleu_only)
    effective_include_jplag = bool(include_jplag and not codebleu_only)
    effective_include_tsed = bool(include_tsed and not codebleu_only)
    effective_include_codebertscore = bool(include_codebertscore and not codebleu_only)
    if effective_include_tsed:
        configure_tsed_persistent_cache(tsed_cache_path, readonly=bool(tsed_cache_readonly))
    else:
        configure_tsed_persistent_cache(None, readonly=False)
    if effective_include_codebertscore:
        configure_codebertscore_persistent_cache(
            codebertscore_cache_path,
            readonly=bool(codebertscore_cache_readonly),
        )
    else:
        configure_codebertscore_persistent_cache(None, readonly=False)

    external_runners = resolve_external_similarity_runners(
        include_dolos=effective_include_dolos,
        include_jplag=effective_include_jplag,
        dolos_command=dolos_command,
        dolos_timeout_sec=dolos_timeout_sec,
        external_max_chars=external_max_chars,
        jplag_command=jplag_command,
        jplag_jar=jplag_jar,
        jplag_timeout_sec=jplag_timeout_sec,
        jplag_min_tokens=jplag_min_tokens,
    )
    if effective_include_dolos:
        print(f"Dolos setup: {external_runners.dolos_reason}")
    if effective_include_jplag:
        print(f"JPlag setup: {external_runners.jplag_reason}")
    if codebleu_only:
        print("CodeBLEU-only mode enabled.")
    print(f"CodeBLEU missing-component policy: {codebleu_missing_component_policy}")

    print("Computing plagiarism metrics...")
    scored, codebertscore_runtime, ruby_runtime = compute_pair_metrics(
        scored_levels,
        include_tsed=effective_include_tsed,
        include_codebertscore=effective_include_codebertscore,
        include_nlg_metrics=bool(include_nlg_metrics and not codebleu_only),
        external_runners=external_runners,
        external_workers=max(1, int(external_workers)),
        codebleu_only=bool(codebleu_only),
        bert_batch_size=bert_batch_size,
        codebertscore_model=codebertscore_model,
        codebertscore_num_layers=codebertscore_num_layers,
        codebertscore_device=codebertscore_device,
        codebertscore_fail_fast=bool(codebertscore_fail_fast),
        codebertscore_max_length=codebertscore_max_length,
        ruby_mode=str(ruby_mode),
        codebleu_missing_component_policy=codebleu_missing_component_policy,
        external_code_left=raw_external["code_1"].astype(str).tolist(),
        external_code_right=raw_external["code_2"].astype(str).tolist(),
    )
    main_scored, archived_nlg = split_main_vs_archived_metrics(scored)

    metric_specs = select_metric_specs(main_scored)
    metric_names = [m.name for m in metric_specs]
    codebleu_component_metrics = [
        c for c in CODEBLEU_COMPONENT_COLS if c in main_scored.columns and main_scored[c].notna().any()
    ]

    print("Evaluating metrics...")
    overall_metrics_base, level_metrics_base = evaluate_metrics(
        main_scored,
        metric_names=metric_names,
        bootstrap_samples=bootstrap_samples,
        seed_base=seed,
    )
    fusion_top3_metrics = select_fusion_top3_metrics(overall_metrics_base, main_scored)
    if len(fusion_top3_metrics) >= 3:
        fusion_frame = main_scored[fusion_top3_metrics].apply(pd.to_numeric, errors="coerce")
        valid_components = fusion_frame.notna().sum(axis=1)
        main_scored["metric_fusion_top3"] = fusion_frame.mean(axis=1, skipna=True)
        main_scored.loc[valid_components < int(FUSION_MIN_VALID_COMPONENTS), "metric_fusion_top3"] = np.nan
        main_scored["metric_fusion_top3_n_valid"] = valid_components.astype(int)
        print(
            "Fusion top-3 coverage: "
            f"{int((valid_components >= int(FUSION_MIN_VALID_COMPONENTS)).sum())}/{int(len(valid_components))} "
            f"rows have at least {int(FUSION_MIN_VALID_COMPONENTS)} valid component(s).",
            flush=True,
        )
        metric_specs = select_metric_specs(main_scored)
        metric_names = [m.name for m in metric_specs]
    else:
        main_scored["metric_fusion_top3"] = np.nan
        main_scored["metric_fusion_top3_n_valid"] = 0
        fusion_top3_metrics = []

    overall_metrics, level_metrics = evaluate_metrics(
        main_scored,
        metric_names=metric_names,
        bootstrap_samples=bootstrap_samples,
        seed_base=seed,
    )
    level_trends = compute_level_trend_stats(main_scored, metric_names)
    component_overall_metrics, component_level_metrics = evaluate_metrics(
        main_scored,
        metric_names=codebleu_component_metrics,
        bootstrap_samples=bootstrap_samples,
        seed_base=seed,
    )
    component_level_trends = compute_level_trend_stats(main_scored, codebleu_component_metrics)
    friedman_tests_auroc, wilcoxon_posthoc_auroc = compute_nonparametric_significance(
        overall_metrics=overall_metrics,
        level_metrics=level_metrics,
        metric_names=metric_names,
        value_col="auroc",
    )
    friedman_tests_auprc, wilcoxon_posthoc_auprc = compute_nonparametric_significance(
        overall_metrics=overall_metrics,
        level_metrics=level_metrics,
        metric_names=metric_names,
        value_col="auprc",
    )
    friedman_tests = pd.concat([friedman_tests_auroc, friedman_tests_auprc], ignore_index=True)
    wilcoxon_posthoc = pd.concat([wilcoxon_posthoc_auroc, wilcoxon_posthoc_auprc], ignore_index=True)

    print("Writing artifacts...")
    main_scored.to_csv(output_dir / "full_pairs_labeled_metrics.csv", index=False)
    archived_nlg.to_csv(output_dir / "archived_nlg_metrics.csv", index=False)
    for dataset_name in ["conplag1", "conplag2", "irplag"]:
        subset = main_scored[main_scored["dataset"] == dataset_name]
        subset.to_csv(output_dir / f"{dataset_name}_full_labeled_metrics.csv", index=False)
    if effective_include_tsed:
        save_tsed_persistent_cache()
    if effective_include_codebertscore:
        save_codebertscore_persistent_cache()

    labeling_summary(main_scored).to_csv(tables_dir / "labeling_summary.csv", index=False)
    codebleu_component_summary = codebleu_component_availability_summary(main_scored)
    codebleu_component_summary.to_csv(tables_dir / "codebleu_component_availability.csv", index=False)
    humanize_metric_fields(overall_metrics).to_csv(tables_dir / "overall_metrics.csv", index=False)
    humanize_metric_fields(level_metrics).to_csv(tables_dir / "level_metrics.csv", index=False)
    humanize_metric_fields(level_trends).to_csv(tables_dir / "level_trend_stats.csv", index=False)
    humanize_metric_fields(component_overall_metrics).to_csv(
        tables_dir / "codebleu_components_overall_metrics.csv",
        index=False,
    )
    humanize_metric_fields(component_level_metrics).to_csv(
        tables_dir / "codebleu_components_level_metrics.csv",
        index=False,
    )
    humanize_metric_fields(component_level_trends).to_csv(
        tables_dir / "codebleu_components_level_trend_stats.csv",
        index=False,
    )
    if str(ruby_mode) != RUBY_MODE_STRING_ONLY and RUBY_AUTO_MODE_COL in main_scored.columns:
        ruby_mode_counts = (
            main_scored[RUBY_AUTO_MODE_COL].fillna("missing").astype(str).value_counts(dropna=False).to_dict()
        )
        ruby_mode_rows = [
            {
                "mode": str(mode),
                "count": int(count),
                "pct_rows": float(count / max(len(main_scored), 1)),
            }
            for mode, count in sorted(ruby_mode_counts.items(), key=lambda x: x[0])
        ]
        pd.DataFrame(ruby_mode_rows, columns=["mode", "count", "pct_rows"]).to_csv(
            tables_dir / "ruby_auto_mode_usage.csv",
            index=False,
        )
    humanize_metric_fields(
        pd.DataFrame(
        {
            "fusion_metric": ["metric_fusion_top3"],
            "top3_source_metrics": [",".join(fusion_top3_metrics)],
            "available": [bool(fusion_top3_metrics)],
            "min_valid_components": [int(FUSION_MIN_VALID_COMPONENTS)],
            "rows_meeting_min_valid": [
                int((pd.to_numeric(main_scored.get("metric_fusion_top3_n_valid", pd.Series(dtype=float)), errors="coerce") >= int(FUSION_MIN_VALID_COMPONENTS)).sum())
            ],
            "rows_total": [int(len(main_scored))],
        }
        )
    ).to_csv(tables_dir / "fusion_top3_selection.csv", index=False)
    tsed_cache_stats = tsed_persistent_cache_stats()
    codebertscore_cache_stats = codebertscore_persistent_cache_stats()
    pd.DataFrame([tsed_cache_stats]).to_csv(tables_dir / "tsed_cache_stats.csv", index=False)
    pd.DataFrame([codebertscore_cache_stats]).to_csv(
        tables_dir / "codebertscore_cache_stats.csv",
        index=False,
    )
    humanize_metric_fields(friedman_tests).to_csv(tables_dir / "friedman_tests.csv", index=False)
    humanize_metric_fields(wilcoxon_posthoc).to_csv(tables_dir / "wilcoxon_posthoc.csv", index=False)
    write_run_metadata(
        output_dir / "run_metadata.json",
        seed=seed,
        include_tsed=effective_include_tsed,
        include_codebertscore=effective_include_codebertscore,
        include_nlg_metrics=bool(include_nlg_metrics and not codebleu_only),
        external_runners=external_runners,
        external_workers=max(1, int(external_workers)),
        tsed_cache_stats=tsed_cache_stats,
        codebertscore_cache_stats=codebertscore_cache_stats,
        codebleu_only=bool(codebleu_only),
        codebertscore_model=codebertscore_model,
        codebertscore_num_layers=codebertscore_num_layers,
        codebertscore_requested_device=codebertscore_device,
        codebertscore_resolved_device=codebertscore_runtime.resolved_device,
        codebertscore_status=codebertscore_runtime.status,
        codebertscore_error=codebertscore_runtime.error,
        codebertscore_fail_fast=bool(codebertscore_fail_fast),
        codebertscore_max_length=codebertscore_max_length,
        preprocess_enabled=preprocess_enabled,
        preprocess_mode=preprocess_mode,
        remove_comments=remove_comments,
        remove_imports=remove_imports,
        strip_line_right_ws=strip_line_right_ws,
        collapse_blank_lines=collapse_blank_lines,
        bootstrap_samples=bootstrap_samples,
        ruby_mode=str(ruby_mode),
        metric_names=metric_names,
        fusion_top3_metrics=fusion_top3_metrics,
        fusion_min_valid_components=int(FUSION_MIN_VALID_COMPONENTS),
        codebleu_missing_component_policy=str(codebleu_missing_component_policy),
        codebleu_component_stats=(
            codebleu_component_summary[codebleu_component_summary["dataset"] == "all"]
            .iloc[0]
            .to_dict()
            if not codebleu_component_summary.empty
            and (codebleu_component_summary["dataset"] == "all").any()
            else {}
        ),
        ruby_runtime=ruby_runtime,
    )
    if effective_include_tsed:
        print(
            "TSED cache summary: "
            f"hits={tsed_cache_stats.get('hits')}, "
            f"misses={tsed_cache_stats.get('misses')}, "
            f"entries={tsed_cache_stats.get('entries_final')}.",
            flush=True,
        )
    if effective_include_codebertscore:
        print(
            "CodeBERTScore cache summary: "
            f"hits={codebertscore_cache_stats.get('hits')}, "
            f"misses={codebertscore_cache_stats.get('misses')}, "
            f"entries={codebertscore_cache_stats.get('entries_final')}.",
            flush=True,
        )

    print("Generating figures...")
    plot_dataset_composition(main_scored, figures_dir / "dataset_composition.png")
    metric_for_dist = metric_names.copy()
    metric_for_dist = [m for m in metric_for_dist if main_scored[m].notna().any()]
    if metric_for_dist:
        plot_score_distributions(main_scored, metric_for_dist, figures_dir / "score_distributions_by_level.png")
    plot_curves(main_scored, metric_names, figures_dir)
    plot_metric_level_heatmap(level_metrics, figures_dir / "metric_level_heatmap.png")
    plot_tpr_at_fixed_fpr(main_scored, metric_names, figures_dir / "tpr_at_fixed_fpr.png")
    plot_forest(overall_metrics, figures_dir / "overall_forest_auroc.png")
    print(f"Done. Outputs are in: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="L1-L6 plagiarism metric study pipeline")
    parser.add_argument("--dataset-root", type=Path, default=PACKAGE_ROOT / "dataset")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["conplag1", "conplag2", "irplag"],
        help="Dataset names to load from dataset-root (e.g., conplag1 conplag2 irplag progpedia19).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/scores"))
    parser.add_argument(
        "--preprocess",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply preprocessing to code_1/code_2 before metric computation.",
    )
    parser.add_argument(
        "--preprocess-mode",
        choices=["none", "synsem_basic"],
        default="none",
        help="Named preprocessing profile.",
    )
    parser.add_argument("--remove-comments", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--remove-imports", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strip-line-right-ws", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--collapse-blank-lines", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--include-nlg-metrics",
        action="store_true",
        help="Also compute BLEU/METEOR/ROUGE/chrF and archive them separately.",
    )
    parser.add_argument("--skip-tsed", action="store_true")
    parser.add_argument("--skip-codebertscore", action="store_true")
    parser.add_argument("--codebleu-only", action="store_true")
    parser.add_argument("--skip-dolos", action="store_true")
    parser.add_argument("--skip-jplag", action="store_true")
    parser.add_argument("--dolos-command", type=str, default="dolos")
    parser.add_argument("--dolos-timeout-sec", type=int, default=20)
    parser.add_argument("--external-max-chars", type=int, default=12000)
    parser.add_argument(
        "--tsed-cache-path",
        type=Path,
        default=Path("work/cache/tsed_cache.pkl"),
        help="Persistent cache file for TSED pair similarities.",
    )
    parser.add_argument(
        "--tsed-cache-readonly",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load TSED cache but do not modify/save it.",
    )
    parser.add_argument(
        "--codebertscore-cache-path",
        type=Path,
        default=Path("work/cache/codebertscore_cache.pkl"),
        help="Persistent cache file for CodeBERTScore pair scores.",
    )
    parser.add_argument(
        "--codebertscore-cache-readonly",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load CodeBERTScore cache but do not modify/save it.",
    )
    parser.add_argument("--jplag-command", type=str, default="jplag")
    parser.add_argument("--jplag-jar", type=Path, default=None)
    parser.add_argument("--jplag-timeout-sec", type=int, default=30)
    parser.add_argument("--jplag-min-tokens", type=int, default=3)
    parser.add_argument("--external-workers", type=int, default=4)
    parser.add_argument("--bert-batch-size", type=int, default=8)
    parser.add_argument("--codebertscore-model", type=str, default="microsoft/codebert-base")
    parser.add_argument("--codebertscore-num-layers", type=int, default=12)
    parser.add_argument(
        "--codebertscore-device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for CodeBERTScore model inference.",
    )
    parser.add_argument(
        "--codebertscore-max-length",
        type=int,
        default=512,
        help="If >0, override tokenizer.model_max_length for CodeBERTScore tokenization.",
    )
    parser.add_argument(
        "--codebertscore-fail-fast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If true, abort the run when CodeBERTScore initialization/scoring fails.",
    )
    parser.add_argument(
        "--ruby-mode",
        type=str,
        default=RUBY_MODE_STRING_ONLY,
        choices=[RUBY_MODE_AUTO_AND_STRING, RUBY_MODE_STRING_ONLY],
        help="Whether to compute RUBY-auto alongside RUBY or keep only the deterministic RUBY string metric.",
    )
    parser.add_argument(
        "--codebleu-missing-component-policy",
        type=str,
        default="renormalize_available",
        choices=["renormalize_available", "zero_missing", "drop_missing"],
        help=(
            "How to aggregate CodeBLEU when some components are missing. "
            "renormalize_available reweights available components; "
            "zero_missing imputes missing components as 0 under original weights; "
            "drop_missing outputs NaN unless all 4 components are present."
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42, help="Global seed for reproducible runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_names = [str(x).strip() for x in args.datasets if str(x).strip()]
    if not dataset_names:
        raise ValueError("--datasets cannot be empty.")
    include_tsed = not args.skip_tsed
    include_codebertscore = not args.skip_codebertscore
    include_nlg_metrics = bool(args.include_nlg_metrics)
    codebleu_only = bool(args.codebleu_only)
    include_dolos = not args.skip_dolos
    include_jplag = not args.skip_jplag
    preprocess_enabled = bool(args.preprocess or args.preprocess_mode != "none")
    remove_comments = bool(args.remove_comments)
    remove_imports = bool(args.remove_imports)
    strip_line_right_ws = bool(args.strip_line_right_ws)
    collapse_blank_lines = bool(args.collapse_blank_lines)
    if args.preprocess_mode == "synsem_basic":
        preprocess_enabled = True
        remove_comments = True
        remove_imports = True
        strip_line_right_ws = True
        collapse_blank_lines = True
    run_pipeline(
        dataset_root=args.dataset_root,
        dataset_names=dataset_names,
        output_dir=args.output_dir,
        seed=int(args.seed),
        include_tsed=include_tsed,
        include_codebertscore=include_codebertscore,
        include_nlg_metrics=include_nlg_metrics,
        codebleu_only=codebleu_only,
        include_dolos=include_dolos,
        include_jplag=include_jplag,
        dolos_command=str(args.dolos_command),
        dolos_timeout_sec=max(5, int(args.dolos_timeout_sec)),
        external_max_chars=max(500, int(args.external_max_chars)),
        tsed_cache_path=args.tsed_cache_path,
        tsed_cache_readonly=bool(args.tsed_cache_readonly),
        jplag_command=str(args.jplag_command),
        jplag_jar=args.jplag_jar,
        jplag_timeout_sec=max(5, int(args.jplag_timeout_sec)),
        jplag_min_tokens=max(1, int(args.jplag_min_tokens)),
        external_workers=max(1, int(args.external_workers)),
        bert_batch_size=max(1, int(args.bert_batch_size)),
        codebertscore_model=args.codebertscore_model,
        codebertscore_num_layers=max(1, int(args.codebertscore_num_layers)),
        codebertscore_device=str(args.codebertscore_device),
        codebertscore_fail_fast=bool(args.codebertscore_fail_fast),
        codebertscore_max_length=max(0, int(args.codebertscore_max_length)),
        ruby_mode=str(args.ruby_mode),
        codebleu_missing_component_policy=str(args.codebleu_missing_component_policy),
        codebertscore_cache_path=args.codebertscore_cache_path,
        codebertscore_cache_readonly=bool(args.codebertscore_cache_readonly),
        preprocess_enabled=preprocess_enabled,
        preprocess_mode=str(args.preprocess_mode),
        remove_comments=remove_comments,
        remove_imports=remove_imports,
        strip_line_right_ws=strip_line_right_ws,
        collapse_blank_lines=collapse_blank_lines,
        bootstrap_samples=max(10, int(args.bootstrap_samples)),
    )


if __name__ == "__main__":
    main()
