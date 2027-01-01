"""Reproducible loaders for public multi-register, LLM-contamination, and cross-lingual corpora."""

from __future__ import annotations

import importlib
import json
import os
import re
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from idiolect.stylometry import RegisterName

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_WIKI_LINK_RE = re.compile(r"\[\[([^|\]]+\|)?([^\]]+)\]\]")
_WIKI_HEADING_RE = re.compile(r"==+[^=]+==+")
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]{1,300}\}\}")

_CROSSNEWS_TEST_PARQUET_URL = (
    "https://huggingface.co/datasets/gabrielloiseau/CROSSNEWS/"
    "resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
)
_MAGE_TEST_PARQUET_URL = (
    "https://huggingface.co/datasets/yaful/MAGE/"
    "resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
)
_BEEMO_TRAIN_PARQUET_URL = (
    "https://huggingface.co/datasets/toloka/beemo/"
    "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
_MAC_EN_PARQUET_API = "https://datasets-server.huggingface.co/parquet?dataset=gabrielloiseau/million-authors-corpus-en"
_AUTHBENCH_DEV_URL = (
    "https://huggingface.co/datasets/MaoXun/AuthBench/resolve/main/dev/documents.jsonl"
)
_AUTHBENCH_TEST_URL = (
    "https://huggingface.co/datasets/MaoXun/AuthBench/resolve/main/test/documents.jsonl"
)


@dataclass(frozen=True, slots=True)
class MultiRegisterCorpus:
    """Normalized multi-register human authorship corpus keyed by author and register."""

    name: str
    registers: tuple[RegisterName, ...]
    by_author: dict[str, dict[RegisterName, tuple[str, ...]]]


def default_cache_dir() -> Path:
    """Return the local cache directory for downloaded public corpora."""
    override = os.environ.get("IDIOLECT_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".cache" / "idiolect" / "corpora"


def _ensure_file(url: str, dest: Path) -> Path:
    if not url.startswith("https://"):
        msg = f"Refusing non-HTTPS corpus URL: {url}"
        raise ValueError(msg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310
    tmp.replace(dest)
    return dest


def _read_parquet_rows(path: Path, columns: list[str] | None = None) -> list[dict[str, Any]]:
    try:
        pq = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        msg = "pyarrow is required to read Parquet corpora; run `uv sync --extra corpora`."
        raise RuntimeError(msg) from exc
    table = pq.read_table(path, columns=columns)
    return table.to_pylist()


def load_crossnews(
    cache_dir: Path | None = None,
    *,
    min_words: int = 10,
    min_per_register: int = 12,
) -> MultiRegisterCorpus:
    """Load gabrielloiseau/CROSSNEWS test split mapping Tweet->chat and Article->academic-essay."""
    root = cache_dir or default_cache_dir()
    parquet_path = _ensure_file(_CROSSNEWS_TEST_PARQUET_URL, root / "crossnews" / "test.parquet")
    rows = _read_parquet_rows(parquet_path, columns=["author", "genre", "text"])

    grouped: dict[str, dict[RegisterName, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        author = str(row.get("author") or "").strip()
        genre = str(row.get("genre") or "").strip()
        raw = str(row.get("text") or "")
        if not author:
            continue
        reg: RegisterName | None = (
            "chat" if genre == "Tweet" else ("academic-essay" if genre == "Article" else None)
        )
        if reg is None:
            continue
        cleaned = _URL_RE.sub(" ", raw).strip()
        if len(cleaned.split()) >= min_words:
            grouped[author][reg].append(cleaned)

    eligible: dict[str, dict[RegisterName, tuple[str, ...]]] = {}
    for author in sorted(grouped):
        regs = grouped[author]
        if len(regs.get("chat", ())) >= min_per_register and (
            len(regs.get("academic-essay", ())) >= min_per_register
        ):
            eligible[author] = {
                "chat": tuple(regs["chat"]),
                "academic-essay": tuple(regs["academic-essay"]),
            }

    return MultiRegisterCorpus(
        name="CROSSNEWS (Ma et al., AAAI 2025)",
        registers=("chat", "academic-essay"),
        by_author=eligible,
    )


def _clean_wiki_text(raw: str) -> str:
    text = _WIKI_TEMPLATE_RE.sub(" ", raw)
    text = _WIKI_LINK_RE.sub(r"\2", text)
    text = _WIKI_HEADING_RE.sub(" ", text)
    return _URL_RE.sub(" ", text).strip()


def load_mac_en(
    cache_dir: Path | None = None,
    *,
    shards: int = 2,
    min_words: int = 15,
    min_per_register: int = 6,
) -> MultiRegisterCorpus:
    """Load gabrielloiseau/million-authors-corpus-en mapping talk->chat and ns0->academic-essay."""
    root = cache_dir or default_cache_dir()
    mac_dir = root / "mac_en"
    local_shards = sorted(mac_dir.glob("*.parquet"))
    if len(local_shards) < shards:
        with urllib.request.urlopen(_MAC_EN_PARQUET_API, timeout=20) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        for idx, item in enumerate(meta.get("parquet_files", [])[:shards]):
            _ensure_file(str(item["url"]), mac_dir / f"{idx:04d}.parquet")
        local_shards = sorted(mac_dir.glob("*.parquet"))

    grouped: dict[str, dict[RegisterName, list[str]]] = defaultdict(lambda: defaultdict(list))
    for shard_path in local_shards[:shards]:
        rows = _read_parquet_rows(shard_path, columns=["user_text", "page_namespace", "new_text"])
        for row in rows:
            user = str(row.get("user_text") or "").strip()
            if not user or "bot" in user.lower() or "script" in user.lower():
                continue
            ns = row.get("page_namespace")
            reg: RegisterName | None = (
                "academic-essay" if ns == 0 else ("chat" if ns in (1, 3, 5) else None)
            )
            if reg is None:
                continue
            cleaned = _clean_wiki_text(str(row.get("new_text") or ""))
            if len(cleaned.split()) >= min_words:
                grouped[user][reg].append(cleaned)

    eligible: dict[str, dict[RegisterName, tuple[str, ...]]] = {}
    for author in sorted(grouped):
        regs = grouped[author]
        if len(regs.get("chat", ())) >= min_per_register and (
            len(regs.get("academic-essay", ())) >= min_per_register
        ):
            eligible[author] = {
                "chat": tuple(regs["chat"]),
                "academic-essay": tuple(regs["academic-essay"]),
            }

    return MultiRegisterCorpus(
        name="MAC-en (Israeli et al., ACL 2025)",
        registers=("chat", "academic-essay"),
        by_author=eligible,
    )


def load_mage_contamination(
    cache_dir: Path | None = None,
    *,
    min_words: int = 15,
) -> dict[str, tuple[str, ...]]:
    """Load real non-template LLM generations and paraphrases from yaful/MAGE test split."""
    root = cache_dir or default_cache_dir()
    parquet_path = _ensure_file(_MAGE_TEST_PARQUET_URL, root / "mage" / "test.parquet")
    rows = _read_parquet_rows(parquet_path, columns=["text", "label", "src"])

    pools: dict[str, list[str]] = {
        "mage_chat": [],
        "mage_gpt4_news": [],
        "mage_para_news": [],
    }
    chat_srcs = {
        "tldr_machine_specified_gpt-3.5-trubo",
        "cmv_machine_specified_gpt-3.5-trubo",
        "dialogsum_gpt4",
    }
    for row in rows:
        txt = str(row.get("text") or "").strip()
        src = str(row.get("src") or "")
        if len(txt.split()) < min_words:
            continue
        if src in chat_srcs:
            pools["mage_chat"].append(txt)
        elif src == "cnn_gpt4":
            pools["mage_gpt4_news"].append(txt)
        elif src == "cnn_human_para":
            pools["mage_para_news"].append(txt)

    return {k: tuple(v) for k, v in pools.items()}


def load_beemo_contamination(
    cache_dir: Path | None = None,
    *,
    min_words: int = 15,
) -> dict[str, tuple[str, ...]]:
    """Load instruction-tuned LLM and GPT-4o/Llama-3.1-70B edited outputs from toloka/beemo."""
    root = cache_dir or default_cache_dir()
    parquet_path = _ensure_file(_BEEMO_TRAIN_PARQUET_URL, root / "beemo" / "train.parquet")
    rows = _read_parquet_rows(parquet_path, columns=["model_output"])
    model_outputs = [
        str(row.get("model_output") or "").strip()
        for row in rows
        if len(str(row.get("model_output") or "").split()) >= min_words
    ]
    return {"beemo_llm": tuple(model_outputs)}


def load_authbench_crosslingual(
    cache_dir: Path | None = None,
    *,
    min_words: int = 12,
    min_authors_per_pair: int = 15,
) -> dict[tuple[str, str], dict[str, tuple[str, str]]]:
    """Load bilingual authors from MaoXun/AuthBench dev+test writing in (L1, en) pairs."""
    root = cache_dir or default_cache_dir()
    dev_path = _ensure_file(_AUTHBENCH_DEV_URL, root / "authbench" / "dev_documents.jsonl")
    test_path = _ensure_file(_AUTHBENCH_TEST_URL, root / "authbench" / "test_documents.jsonl")

    by_author: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in (dev_path, test_path):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                txt = _URL_RE.sub(" ", str(row.get("content") or "")).strip()
                if len(txt.split()) >= min_words:
                    by_author[str(row["author_id"])][str(row["lang"])].append(txt)

    by_pair: dict[tuple[str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
    for author_id, langs in by_author.items():
        if "en" not in langs:
            continue
        en_text = langs["en"][0]
        for lang, texts in langs.items():
            if lang == "en":
                continue
            by_pair[(lang, "en")][author_id] = (texts[0], en_text)

    return {
        pair: authors
        for pair, authors in sorted(by_pair.items())
        if len(authors) >= min_authors_per_pair
    }
