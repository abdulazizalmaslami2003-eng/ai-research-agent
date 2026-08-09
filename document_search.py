"""
document_search.py — بحث بسيط بالكلمات المفتاحية داخل مجلد مستندات محلي.
يُستخدم كأداة حقيقية (tool) يستدعيها الوكيل، لا مجرد اقتراح نظري.
"""

from __future__ import annotations

import re
from pathlib import Path

from document_loader import load_document, UnsupportedFileType

SUPPORTED_SUFFIXES = {".txt", ".pdf", ".docx"}


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[\w\u0600-\u06FF]+", text.lower()))


def search_related_documents(
    query: str, corpus_dir: str | Path, exclude: str | None = None, top_k: int = 2
) -> list[dict]:
    """
    يبحث عن أكثر top_k مستندات صلة بالاستعلام داخل corpus_dir (تشابه بسيط بعدد
    الكلمات المشتركة). يُرجع قائمة {filename, score, snippet}.
    """
    corpus_dir = Path(corpus_dir)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    results = []
    for file_path in sorted(corpus_dir.iterdir()):
        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if exclude and file_path.name == exclude:
            continue
        try:
            text = load_document(file_path)
        except (UnsupportedFileType, ValueError, FileNotFoundError):
            continue

        doc_tokens = _tokenize(text)
        overlap = query_tokens & doc_tokens
        if not overlap:
            continue

        score = len(overlap) / len(query_tokens)
        snippet = text[:150].replace("\n", " ").strip()
        results.append({"filename": file_path.name, "score": round(score, 2), "snippet": snippet})

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]
