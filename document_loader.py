"""
document_loader.py — يستخرج نصاً من .txt, .pdf, .docx بواجهة موحدة.
"""

from __future__ import annotations

from pathlib import Path


class UnsupportedFileType(ValueError):
    pass


def load_document(path: str | Path) -> str:
    """يقرأ أي ملف مدعوم ويُرجع نصه الخام."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"الملف غير موجود: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _load_txt(path)
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    raise UnsupportedFileType(
        f"نوع الملف غير مدعوم: {suffix} — المدعوم حالياً: .txt, .pdf, .docx"
    )


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError(
            f"لم يُستخرج أي نص من {path.name} — قد يكون PDF ممسوحاً ضوئياً (صورة) بدون طبقة نصية."
        )
    return text


def _load_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs).strip()
    if not text:
        raise ValueError(f"لم يُستخرج أي نص من {path.name} — الملف فارغ على ما يبدو.")
    return text
