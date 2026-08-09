"""
agent.py — AI Research Agent (agentic, multi-turn tool use)

وكيل ذكاء اصطناعي حقيقي (agentic): يستخدم Claude API مع أداة (tool) فعلية
لتصنيف أولوية المستند قبل إنتاج الملخص والإجراء المقترح — لا مجرد استدعاء
واحد للنموذج، بل حلقة agent كاملة (tool call -> tool result -> final answer).

الاستخدام:
    python agent.py --file sample_documents/membership_form_instructions.txt
    python agent.py --text "نص المستند هنا"
    python agent.py --file some.txt --dry-run

يتطلب: pip install -r requirements.txt
ومتغير بيئة ANTHROPIC_API_KEY (أو ملف .env — انظر .env.example)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from document_loader import load_document, UnsupportedFileType

logger = logging.getLogger("ai_research_agent")

MODEL = "claude-sonnet-4-6"
MAX_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 2

SYSTEM_PROMPT = """أنت وكيل بحث وتلخيص لمستندات جمعية طلابية (YSA).

لديك أداتان:
1) flag_priority — صنّف أولوية المستند (urgent/normal/low) مع سبب. استخدمها دائماً أول خطوة.
2) search_related_documents — ابحث عن سياق من مستندات سابقة قد يغيّر فهمك للمستند
   الحالي. استخدمها فقط إن شككت أن هناك قراراً أو محضراً سابقاً متعلقاً بنفس الموضوع؛
   تجاهلها إن كان المستند واضحاً ومكتفياً بذاته.

بعد الانتهاء من استخدام الأدوات اللازمة (أداة واحدة أو أداتان، حسب الحاجة فقط)،
قدّم إجابتك النهائية بصيغة JSON فقط (بدون أي نص إضافي قبلها أو بعدها):
{"summary": "...", "suggested_action": "...", "confidence": "high|medium|low"}

قواعد صارمة:
- لا تخترع تفاصيل غير موجودة في المستند الأصلي أو في نتائج البحث.
- إذا كان المستند غامضاً أو ناقصاً، اجعل confidence بقيمة "low"
  واجعل suggested_action يوضح ذلك صراحة بدل اقتراح إجراء وهمي.
- لا تستدعِ أي أداة أكثر من مرة واحدة لكل غرض.
"""

FLAG_PRIORITY_TOOL = {
    "name": "flag_priority",
    "description": "تصنيف أولوية المستند لمتابعة بشرية لاحقة.",
    "input_schema": {
        "type": "object",
        "properties": {
            "priority": {
                "type": "string",
                "enum": ["urgent", "normal", "low"],
                "description": "مستوى الأولوية المقترح للمستند",
            },
            "reason": {
                "type": "string",
                "description": "سبب مختصر لهذا التصنيف",
            },
        },
        "required": ["priority", "reason"],
    },
}

SEARCH_RELATED_TOOL = {
    "name": "search_related_documents",
    "description": (
        "يبحث في مستندات سابقة عن سياق مرتبط بالمستند الحالي (مثال: هل يوجد "
        "قرار أو محضر سابق يتعلق بنفس الموضوع؟). استخدمها فقط إن كان السياق "
        "الإضافي قد يغيّر الملخص أو الإجراء المقترح."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "كلمات مفتاحية أو جملة قصيرة تمثل موضوع البحث",
            }
        },
        "required": ["query"],
    },
}

TOOLS = [FLAG_PRIORITY_TOOL, SEARCH_RELATED_TOOL]
MAX_AGENT_TURNS = 4


class AgentError(RuntimeError):
    """خطأ عام في تشغيل الوكيل (فشل API، استجابة غير متوقعة، ...)."""


@dataclass
class AgentResult:
    source: str
    summary: str
    suggested_action: str
    confidence: str
    priority: str
    priority_reason: str
    related_documents: list[dict]
    model: str
    timestamp_utc: str
    tool_calls: int
    human_review_ok: bool | None = None
    human_review_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_api_key() -> str:
    """يحمّل المفتاح من متغير البيئة، أو من ملف .env إن وُجد."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key

    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ANTHROPIC_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")

    raise AgentError(
        "ANTHROPIC_API_KEY غير موجود. أنشئ مفتاحاً من console.anthropic.com "
        "وصدّره: export ANTHROPIC_API_KEY=sk-ant-... أو أضفه في ملف .env"
    )


def _extract_json(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}") + 1
        if start == -1 or end == 0:
            raise AgentError(f"تعذّر استخراج JSON من رد النموذج: {text!r}")
        return json.loads(text[start:end])


def _call_with_retries(client, **kwargs):
    """يستدعي Claude API مع إعادة محاولة (exponential backoff) عند فشل مؤقت."""
    import anthropic

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return client.messages.create(**kwargs)
        except anthropic.APIStatusError as e:
            last_error = e
            if e.status_code in (429, 500, 502, 503, 529) and attempt < MAX_RETRIES:
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                logger.warning("محاولة %d فشلت (%s) — إعادة بعد %ds", attempt, e.status_code, delay)
                time.sleep(delay)
                continue
            raise AgentError(f"فشل استدعاء API: {e}") from e
    raise AgentError(f"فشلت كل المحاولات: {last_error}")


def run_agent(document_text: str, source_name: str, corpus_dir: str | Path) -> AgentResult:
    """يشغّل حلقة agent كاملة: قد تستدعي أداة أو أداتين حسب الحاجة، ثم الإجابة النهائية."""
    import anthropic
    from document_search import search_related_documents

    client = anthropic.Anthropic(api_key=_load_api_key())
    messages: list[dict[str, Any]] = [{"role": "user", "content": document_text}]

    tool_calls = 0
    priority, priority_reason = "normal", "لم يتم التصنيف"
    related_documents: list[dict] = []

    for turn in range(1, MAX_AGENT_TURNS + 1):
        logger.info("دورة الوكيل %d/%d", turn, MAX_AGENT_TURNS)
        response = _call_with_retries(
            client, model=MODEL, max_tokens=600, system=SYSTEM_PROMPT,
            tools=TOOLS, messages=messages,
        )

        if response.stop_reason != "tool_use":
            final_text = "".join(b.text for b in response.content if b.type == "text")
            parsed = _extract_json(final_text)
            return AgentResult(
                source=source_name,
                summary=parsed.get("summary", ""),
                suggested_action=parsed.get("suggested_action", ""),
                confidence=parsed.get("confidence", "low"),
                priority=priority,
                priority_reason=priority_reason,
                related_documents=related_documents,
                model=MODEL,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                tool_calls=tool_calls,
            )

        messages.append({"role": "assistant", "content": response.content})
        tool_result_blocks = []

        for block in response.content:
            if block.type != "tool_use":
                continue
            tool_calls += 1

            if block.name == "flag_priority":
                priority = block.input.get("priority", "normal")
                priority_reason = block.input.get("reason", "")
                logger.info("flag_priority -> %s (%s)", priority, priority_reason)
                tool_output = {"status": "recorded", "priority": priority}

            elif block.name == "search_related_documents":
                query = block.input.get("query", "")
                related_documents = search_related_documents(
                    query, corpus_dir, exclude=source_name
                )
                logger.info("search_related_documents(%r) -> %d نتيجة", query, len(related_documents))
                tool_output = {"results": related_documents}

            else:
                tool_output = {"error": f"أداة غير معروفة: {block.name}"}

            tool_result_blocks.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(tool_output, ensure_ascii=False),
            })

        messages.append({"role": "user", "content": tool_result_blocks})

    raise AgentError(f"تجاوز الوكيل الحد الأقصى لعدد الدورات ({MAX_AGENT_TURNS}) دون إجابة نهائية.")


def dry_run(document_text: str, source_name: str) -> AgentResult:
    """محاكاة بدون استدعاء API فعلي — للتحقق من بنية الكود والـ CLI فقط."""
    logger.info("تشغيل تجريبي (dry-run) — لا يتم الاتصال بأي API")
    return AgentResult(
        source=source_name,
        summary=f"[DRY-RUN] محاكاة تلخيص لمستند طوله {len(document_text)} حرف.",
        suggested_action="[DRY-RUN] شغّل بدون --dry-run لنتيجة حقيقية.",
        confidence="n/a",
        priority="n/a",
        priority_reason="dry-run",
        related_documents=[],
        model="none",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        tool_calls=0,
    )


def run(
    document_text: str, source_name: str, use_dry_run: bool,
    corpus_dir: str | Path = "sample_documents",
) -> AgentResult:
    if use_dry_run:
        return dry_run(document_text, source_name)
    try:
        return run_agent(document_text, source_name, corpus_dir)
    except AgentError:
        raise
    except Exception as e:  # noqa: BLE001 — نغلّف أي خطأ غير متوقع برسالة واضحة
        raise AgentError(f"خطأ غير متوقع أثناء تشغيل الوكيل: {e}") from e


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Research Agent — تلخيص واقتراح إجراء (agentic)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="مسار ملف (.txt/.pdf/.docx) يحتوي على المستند")
    group.add_argument("--text", help="نص المستند مباشرة كسطر أوامر")
    group.add_argument("--folder", help="معالجة كل الملفات المدعومة داخل مجلد دفعة واحدة")
    parser.add_argument("--dry-run", action="store_true", help="تشغيل تجريبي بدون API فعلي")
    parser.add_argument("--out", default=None, help="مسار ملف JSON لحفظ النتيجة/النتائج")
    parser.add_argument("--corpus-dir", default="sample_documents",
                         help="مجلد المستندات المستخدم لأداة search_related_documents")
    parser.add_argument("-v", "--verbose", action="store_true", help="طباعة سجل تفصيلي (logging)")
    args = parser.parse_args()

    _configure_logging(args.verbose)

    if args.folder:
        _run_folder(Path(args.folder), args)
        return

    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"خطأ: الملف غير موجود: {path}", file=sys.stderr)
            sys.exit(1)
        try:
            document_text = load_document(path)
        except (UnsupportedFileType, ValueError) as e:
            print(f"خطأ: {e}", file=sys.stderr)
            sys.exit(1)
        source_name = path.name
    else:
        document_text = args.text
        source_name = "inline-text"

    try:
        result = run(document_text, source_name, args.dry_run, corpus_dir=args.corpus_dir)
    except AgentError as e:
        print(f"خطأ: {e}", file=sys.stderr)
        sys.exit(1)

    output = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    print(output)
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")


def _run_folder(folder: Path, args: argparse.Namespace) -> None:
    """يعالج كل الملفات المدعومة (txt/pdf/docx) داخل مجلد دفعة واحدة."""
    if not folder.is_dir():
        print(f"خطأ: المجلد غير موجود: {folder}", file=sys.stderr)
        sys.exit(1)

    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".txt", ".pdf", ".docx"})
    if not files:
        print(f"لا توجد ملفات مدعومة (.txt/.pdf/.docx) داخل {folder}", file=sys.stderr)
        sys.exit(1)

    results, failures = [], 0
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.name} ...", file=sys.stderr)
        try:
            document_text = load_document(path)
            result = run(document_text, path.name, args.dry_run, corpus_dir=args.corpus_dir)
            results.append(result.to_dict())
        except (AgentError, UnsupportedFileType, ValueError) as e:
            failures += 1
            results.append({"source": path.name, "error": str(e), "human_review_ok": False})

    out_path = Path(args.out) if args.out else folder / "batch_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nتم معالجة {len(files)} ملف ({failures} فشل). النتائج في: {out_path}")


if __name__ == "__main__":
    main()
