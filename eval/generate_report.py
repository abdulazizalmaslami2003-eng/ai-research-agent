#!/usr/bin/env python3
"""
generate_report.py — يحوّل eval/eval_log.json إلى تقرير Markdown مقروء بشرياً.

الاستخدام:
    python eval/run_eval.py            # يُنشئ eval_log.json أولاً
    python eval/generate_report.py     # ثم يبني report.md منه
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LOG_PATH = Path(__file__).parent / "eval_log.json"
REPORT_PATH = Path(__file__).parent / "report.md"

PRIORITY_LABEL = {"urgent": "🔴 عاجل", "normal": "🟡 عادي", "low": "🟢 منخفض", "n/a": "—"}
CONFIDENCE_LABEL = {"high": "مرتفعة", "medium": "متوسطة", "low": "منخفضة", "n/a": "—"}


def build_report(entries: list[dict]) -> str:
    total = len(entries)
    errors = sum(1 for e in entries if "error" in e)
    ok = total - errors
    reviewed = sum(1 for e in entries if e.get("human_review_ok") is True)

    lines = [
        "# تقرير تقييم الوكيل — AI Research Agent",
        "",
        f"- إجمالي الحالات: **{total}**",
        f"- تم تنفيذها بنجاح: **{ok}**",
        f"- فشلت: **{errors}**",
        f"- روجعت بشرياً واعتُمدت: **{reviewed}** / {ok}",
        "",
        "| # | المصدر | الأولوية | الثقة | مستندات مرتبطة | مراجعة بشرية |",
        "|---|--------|----------|-------|------------------|----------------|",
    ]

    for e in entries:
        idx = e.get("test_id", "-")
        source = e.get("source", "-")
        if "error" in e:
            lines.append(f"| {idx} | {source} | — | — | — | ❌ خطأ: {e['error']} |")
            continue

        priority = PRIORITY_LABEL.get(e.get("priority", "n/a"), e.get("priority", "-"))
        confidence = CONFIDENCE_LABEL.get(e.get("confidence", "n/a"), e.get("confidence", "-"))
        related = len(e.get("related_documents", []) or [])
        review = e.get("human_review_ok")
        review_str = "✅ نعم" if review is True else ("❌ لا" if review is False else "⏳ لم تراجَع بعد")
        lines.append(f"| {idx} | {source} | {priority} | {confidence} | {related} | {review_str} |")

    lines += ["", "## تفاصيل كل حالة", ""]
    for e in entries:
        idx = e.get("test_id", "-")
        source = e.get("source", "-")
        lines.append(f"### {idx}. {source}")
        if "error" in e:
            lines.append(f"- **خطأ:** {e['error']}")
        else:
            lines.append(f"- **الملخص:** {e.get('summary', '-')}")
            lines.append(f"- **الإجراء المقترح:** {e.get('suggested_action', '-')}")
            lines.append(f"- **الثقة:** {CONFIDENCE_LABEL.get(e.get('confidence'), e.get('confidence'))}")
            lines.append(f"- **الأولوية:** {PRIORITY_LABEL.get(e.get('priority'), e.get('priority'))} — {e.get('priority_reason', '')}")
            if e.get("related_documents"):
                names = ", ".join(r["filename"] for r in e["related_documents"])
                lines.append(f"- **مستندات مرتبطة:** {names}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    if not LOG_PATH.exists():
        print(f"خطأ: {LOG_PATH} غير موجود. شغّل run_eval.py أولاً.", file=sys.stderr)
        sys.exit(1)

    entries = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    report = build_report(entries)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"تم إنشاء التقرير: {REPORT_PATH}")


if __name__ == "__main__":
    main()
