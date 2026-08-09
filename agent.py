#!/usr/bin/env python3
"""
AI Research Agent — يلخّص مستنداً ويقترح إجراءً تالياً باستخدام Claude API.

الاستخدام:
    python agent.py --file sample_documents/membership_form.txt
    python agent.py --text "نص المستند هنا مباشرة"
    python agent.py --file some.txt --dry-run   # يختبر البنية بدون استدعاء API فعلي

يتطلب متغير بيئة ANTHROPIC_API_KEY (احصل عليه من console.anthropic.com)
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

SYSTEM_PROMPT = """أنت مساعد بحث وتلخيص لمستندات جمعية طلابية (YSA).
مهمتك لكل مستند تستلمه:
1. تلخيصه في 2-3 جمل بالعربية، بدقة وبدون اختراع معلومات غير موجودة في النص.
2. اقتراح إجراء عملي واحد فقط يترتب على المستند (مثال: "تعبئة الحقل الفلاني"، "إرسال تذكير للأعضاء"، "مراجعة الموعد النهائي").
3. إعادة النتيجة بصيغة JSON فقط، بدون أي نص إضافي، بالشكل التالي:
{"summary": "...", "suggested_action": "...", "confidence": "high|medium|low"}

قواعد صارمة:
- لا تخترع تفاصيل غير موجودة في النص المُدخل.
- إذا كان المستند غامضاً أو ناقصاً، اجعل confidence بقيمة "low" واذكر ذلك ضمن suggested_action.
"""


def call_claude(document_text: str, api_key: str) -> dict:
    """يستدعي Claude API الفعلي لتلخيص المستند واقتراح إجراء."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=400,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": document_text}],
    )
    raw_text = "".join(
        block.text for block in response.content if block.type == "text"
    )
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        # في حال أضاف النموذج نصاً حول الـ JSON رغم التعليمات
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        return json.loads(raw_text[start:end])


def dry_run(document_text: str) -> dict:
    """محاكاة بدون استدعاء API فعلي — للتحقق من بنية الكود فقط."""
    return {
        "summary": f"[DRY-RUN] محاكاة تلخيص لمستند طوله {len(document_text)} حرف.",
        "suggested_action": "[DRY-RUN] هذا مخرج تجريبي؛ شغّل بدون --dry-run لنتيجة حقيقية.",
        "confidence": "n/a",
    }


def run(document_text: str, source_name: str, use_dry_run: bool) -> dict:
    if use_dry_run:
        result = dry_run(document_text)
    else:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print(
                "خطأ: متغير البيئة ANTHROPIC_API_KEY غير موجود. "
                "أنشئ مفتاحاً من console.anthropic.com وصدّره:\n"
                "  export ANTHROPIC_API_KEY=sk-ant-...",
                file=sys.stderr,
            )
            sys.exit(1)
        result = call_claude(document_text, api_key)

    result["source"] = source_name
    result["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def main():
    parser = argparse.ArgumentParser(description="AI Research Agent — تلخيص واقتراح إجراء")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="مسار ملف نصي يحتوي على المستند")
    group.add_argument("--text", help="نص المستند مباشرة كسطر أوامر")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="تشغيل تجريبي بدون استدعاء API فعلي (للتحقق من الكود فقط)"
    )
    parser.add_argument(
        "--out", default=None,
        help="مسار ملف JSON لحفظ النتيجة (اختياري، يُطبع على الشاشة دائماً)"
    )
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            document_text = f.read()
        source_name = os.path.basename(args.file)
    else:
        document_text = args.text
        source_name = "inline-text"

    result = run(document_text, source_name, args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
