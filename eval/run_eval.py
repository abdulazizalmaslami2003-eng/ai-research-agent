#!/usr/bin/env python3
"""
يشغّل الوكيل (agentic loop) على 10 حالات اختبار ويحفظ النتائج في eval_log.json
لبناء دليل الجدارة (سجل تقييم موثق على 10 حالات حقيقية).

الاستخدام:
    export ANTHROPIC_API_KEY=sk-ant-...
    python eval/run_eval.py            # تشغيل حقيقي عبر API
    python eval/run_eval.py --dry-run  # تحقق من بنية الكود بدون استدعاء API
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from agent import AgentError, run  # noqa: E402

SAMPLE_DIR = Path(__file__).parent.parent / "sample_documents"

TEST_CASES = [
    {"id": 1, "source": "membership_form_instructions.txt",
     "file": SAMPLE_DIR / "membership_form_instructions.txt"},
    {"id": 2, "source": "meeting_minutes.txt",
     "file": SAMPLE_DIR / "meeting_minutes.txt"},
    {"id": 3, "source": "ambiguous_note.txt",
     "file": SAMPLE_DIR / "ambiguous_note.txt"},
    {"id": 4, "source": "inline-04",
     "text": "تذكير: يُغلق باب التسجيل في الفعالية الثقافية الجمعة القادمة الساعة 5 مساءً."},
    {"id": 5, "source": "inline-05",
     "text": "طلب من عضو: هل يمكن تمديد مهلة تسليم مشروع التخرج أسبوعاً بسبب ظرف طارئ؟"},
    {"id": 6, "source": "inline-06",
     "text": "إعلان: ورشة عمل عن كتابة السيرة الذاتية يوم الثلاثاء، التسجيل إلزامي عبر النموذج المرفق."},
    {"id": 7, "source": "inline-07",
     "text": "لائحة داخلية: يجب على كل لجنة فرعية تقديم تقرير أداء شهري لرئاسة الجمعية."},
    {"id": 8, "source": "inline-08",
     "text": "شيء غير واضح ومختصر جداً بدون سياق كافٍ."},
    {"id": 9, "source": "inline-09",
     "text": "بريد إلكتروني: نرجو من جميع الأعضاء تحديث بياناتهم الشخصية في النظام قبل نهاية الشهر."},
    {"id": 10, "source": "inline-10",
     "text": "استفسار من طالب جديد عن خطوات الانضمام للجمعية والمستندات المطلوبة."},
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default=str(Path(__file__).parent / "eval_log.json"))
    args = parser.parse_args()

    results = []
    failures = 0
    for case in TEST_CASES:
        text = case["file"].read_text(encoding="utf-8") if "file" in case else case["text"]
        try:
            result = run(text, case["source"], args.dry_run)
            entry = result.to_dict()
            entry["test_id"] = case["id"]
        except AgentError as e:
            failures += 1
            entry = {"test_id": case["id"], "source": case["source"],
                      "error": str(e), "human_review_ok": False}
        results.append(entry)
        print(f"[{case['id']:02d}/10] {case['source']} -> done")

    Path(args.out).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nتم حفظ {len(results)} نتيجة في: {args.out}  ({failures} فشل)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
