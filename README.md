# AI Research Agent

وكيل ذكاء اصطناعي **agentic حقيقي متعدد الأدوات**: يقرأ مستنداً (نص/PDF/Word)، يقرر بنفسه
هل يحتاج البحث عن سياق من مستندات سابقة، يصنّف أولويته، ثم يلخّصه ويقترح إجراءً عملياً —
كل ذلك عبر حلقة استدعاء أدوات حقيقية على Claude API، لا استدعاء LLM واحد بسيط.

**دليل جدارة** ضمن وثيقة "بوصلتي المهنية" — دور مستهدف: **AI Engineer** (سوق عالمي، عن بُعد).

## لماذا هذا التصميم تحديداً

في تحليل 10 إعلانات وظيفية حقيقية لهذا الدور، أول إعلانين كانا حرفياً بعنوان
**"Agentic AI Engineer"**. لذلك صُمم المشروع ليكون agentic فعلياً، لا بالاسم فقط:

```
                     المستند (txt / pdf / docx)
                              │
                              ▼
        ┌── النموذج يقرر: هل يحتاج بحث سياق إضافي؟ ──┐
        │ نعم                                  لا │
        ▼                                          │
  search_related_documents(query)                   │
  (بحث حقيقي داخل sample_documents)                  │
        │                                          │
        ▼                                          ▼
              flag_priority(priority, reason)
           (تصنيف أولوية — أداة منفذة محلياً)
                              │
                              ▼
              الإجابة النهائية: JSON
        (summary + suggested_action + confidence)
```

النموذج يقرر بنفسه **ترتيب استخدام الأدوات وعددها** (أداة واحدة أو أداتان)، والحلقة تدعم
حتى 4 دورات (`MAX_AGENT_TURNS`) قبل أن تتوقف بخطأ واضح إن لم يصل لإجابة نهائية.

## البنية

```
ai-research-agent/
├── agent.py                  # الوكيل: الحلقة الـ agentic + CLI + retries + logging
├── document_loader.py         # قراءة موحدة لـ .txt / .pdf / .docx
├── document_search.py         # أداة بحث حقيقية بالكلمات المفتاحية (لا LLM، منطق محلي)
├── requirements.txt
├── pyproject.toml
├── .env.example                # نموذج ملف بيئة المفتاح
├── .gitignore
├── LICENSE                      # MIT
├── sample_documents/             # 5 مستندات تجريبية حقيقية: txt + docx + pdf
├── eval/
│   ├── run_eval.py                # يشغّل الوكيل على 10 حالات اختبار
│   ├── generate_report.py         # يحوّل eval_log.json إلى تقرير Markdown مقروء
│   └── (eval_log.json / report.md — يُنشآن بعد التشغيل)
└── tests/
    └── test_agent.py                # 19 اختبار وحدة كامل (mock — بدون API حقيقي)
```

## التثبيت

```bash
pip install -r requirements.txt
cp .env.example .env   # ثم عدّل .env وضع مفتاحك الحقيقي من console.anthropic.com
# أو: export ANTHROPIC_API_KEY=sk-ant-...
```

## طرق التشغيل

### 1) ملف واحد — أي صيغة (txt/pdf/docx)
```bash
python agent.py --file sample_documents/policy_excerpt.pdf -v
```

### 2) نص مباشر
```bash
python agent.py --text "نص المستند هنا مباشرة"
```

### 3) معالجة دفعة كاملة (مجلد بأكمله دفعة واحدة)
```bash
python agent.py --folder sample_documents
```
يُنشئ `sample_documents/batch_results.json` بنتائج كل الملفات المدعومة داخل المجلد.

### 4) تشغيل تجريبي بدون API (يتحقق من الكود فقط)
```bash
python agent.py --file sample_documents/meeting_minutes.txt --dry-run
```

### 5) تقييم كامل على 10 حالات + تقرير Markdown مقروء
```bash
python eval/run_eval.py
python eval/generate_report.py
```
ينتج `eval/eval_log.json` (بيانات خام) و `eval/report.md` (تقرير جدول + تفاصيل لكل حالة،
جاهز للعرض على GitHub مباشرة). حقل `human_review_ok` في كل حالة يُملأ يدوياً بعد المراجعة
البشرية — تطبيقاً لمبدأ "القرار البشري" من منهجية معسكر EMC.

### 6) الاختبارات (19 اختبار — لا تحتاج API key ولا إنترنت)
```bash
pytest tests/ -v
```
تغطي: قراءة PDF/DOCX حقيقية، حلقة agent بأداة واحدة أو أداتين، تجاوز الحد الأقصى للدورات،
معالجة دفعة كاملة، البحث الحقيقي في المستندات، ومعالجة الأخطاء.

## الأدوات (Tools) المتاحة للوكيل

| الأداة | ماذا تفعل | مصدر التنفيذ |
|---|---|---|
| `flag_priority` | تصنيف أولوية المستند (urgent/normal/low) مع سبب | منطق محلي بسيط (تسجيل) |
| `search_related_documents` | بحث بالكلمات المفتاحية عن مستندات سابقة ذات صلة | `document_search.py` — بحث حقيقي بالتشابه اللفظي |

## معايير الجودة والهندسة

- **Retry مع exponential backoff** عند أخطاء API المؤقتة (429/5xx).
- **Logging منظم** بدل `print` (فعّله بـ `-v`).
- **Type hints** كاملة + `dataclass` للنتيجة.
- **معالجة أخطاء موحدة** عبر `AgentError`.
- **حد أقصى لدورات الوكيل** (`MAX_AGENT_TURNS=4`) يمنع الحلقات اللانهائية.
- لا يُختلق محتوى غير موجود في المستند أو نتائج البحث (مُلزَم في الـ system prompt).
- المراجعة البشرية إلزامية قبل اعتماد أي إجراء مقترح (`human_review_ok`).

## القيود

- المدخلات يجب أن تكون نصوصاً عامة غير سرية (لا بيانات شخصية حساسة).
- ملفات PDF الممسوحة ضوئياً (صور بلا طبقة نص) غير مدعومة حالياً (لا OCR).
- البحث في `search_related_documents` بالتشابه اللفظي (keyword overlap)، وليس تشابهاً دلالياً
  (embeddings) — قابل للتطوير لاحقاً.
- الوكيل يقترح إجراءً واحداً فقط لكل مستند؛ لا يتخذ قرارات ولا ينفذ إجراءات تلقائياً.

---
جزء من التكليف العملي لورشة "مستقبل المهن" — EMC 2026.
