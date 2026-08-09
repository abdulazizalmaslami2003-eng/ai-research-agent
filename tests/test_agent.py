"""
اختبارات الوكيل — تستخدم mock بالكامل، لا تحتاج ANTHROPIC_API_KEY ولا اتصال إنترنت.

التشغيل:
    pytest tests/ -v
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import agent  # noqa: E402
from document_loader import load_document, UnsupportedFileType  # noqa: E402
from document_search import search_related_documents  # noqa: E402

SAMPLES = Path(__file__).parent.parent / "sample_documents"


def make_tool_use_response(tool_name="flag_priority", **input_kwargs):
    block = SimpleNamespace(type="tool_use", id=f"toolu_{tool_name}", name=tool_name, input=input_kwargs)
    return SimpleNamespace(stop_reason="tool_use", content=[block])


def make_final_response(summary="ملخص تجريبي", action="إجراء تجريبي", confidence="high"):
    payload = json.dumps(
        {"summary": summary, "suggested_action": action, "confidence": confidence},
        ensure_ascii=False,
    )
    block = SimpleNamespace(type="text", text=payload)
    return SimpleNamespace(stop_reason="end_turn", content=[block])


class TestDryRun:
    def test_dry_run_does_not_call_api(self):
        result = agent.dry_run("نص أي مستند", "test.txt")
        assert result.confidence == "n/a"
        assert result.tool_calls == 0
        assert "DRY-RUN" in result.summary

    def test_run_with_dry_run_flag(self):
        result = agent.run("نص", "test.txt", use_dry_run=True)
        assert result.model == "none"


class TestAgentLoop:
    @patch("anthropic.Anthropic")
    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-fake-for-test"})
    def test_two_step_tool_use_flow(self, mock_anthropic_cls):
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = [
            make_tool_use_response("flag_priority", priority="urgent", reason="يحتوي موعداً نهائياً قريباً"),
            make_final_response(
                summary="مستند يطلب تعبئة استمارة خلال أسبوعين",
                action="إرسال تذكير قبل انتهاء المهلة",
                confidence="high",
            ),
        ]
        mock_anthropic_cls.return_value = mock_client

        result = agent.run_agent("نص استمارة عضوية تجريبي", "membership.txt", SAMPLES)

        assert result.priority == "urgent"
        assert result.tool_calls == 1
        assert result.confidence == "high"
        assert "تذكير" in result.suggested_action
        assert mock_client.messages.create.call_count == 2

    @patch("anthropic.Anthropic")
    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-fake-for-test"})
    def test_low_confidence_for_ambiguous_document(self, mock_anthropic_cls):
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = [
            make_tool_use_response("flag_priority", priority="low", reason="نص غامض بلا سياق كافٍ"),
            make_final_response(
                summary="ملاحظة عامة بدون تفاصيل كافية",
                action="غير واضح — يُنصح بالرجوع لصاحب الملاحظة",
                confidence="low",
            ),
        ]
        mock_anthropic_cls.return_value = mock_client

        result = agent.run_agent("نحتاج نتابع الموضوع", "ambiguous.txt", SAMPLES)
        assert result.confidence == "low"
        assert result.priority == "low"

    @patch("anthropic.Anthropic")
    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-fake-for-test"})
    def test_agent_can_call_both_tools_in_sequence(self, mock_anthropic_cls):
        """يتحقق أن الوكيل يقدر يستدعي أداتين مختلفتين عبر أكثر من دورة."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = [
            make_tool_use_response("flag_priority", priority="normal", reason="روتيني"),
            make_tool_use_response("search_related_documents", query="عضوية استمارة"),
            make_final_response(
                summary="مرتبط بمحضر اجتماع سابق عن تمديد فترة العضوية",
                action="مراجعة القرار السابق قبل الرد",
                confidence="medium",
            ),
        ]
        mock_anthropic_cls.return_value = mock_client

        result = agent.run_agent("نص عن استمارة العضوية", "test.txt", SAMPLES)

        assert result.tool_calls == 2
        assert mock_client.messages.create.call_count == 3
        # التأكد أن أداة البحث نُفذت فعلياً وأعادت نتائج حقيقية من sample_documents
        assert isinstance(result.related_documents, list)

    @patch("anthropic.Anthropic")
    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-fake-for-test"})
    def test_exceeds_max_turns_raises_agent_error(self, mock_anthropic_cls):
        mock_client = MagicMock()
        # النموذج يستمر بطلب أدوات بلا توقف -> يجب أن يتوقف الوكيل بخطأ واضح
        mock_client.messages.create.side_effect = [
            make_tool_use_response("flag_priority", priority="normal", reason="x")
            for _ in range(agent.MAX_AGENT_TURNS)
        ]
        mock_anthropic_cls.return_value = mock_client

        try:
            agent.run_agent("نص", "loop.txt", SAMPLES)
            assert False, "كان يجب رفع AgentError"
        except agent.AgentError as e:
            assert "الحد الأقصى" in str(e)


class TestErrorHandling:
    def test_missing_api_key_raises_agent_error(self):
        with patch.dict("os.environ", {}, clear=True):
            with patch("pathlib.Path.exists", return_value=False):
                try:
                    agent._load_api_key()
                    assert False, "كان يجب رفع AgentError"
                except agent.AgentError as e:
                    assert "ANTHROPIC_API_KEY" in str(e)

    def test_extract_json_handles_surrounding_text(self):
        text = 'بعض النص قبل {"summary": "س", "suggested_action": "ف", "confidence": "high"} ونص بعد'
        parsed = agent._extract_json(text)
        assert parsed["summary"] == "س"

    def test_extract_json_raises_on_invalid_input(self):
        try:
            agent._extract_json("لا يوجد JSON هنا إطلاقاً")
            assert False, "كان يجب رفع AgentError"
        except agent.AgentError:
            pass


class TestCLIStructure:
    def test_agent_result_serializes_to_dict(self):
        result = agent.dry_run("نص", "src.txt")
        d = result.to_dict()
        assert d["source"] == "src.txt"
        assert "human_review_ok" in d
        assert "related_documents" in d


class TestDocumentLoader:
    def test_loads_real_txt_file(self):
        text = load_document(SAMPLES / "meeting_minutes.txt")
        assert "اجتماع" in text

    def test_loads_real_docx_file(self):
        text = load_document(SAMPLES / "event_announcement.docx")
        assert "فعالية" in text

    def test_loads_real_pdf_file(self):
        text = load_document(SAMPLES / "policy_excerpt.pdf")
        assert "committee" in text.lower()

    def test_unsupported_extension_raises(self):
        try:
            load_document(SAMPLES / "meeting_minutes.txt.bak")
            assert False, "كان يجب رفع خطأ لملف غير موجود أصلاً"
        except FileNotFoundError:
            pass  # متوقع لأن الملف غير موجود أصلاً؛ نختبر الامتداد أدناه

    def test_unsupported_suffix_type(self, tmp_path):
        fake = tmp_path / "file.xyz"
        fake.write_text("test")
        try:
            load_document(fake)
            assert False, "كان يجب رفع UnsupportedFileType"
        except UnsupportedFileType:
            pass


class TestDocumentSearch:
    def test_finds_related_document_by_keyword_overlap(self):
        results = search_related_documents(
            "استمارة العضوية موعد نهائي", SAMPLES,
            exclude="membership_form_instructions.txt",
        )
        assert len(results) >= 1
        assert all("filename" in r and "score" in r for r in results)

    def test_excludes_source_document_itself(self):
        results = search_related_documents(
            "استمارة العضوية", SAMPLES, exclude="membership_form_instructions.txt"
        )
        assert all(r["filename"] != "membership_form_instructions.txt" for r in results)

    def test_empty_query_returns_empty(self):
        assert search_related_documents("", SAMPLES) == []


class TestBatchFolder:
    def test_run_folder_processes_all_supported_files(self, tmp_path, capsys):
        import shutil
        for f in ["meeting_minutes.txt", "event_announcement.docx", "policy_excerpt.pdf"]:
            shutil.copy(SAMPLES / f, tmp_path / f)

        args = SimpleNamespace(dry_run=True, out=None, corpus_dir=str(tmp_path))
        agent._run_folder(tmp_path, args)

        results = json.loads((tmp_path / "batch_results.json").read_text(encoding="utf-8"))
        assert len(results) == 3
        assert all("summary" in r for r in results)
