import os
import sys
import types
import unittest
from unittest.mock import MagicMock

redis_stub = types.ModuleType("redis")
redis_stub.Redis = MagicMock
commands_search = types.ModuleType("redis.commands.search")
commands_query = types.ModuleType("redis.commands.search.query")
commands_query.Query = MagicMock
sys.modules.setdefault("redis", redis_stub)
sys.modules.setdefault("redis.commands.search", commands_search)
sys.modules.setdefault("redis.commands.search.query", commands_query)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Stub FastAPI stack pieces main.py imports at load time.
for name in (
    "fastapi",
    "fastapi.responses",
    "fastapi.staticfiles",
    "fastapi.middleware",
    "fastapi.middleware.cors",
    "pydantic",
    "httpx",
    "numpy",
    "requests",
):
    sys.modules.setdefault(name, types.ModuleType(name))

fastapi_stub = sys.modules["fastapi"]
fastapi_stub.FastAPI = MagicMock
fastapi_stub.File = MagicMock
fastapi_stub.HTTPException = Exception
fastapi_stub.Request = MagicMock
fastapi_stub.UploadFile = MagicMock
fastapi_responses = sys.modules["fastapi.responses"]
fastapi_responses.FileResponse = MagicMock
fastapi_responses.StreamingResponse = MagicMock
fastapi_static = sys.modules["fastapi.staticfiles"]
fastapi_static.StaticFiles = MagicMock
fastapi_cors = sys.modules["fastapi.middleware.cors"]
fastapi_cors.CORSMiddleware = MagicMock
pydantic_stub = sys.modules["pydantic"]
pydantic_stub.BaseModel = object
numpy_stub = sys.modules["numpy"]
numpy_stub.array = MagicMock
numpy_stub.float32 = float
requests_stub = sys.modules["requests"]
requests_stub.post = MagicMock

import main  # noqa: E402


class SummaryQueryTests(unittest.TestCase):
    def test_detects_summary_terms(self):
        self.assertTrue(main.is_summary_query("give me a breakdown of this document"))
        self.assertTrue(main.is_summary_query("summarize the tax return"))
        self.assertTrue(main.is_summary_query("provide a quick summary of this tax return"))
        self.assertTrue(main.is_summary_query("key points from this invoice"))
        self.assertFalse(main.is_summary_query("what is line 9 total income"))

    def test_extract_key_fields_blocks(self):
        content = """--- Page 1 ---
Form 1040 header text here
[Key fields — Page 1]
- total income: $4,094
More raw form text"""
        extracted = main.extract_key_fields_blocks(content)
        self.assertIn("total income: $4,094", extracted)
        self.assertNotIn("Form 1040 header", extracted)

    def test_build_summary_context_excludes_boilerplate(self):
        chunks = [{
            "source": "test.pdf",
            "content": "[Key fields — document summary]\n- wages: $4,094",
        }]
        ctx = main.build_summary_context(chunks)
        self.assertIn("4,094", ctx)
        self.assertNotIn("Department of the Treasury", ctx)

    def test_compress_narrative_chunk(self):
        content = """--- Page 1 ---
KLEA MERKURI
Los Angeles, CA | engineer@example.com
PROFESSIONAL SUMMARY
Full-Stack Engineer with 5 years of experience building scalable web applications.
More paragraph text that should be truncated eventually."""
        compressed = main.compress_narrative_chunk(content, max_chars=120)
        self.assertIn("KLEA MERKURI", compressed)
        self.assertIn("--- Page 1 ---", compressed)
        self.assertNotIn("More paragraph", compressed)

    def test_build_summary_context_narrative_fallback(self):
        chunks = [{
            "source": "resume.pdf",
            "content": """--- Page 1 ---
JANE DOE
Senior Product Manager at Acme Corp since 2020.
Led cross-functional teams and shipped three major releases.""",
        }]
        ctx = main.build_summary_context(chunks)
        self.assertIn("JANE DOE", ctx)
        self.assertIn("Acme Corp", ctx)
        self.assertLess(len(ctx), 600)

    def test_summary_prompt_is_domain_neutral(self):
        prompt = main.build_rag_prompt(
            "summarize this document",
            "conv-1",
            ["doc.pdf"],
            "context here",
            summary_mode=True,
        )
        self.assertNotIn("tax form", prompt.lower())
        self.assertNotIn("tax filing", prompt.lower())
        self.assertIn("THIS specific uploaded document", prompt)


class FollowUpQueryTests(unittest.TestCase):
    SUMMARY_HISTORY = [
        {"role": "user", "content": "summarize this tax return"},
        {
            "role": "assistant",
            "content": "Total Income: $4,094\nAdjusted Gross Income: $4,094\nTotal Tax: 0",
        },
    ]

    def test_explanation_followup_not_summary_query(self):
        question = "what does this all mean? in a short bullet list update"
        self.assertFalse(main.is_summary_query(question))
        self.assertTrue(main.is_explanation_followup(question, self.SUMMARY_HISTORY))

    def test_explanation_followup_requires_assistant_history(self):
        question = "what does this all mean?"
        user_only = [{"role": "user", "content": "summarize this tax return"}]
        self.assertFalse(main.is_explanation_followup(question, user_only))
        self.assertFalse(main.is_explanation_followup(question, []))

    def test_vague_followup_detection(self):
        self.assertTrue(main.is_vague_followup("what does this all mean?"))
        self.assertTrue(main.is_vague_followup("explain that in plain english"))
        self.assertTrue(main.is_vague_followup("short bullet list update"))
        self.assertFalse(main.is_vague_followup("what is line 9 total income"))

    def test_build_retrieval_query_expands_vague_followup(self):
        import json

        history_json = [json.dumps(m) for m in self.SUMMARY_HISTORY]
        main.redis_client.lrange = MagicMock(return_value=history_json)
        expanded = main.build_retrieval_query(
            "what does this all mean?",
            "conv-followup",
        )
        self.assertIn("summarize this tax return", expanded)
        self.assertIn("what does this all mean?", expanded)

    def test_build_retrieval_query_unchanged_for_specific_question(self):
        main.redis_client.lrange = MagicMock(return_value=[])
        query = main.build_retrieval_query(
            "what is line 9 total income",
            "conv-specific",
        )
        self.assertEqual(query, "what is line 9 total income")

    def test_explanation_prompt_has_synthesis_structure(self):
        prompt = main.build_rag_prompt(
            "so what does this mean",
            "conv-1",
            ["tax.pdf"],
            "- total income: $4,094\n- total tax: 0\n- total payments: 9",
            explanation_mode=True,
            prior_analysis="Total Income: $4,094\nTotal Tax: 0",
        )
        self.assertIn("Bottom line:", prompt)
        self.assertIn("3–5 short bullets", prompt)
        self.assertIn("Repeat the prior summary line-by-line", prompt)
        self.assertIn('The value is..."', prompt)
        self.assertIn("GOOD:", prompt)
        self.assertIn("Prior summary to interpret", prompt)
        self.assertIn("Total Income: $4,094", prompt)

    def test_filter_outcome_critical_lines(self):
        key_fields = """[Key fields — Page 1]
- your name: MERKURI
- total income: $4,094
- adjusted gross income: $4,094
- social security benefits: 7,933
- total tax: 0
- total payments: 9
- state property taxes: $0"""
        lines = main.filter_outcome_critical_lines(key_fields)
        joined = "\n".join(lines)
        self.assertIn("total income", joined.lower())
        self.assertIn("total tax", joined.lower())
        self.assertIn("total payments", joined.lower())
        self.assertNotIn("your name", joined.lower())

    def test_build_explanation_context_is_compact(self):
        chunks = [{
            "source": "tax.pdf",
            "content": """[Key fields — Page 1]
- your name: MERKURI
- total income: $4,094
- adjusted gross income: $4,094
- total tax: 0
- total payments: 9
- line 5c property taxes: $0""",
        }]
        ctx = main.build_explanation_context(chunks)
        self.assertIn("4,094", ctx)
        self.assertIn("total tax", ctx.lower())
        self.assertNotIn("your name", ctx.lower())
        self.assertLess(len(ctx), 300)

    def test_ollama_generate_payload_explanation_options(self):
        payload = main.ollama_generate_payload("prompt", stream=True, explanation_mode=True)
        self.assertEqual(payload["options"]["temperature"], main.EXPLANATION_TEMPERATURE)
        self.assertEqual(payload["options"]["repeat_penalty"], main.EXPLANATION_REPEAT_PENALTY)
        default_payload = main.ollama_generate_payload("prompt", stream=False)
        self.assertNotIn("options", default_payload)

    def test_qa_prompt_has_followup_guardrails(self):
        prompt = main.build_rag_prompt(
            "what is total income?",
            "conv-1",
            ["tax.pdf"],
            "- total income: $4,094",
        )
        self.assertIn("generic document structure", prompt)
        self.assertIn("short bullets", prompt.lower())


class ConversationExistsTests(unittest.TestCase):
    def setUp(self):
        self.redis = main.redis_client
        self.redis.zscore = MagicMock(return_value=None)
        self.redis.exists = MagicMock(return_value=0)

    def test_exists_when_in_zset(self):
        self.redis.zscore.return_value = 1.0
        self.assertTrue(main.conversation_exists("conv-a"))

    def test_exists_when_meta_present(self):
        self.redis.exists.return_value = 1
        self.assertTrue(main.conversation_exists("conv-b"))

    def test_missing_conversation(self):
        self.assertFalse(main.conversation_exists("missing-id"))


if __name__ == "__main__":
    unittest.main()
