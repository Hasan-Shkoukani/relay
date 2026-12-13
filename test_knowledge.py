"""Knowledge and general-chat routing checks with OpenAI stubbed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import main


class KnowledgeTest(unittest.TestCase):
    def setUp(self):
        self.source = {"kind": "knowledge", "chunks": [
            {"loc": "Knowledge base, entry 1", "href": None,
             "text": "Near East University was founded in 1988."}]}

    def test_saved_fact_keeps_its_citation(self):
        with patch.object(main, "llm", return_value="Founded in 1988.\nSOURCES: 1"), \
                patch.object(main, "web_answer") as web:
            result = main.answer(self.source, "When was Near East University founded?")
        self.assertEqual(result["origin"], "knowledge")
        self.assertEqual(result["sources"][0]["label"], "Knowledge base, entry 1")
        web.assert_not_called()

    def test_named_subject_reaches_web_unchanged(self):
        question = "Tell me about CIU (Cyprus International University)."
        citation = SimpleNamespace(type="url_citation", title="CIU", href=None,
                                   url="https://example.org/ciu")
        response = SimpleNamespace(output_text="Information about CIU.", output=[
            SimpleNamespace(content=[SimpleNamespace(annotations=[citation])])])
        with patch.object(main, "llm", return_value=main.NOT_FOUND) as llm, \
                patch.object(main.client.responses, "create", return_value=response) as search:
            result = main.answer(self.source, question)
        self.assertEqual(result["origin"], "web")
        self.assertEqual(result["answer"], "Information about CIU.")
        self.assertEqual(result["sources"][0]["href"], citation.url)
        self.assertIn(question, llm.call_args.args[1])
        self.assertIn("subject the excerpts do not cover", llm.call_args.args[0])
        self.assertEqual(search.call_args.kwargs["input"], question)
        self.assertIn("never substitute", search.call_args.kwargs["instructions"])

    def test_vague_question_still_gets_optional_background(self):
        with patch.object(main, "llm", return_value=main.NOT_FOUND), \
                patch.object(main, "web_answer", return_value=("The rector is ...", [])) as web:
            result = main.answer(self.source, "Who is its current rector?")
        self.assertEqual(result["origin"], "web")
        self.assertIn("Near East University", web.call_args.args[1])

    def test_unrelated_question_falls_back_to_general_if_search_fails(self):
        question = "How do I bake bread?"
        with patch.object(main, "llm", side_effect=[main.NOT_FOUND, "Mix flour, water and yeast."]) as llm, \
                patch.object(main.client.responses, "create", side_effect=RuntimeError("offline")):
            result = main.answer(self.source, question)
        self.assertEqual(result["origin"], "general")
        self.assertIn("not from your knowledge base", result["sources"][0]["label"])
        self.assertEqual(llm.call_args.args, (main.GENERAL_PROMPT, question))
