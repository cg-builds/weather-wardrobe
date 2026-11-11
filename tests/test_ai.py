"""Unit tests for ollama_client.py and tagger.py. No Ollama needed: HTTP calls are mocked."""

import base64
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ollama_client  # noqa: E402
import tagger  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"fake image body"
VISION = ollama_client.Model("eyes:1b", ("completion", "vision"))
THINKER = ollama_client.Model("deep:1b", ("completion", "vision", "thinking"))
GOOD_ANSWER = {
    "is_clothing": True,
    "name": "Navy rain jacket",
    "category": "Outerwear",
    "warmth_rating": 3,
    "water_resistant": True,
    "weather_suitability": "Cool, wet and windy days",
}


def response(data, status=200):
    fake = mock.Mock()
    fake.status_code = status
    if isinstance(data, Exception):
        fake.json.side_effect = data
    else:
        fake.json.return_value = data
    return fake


def chat_response(content):
    return response({"message": {"role": "assistant", "content": content}})


class OllamaClientTests(unittest.TestCase):
    def test_list_models_reads_capabilities_and_skips_broken_models(self):
        def fake_request(method, url, json=None, timeout=None):
            if url.endswith("/api/tags"):
                return response({"models": [{"name": "eyes:1b"}, {"name": "broken:1b"}, {"nonsense": 1}, {"name": "words:1b"}]})
            if json["model"] == "broken:1b":
                return response({"error": "model not found"}, status=404)
            caps = ["completion", "vision"] if json["model"] == "eyes:1b" else ["completion"]
            return response({"capabilities": caps})

        with mock.patch("ollama_client.requests.request", side_effect=fake_request):
            models = ollama_client.list_models()
        self.assertEqual([m.name for m in models], ["eyes:1b", "words:1b"])
        self.assertEqual([m.vision for m in models], [True, False])

    def test_only_talks_to_this_computer(self):
        with mock.patch("ollama_client.requests.request", return_value=response({"models": []})) as request:
            ollama_client.list_models()
        self.assertTrue(request.call_args.args[1].startswith("http://127.0.0.1:11434/"))

    def test_chat_json_sends_image_schema_and_returns_parsed_answer(self):
        schema = {"type": "object"}
        with mock.patch("ollama_client.requests.request", return_value=chat_response('{"a": 1}')) as request:
            result = ollama_client.chat_json(VISION, "describe", schema, images=(PNG,))
        self.assertEqual(result, {"a": 1})
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "eyes:1b")
        self.assertEqual(payload["format"], schema)
        self.assertIs(payload["stream"], False)
        self.assertEqual(base64.b64decode(payload["messages"][0]["images"][0]), PNG)
        self.assertNotIn("think", payload)
        self.assertEqual(request.call_args.kwargs["timeout"][1], ollama_client.GENERATE_TIMEOUT_SECONDS)

    def test_thinking_is_switched_off_only_for_thinking_models(self):
        with mock.patch("ollama_client.requests.request", return_value=chat_response("{}")) as request:
            ollama_client.chat_json(THINKER, "describe", {})
        self.assertIs(request.call_args.kwargs["json"]["think"], False)
        self.assertNotIn("images", request.call_args.kwargs["json"]["messages"][0])

    def test_unreadable_answers_become_ollama_errors(self):
        for bad in (chat_response("not json"), chat_response("[1, 2]"), response({"done": True}), response(ValueError("no json"))):
            with mock.patch("ollama_client.requests.request", return_value=bad):
                with self.assertRaises(ollama_client.OllamaError):
                    ollama_client.chat_json(VISION, "describe", {})

    def test_http_error_includes_ollamas_message(self):
        with mock.patch("ollama_client.requests.request", return_value=response({"error": "model not found"}, status=404)):
            with self.assertRaisesRegex(ollama_client.OllamaError, "model not found"):
                ollama_client.chat_json(VISION, "describe", {})

    def test_connection_problems_have_friendly_messages(self):
        cases = [
            (requests.ConnectionError("refused"), "not running"),
            (requests.ConnectTimeout("slow connect"), "not running"),
            (requests.ReadTimeout("slow answer"), "too long"),
        ]
        for failure, expected in cases:
            with mock.patch("ollama_client.requests.request", side_effect=failure):
                with self.assertRaisesRegex(ollama_client.OllamaError, expected):
                    ollama_client.list_models()


class ParseSuggestionTests(unittest.TestCase):
    def test_good_answer(self):
        suggestion = tagger.parse_suggestion(GOOD_ANSWER)
        self.assertEqual(
            suggestion,
            tagger.Suggestion("Navy rain jacket", "Outerwear", 3, True, "Cool, wet and windy days"),
        )

    def test_tidies_harmless_variations(self):
        answer = dict(GOOD_ANSWER, name="  Navy   rain\njacket ", category=" outerwear ", warmth_rating=4.0)
        suggestion = tagger.parse_suggestion(answer)
        self.assertEqual((suggestion.name, suggestion.category, suggestion.warmth_rating), ("Navy rain jacket", "Outerwear", 4))

    def test_overlong_text_is_cut_to_the_database_limits(self):
        suggestion = tagger.parse_suggestion(dict(GOOD_ANSWER, name="x" * 500, weather_suitability="y" * 500))
        self.assertEqual((len(suggestion.name), len(suggestion.weather_suitability)), (80, 200))

    def test_missing_suitability_is_allowed(self):
        answer = {k: v for k, v in GOOD_ANSWER.items() if k != "weather_suitability"}
        self.assertEqual(tagger.parse_suggestion(answer).weather_suitability, "")

    def test_not_clothing_is_rejected_with_its_own_message(self):
        with self.assertRaisesRegex(tagger.TaggingError, "does not look like a clothing item"):
            tagger.parse_suggestion(dict(GOOD_ANSWER, is_clothing=False))

    def test_untrustworthy_fields_are_rejected(self):
        bad_changes = [
            {"name": ""},
            {"name": None},
            {"name": 42},
            {"category": "Spacesuit"},
            {"category": None},
            {"warmth_rating": 0},
            {"warmth_rating": 9},
            {"warmth_rating": 2.5},
            {"warmth_rating": "3"},
            {"warmth_rating": True},
            {"water_resistant": "yes"},
            {"water_resistant": None},
        ]
        for change in bad_changes:
            with self.subTest(change=change):
                with self.assertRaises(tagger.TaggingError):
                    tagger.parse_suggestion(dict(GOOD_ANSWER, **change))
        with self.assertRaises(tagger.TaggingError):
            tagger.parse_suggestion({})


class SuggestTests(unittest.TestCase):
    def test_sends_the_photo_and_schema_to_the_model(self):
        with mock.patch("ollama_client.requests.request", return_value=chat_response(json.dumps(GOOD_ANSWER))) as request:
            suggestion = tagger.suggest(PNG, VISION)
        self.assertEqual(suggestion.name, "Navy rain jacket")
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["format"], tagger.SCHEMA)
        self.assertEqual(base64.b64decode(payload["messages"][0]["images"][0]), PNG)

    def test_non_image_never_reaches_the_model(self):
        with mock.patch("ollama_client.requests.request") as request:
            with self.assertRaises(tagger.TaggingError):
                tagger.suggest(b"MZ not an image", VISION)
        request.assert_not_called()

    def test_ollama_problems_become_tagging_errors(self):
        with mock.patch("ollama_client.requests.request", side_effect=requests.ConnectionError("refused")):
            with self.assertRaisesRegex(tagger.TaggingError, "not running"):
                tagger.suggest(PNG, VISION)


if __name__ == "__main__":
    unittest.main()
