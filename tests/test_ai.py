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
import wardrobe  # noqa: E402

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
        def fake_request(method, url, json=None, timeout=None, stream=False):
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

    @staticmethod
    def stream(events, status=200):
        """A streamed /api/pull reply. Events are dicts, or bytes sent as they are."""
        fake = mock.Mock()
        fake.status_code = status
        fake.iter_lines.return_value = [e if isinstance(e, bytes) else json.dumps(e).encode() for e in events]
        return fake

    def pull(self, reply):
        seen = []
        with mock.patch("ollama_client.requests.request", return_value=reply) as request:
            try:
                ollama_client.pull_model("small:1b", seen.append)
            finally:
                self.assertTrue(reply.close.called)  # the connection is always released
        return request, seen

    def test_pull_streams_from_this_computer_and_reports_progress_over_all_parts(self):
        reply = self.stream(
            [
                {"status": "pulling manifest"},
                {"status": "pulling a", "digest": "sha256:a", "total": 300, "completed": 150},
                b"",  # blank keep-alive lines are skipped
                {"status": "pulling a", "digest": "sha256:a", "total": 300, "completed": 300},
                {"status": "pulling b", "digest": "sha256:b", "total": 100},
                {"status": "verifying sha256 digest"},
                {"status": "success"},
                {"status": "ignored after success"},
            ]
        )
        request, seen = self.pull(reply)
        self.assertEqual(request.call_args.args[:2], ("POST", "http://127.0.0.1:11434/api/pull"))
        self.assertEqual(request.call_args.kwargs["json"], {"model": "small:1b", "stream": True})
        self.assertIs(request.call_args.kwargs["stream"], True)
        self.assertEqual(
            [(p.status, p.completed, p.total) for p in seen],
            [
                ("pulling manifest", 0, 0),
                ("pulling a", 150, 300),
                ("pulling a", 300, 300),
                ("pulling b", 300, 400),
                ("verifying sha256 digest", 300, 400),
                ("success", 300, 400),
            ],
        )
        self.assertIsNone(seen[0].fraction)
        self.assertEqual(seen[1].fraction, 0.5)

    def test_pull_error_line_is_reported_with_ollamas_reason(self):
        reply = self.stream([{"status": "pulling manifest"}, {"error": "pull model manifest: file does not exist"}])
        with self.assertRaisesRegex(ollama_client.OllamaError, "small:1b failed: pull model manifest: file does not exist"):
            self.pull(reply)

    def test_pull_refused_by_ollama_is_reported(self):
        reply = self.stream([], status=500)
        reply.json.return_value = {"error": "no space left on device"}
        with self.assertRaisesRegex(ollama_client.OllamaError, "no space left on device"):
            self.pull(reply)

    def test_pull_that_ends_early_or_breaks_says_it_can_carry_on(self):
        with self.assertRaisesRegex(ollama_client.OllamaError, "stopped before it finished. Try again"):
            self.pull(self.stream([{"status": "pulling manifest"}]))
        broken = self.stream([])
        broken.iter_lines.side_effect = requests.ConnectionError("reset")
        with self.assertRaisesRegex(ollama_client.OllamaError, "stopped part way. Try again"):
            self.pull(broken)
        with self.assertRaisesRegex(ollama_client.OllamaError, "could not be read"):
            self.pull(self.stream([b"not json"]))

    def test_pull_when_ollama_is_down(self):
        with mock.patch("ollama_client.requests.request", side_effect=requests.ConnectionError("refused")):
            with self.assertRaisesRegex(ollama_client.OllamaError, "Ollama is not running"):
                ollama_client.pull_model("small:1b", lambda progress: None)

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


class ParseStyleTests(unittest.TestCase):
    STYLED_ANSWER = dict(GOOD_ANSWER, colour="Navy", pattern="Solid", formality=1)

    def test_style_details_are_read(self):
        suggestion = tagger.parse_suggestion(self.STYLED_ANSWER)
        self.assertEqual((suggestion.colour, suggestion.pattern, suggestion.formality), ("Navy", "Solid", 1))

    def test_tidies_harmless_variations(self):
        suggestion = tagger.parse_suggestion(dict(GOOD_ANSWER, colour=" navy ", pattern="STRIPED", formality=3.0))
        self.assertEqual((suggestion.colour, suggestion.pattern, suggestion.formality), ("Navy", "Striped", 3))

    def test_unusable_style_is_left_unknown_without_losing_the_rest(self):
        bad_changes = [
            {"colour": "Turquoise"},
            {"colour": None},
            {"colour": 7},
            {"pattern": "Zigzag"},
            {"pattern": ["Solid"]},
            {"formality": 0},
            {"formality": 9},
            {"formality": 2.5},
            {"formality": "3"},
            {"formality": True},
        ]
        for change in bad_changes:
            with self.subTest(change=change):
                suggestion = tagger.parse_suggestion(dict(self.STYLED_ANSWER, **change))
                (field,) = change
                self.assertFalse(getattr(suggestion, field))
                self.assertEqual(suggestion.name, "Navy rain jacket")
                # The other two details are still used.
                self.assertEqual(sum(map(bool, (suggestion.colour, suggestion.pattern, suggestion.formality))), 2)

    def test_schema_only_offers_the_wardrobe_lists(self):
        properties = tagger.SCHEMA["properties"]
        self.assertEqual(properties["colour"]["enum"], list(wardrobe.COLOURS))
        self.assertEqual(properties["pattern"]["enum"], list(wardrobe.PATTERNS))
        self.assertEqual(properties["formality"]["enum"], [1, 2, 3, 4, 5])
        self.assertLessEqual({"colour", "pattern", "formality"}, set(tagger.SCHEMA["required"]))

    def test_prompt_names_every_colour_and_pattern(self):
        for word in (*wardrobe.COLOURS, *wardrobe.PATTERNS):
            with self.subTest(word=word):
                self.assertIn(word, tagger.PROMPT)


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
