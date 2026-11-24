"""Unit tests for recommender.py. No Ollama needed: HTTP calls are mocked."""

import json
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ollama_client  # noqa: E402
import recommender  # noqa: E402
import wardrobe  # noqa: E402
import weather  # noqa: E402

MODEL = ollama_client.Model("words:1b", ("completion",))
PERIODS = ["Morning", "Afternoon", "Evening"]


def period(name, start, end, low, high, rain_chance=0, rain_mm=0.0, wind=10.0):
    return weather.Period(name, start, end, low, high, (low + high) / 2, wind, wind + 10, rain_chance, rain_mm, 2)


FORECAST = weather.DayForecast(
    day=date(2026, 11, 11),
    periods=(
        period("Morning", 6, 12, 4.0, 9.0),
        period("Afternoon", 12, 17, 18.0, 20.0),
        period("Evening", 17, 23, 10.0, 14.0, rain_chance=80, rain_mm=3.0),
    ),
    hourly=(),
)


def item(item_id, name, category, warmth=3, water=False, suits=""):
    return wardrobe.Item(item_id, name, category, warmth, water, None, "2026-11-11", suits)


ITEMS = [
    item(1, "White tee", "Top", 2),
    item(2, "Grey hoodie", "Mid layer", 4),
    item(3, "Navy rain jacket", "Outerwear", 3, True, "Cool, wet and windy days"),
    item(4, "Blue jeans", "Bottom", 3),
    item(5, "White sneakers", "Footwear", 3),
]


def piece(item_id, name, category, wear_when=PERIODS, reason="Because."):
    return {"item_id": item_id, "name": name, "category": category, "wear_when": list(wear_when), "reason": reason}


GOOD_ANSWER = {
    "summary": "Layer up for a cold start, then peel back at midday.",
    "outfit": [
        piece(3, "rain jacket", "Outerwear", ["Morning", "Evening"]),
        piece(1, "tee", "Top"),
        piece(2, "hoodie", "Mid layer", ["Morning", "Evening"]),
        piece(4, "jeans", "Bottom"),
        piece(5, "sneakers", "Footwear"),
        piece(None, "Any compact umbrella", "Accessory", ["Evening"]),
    ],
    "warnings": ["Rain arrives in the evening, so keep the jacket with you."],
}


def parse(answer, items=ITEMS, alerts=()):
    return recommender.parse_recommendation(answer, items, PERIODS, list(alerts))


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.alerts = weather.build_alerts(FORECAST, weather.Units())
        self.prompt = recommender.build_prompt(FORECAST, weather.Units(), ITEMS, self.alerts)

    def test_contains_each_period_of_weather(self):
        self.assertIn("- Morning (06:00 to 12:00): Partly cloudy, 4°C to 9°C", self.prompt)
        self.assertIn("- Evening (17:00 to 23:00)", self.prompt)
        self.assertIn("rain chance 80% (3.0 mm)", self.prompt)
        self.assertIn("swing 16°C", self.prompt)

    def test_contains_the_computed_weather_changes(self):
        self.assertEqual(len(self.alerts), 2)
        for alert in self.alerts:
            self.assertIn(f"- {alert}", self.prompt)

    def test_contains_every_wardrobe_item_with_its_id(self):
        self.assertIn("3 | Navy rain jacket | Outerwear | 3 | yes | Cool, wet and windy days", self.prompt)
        self.assertIn("1 | White tee | Top | 2 | no | not stated", self.prompt)

    def test_uses_the_users_units(self):
        prompt = recommender.build_prompt(FORECAST, weather.Units(imperial=True), ITEMS, [])
        self.assertIn("39°F to 48°F", prompt)
        self.assertNotIn("°C", prompt)
        self.assertIn("None. The weather is steady all day.", prompt)

    def test_empty_wardrobe_asks_for_generic_suggestions_only(self):
        prompt = recommender.build_prompt(FORECAST, weather.Units(), [], [])
        self.assertIn("the wardrobe is empty, so every piece must be a generic suggestion with item_id null", prompt)

    def test_schema_limits_periods_and_categories(self):
        piece_schema = recommender.build_schema(["Morning", "Evening"])["properties"]["outfit"]["items"]["properties"]
        self.assertEqual(piece_schema["wear_when"]["items"]["enum"], ["Morning", "Evening"])
        self.assertEqual(piece_schema["category"]["enum"], list(wardrobe.CATEGORIES))

    def test_last_worn_is_listed_for_each_item(self):
        last_worn = {1: date(2026, 11, 10), 2: date(2026, 11, 7), 4: date(2026, 11, 11)}
        prompt = recommender.build_prompt(FORECAST, weather.Units(), ITEMS, self.alerts, last_worn=last_worn)
        self.assertIn("| formality | last worn", prompt)
        self.assertRegex(prompt, r"\n1 \| White tee \|.*\| yesterday\n")
        self.assertRegex(prompt, r"\n2 \| Grey hoodie \|.*\| 4 days ago\n")
        self.assertRegex(prompt, r"\n4 \| Blue jeans \|.*\| today\n")
        self.assertRegex(prompt, r"\n5 \| White sneakers \|.*\| not recently\n")
        self.assertIn("Do not repeat a top, mid layer, bottom or dress worn in the last 2 days", prompt)

    def test_worn_ago(self):
        today = date(2026, 11, 11)
        self.assertEqual(recommender.worn_ago(today, today), "today")
        self.assertEqual(recommender.worn_ago(date(2026, 11, 12), today), "today")  # never in the future
        self.assertEqual(recommender.worn_ago(date(2026, 11, 10), today), "yesterday")
        self.assertEqual(recommender.worn_ago(date(2026, 10, 31), today), "11 days ago")

    def test_no_occasion_and_no_adjustment_add_nothing(self):
        self.assertNotIn("OCCASION", self.prompt)
        self.assertNotIn("runs cold", self.prompt)
        self.assertNotIn("runs warm", self.prompt)

    def test_occasion_asks_for_its_formality(self):
        prompt = recommender.build_prompt(FORECAST, weather.Units(), ITEMS, self.alerts, "Work")
        self.assertIn(
            "OCCASION: Work. Every piece except outerwear and accessories should be smart casual to business in formality.",
            prompt,
        )

    def test_feels_like_adjustment_is_explained(self):
        cold = weather.personalise(FORECAST, -2)
        prompt = recommender.build_prompt(cold, weather.Units(), ITEMS, self.alerts)
        self.assertIn("feels like 4°C", prompt)  # the morning feels like 6.5°C, minus 2
        self.assertIn("This person runs cold, so every feels like value above is already 2°C lower", prompt)
        warm = recommender.build_prompt(weather.personalise(FORECAST, 3), weather.Units(imperial=True), ITEMS, [])
        self.assertIn("This person runs warm, so every feels like value above is already 5°F higher", warm)


class ParseTests(unittest.TestCase):
    def test_good_answer(self):
        result = parse(GOOD_ANSWER)
        self.assertEqual(result.summary, GOOD_ANSWER["summary"])
        self.assertEqual(result.warnings, ("Rain arrives in the evening, so keep the jacket with you.",))
        # Sorted by layer, and real items carry the wardrobe's own names.
        self.assertEqual(
            [p.name for p in result.pieces],
            ["White tee", "Grey hoodie", "Navy rain jacket", "Blue jeans", "White sneakers", "Any compact umbrella"],
        )
        self.assertEqual([p.item.id if p.item else None for p in result.pieces], [1, 2, 3, 4, 5, None])

    def test_layers_per_period(self):
        result = parse(GOOD_ANSWER)
        self.assertEqual([p.name for p in result.worn_in("Afternoon")], ["White tee", "Blue jeans", "White sneakers"])
        self.assertIn("Grey hoodie", [p.name for p in result.worn_in("Morning")])
        self.assertIn("Any compact umbrella", [p.name for p in result.worn_in("Evening")])

    def test_when_label(self):
        by_name = {p.name: recommender.when_label(p, PERIODS) for p in parse(GOOD_ANSWER).pieces}
        self.assertEqual(by_name["White tee"], "All day")
        self.assertEqual(by_name["Grey hoodie"], "Morning and evening")
        self.assertEqual(by_name["Any compact umbrella"], "Evening")

    def test_invented_id_becomes_a_generic_suggestion_never_a_wardrobe_item(self):
        answer = dict(GOOD_ANSWER, outfit=[piece(999, "Red parka", "Outerwear")])
        (only,) = parse(answer).pieces
        self.assertEqual((only.name, only.item), ("Red parka", None))

    def test_id_given_as_text_or_float_still_matches(self):
        answer = dict(GOOD_ANSWER, outfit=[piece("4", "x", "Bottom"), piece(5.0, "y", "Footwear")])
        self.assertEqual([p.item.id for p in parse(answer).pieces], [4, 5])

    def test_wrong_category_from_model_is_overridden_for_real_items(self):
        answer = dict(GOOD_ANSWER, outfit=[piece(4, "jeans", "Accessory")])
        self.assertEqual(parse(answer).pieces[0].category, "Bottom")

    def test_duplicates_are_dropped(self):
        answer = dict(
            GOOD_ANSWER,
            outfit=[piece(1, "a", "Top"), piece(1, "b", "Top"), piece(None, "Any scarf", "Accessory"), piece(None, "any SCARF", "Accessory")],
        )
        self.assertEqual([p.name for p in parse(answer).pieces], ["White tee", "Any scarf"])

    def test_unknown_or_missing_periods_fall_back_to_all_day(self):
        answer = dict(
            GOOD_ANSWER,
            outfit=[piece(1, "a", "Top", ["Midnight"]), piece(4, "b", "Bottom", []), dict(piece(5, "c", "Footwear"), wear_when="Morning")],
        )
        for parsed in parse(answer).pieces:
            self.assertEqual(parsed.wear_when, tuple(PERIODS))

    def test_period_order_follows_the_day(self):
        answer = dict(GOOD_ANSWER, outfit=[piece(2, "a", "Mid layer", ["Evening", "Morning"])])
        self.assertEqual(parse(answer).pieces[0].wear_when, ("Morning", "Evening"))

    def test_junk_entries_are_skipped(self):
        junk = ["text", None, {"item_id": None, "name": "", "category": "Top"}, piece(None, "Hat", "Spacesuit"), piece(None, "Hat", ["Top"])]
        answer = dict(GOOD_ANSWER, outfit=junk + [piece(1, "tee", "Top")])
        self.assertEqual([p.name for p in parse(answer).pieces], ["White tee"])

    def test_no_usable_pieces_is_an_error(self):
        for outfit in ([], None, "tee and jeans", [piece(None, "", "Top")]):
            with self.subTest(outfit=outfit):
                with self.assertRaises(recommender.RecommendationError):
                    parse(dict(GOOD_ANSWER, outfit=outfit))

    def test_missing_warnings_fall_back_to_the_computed_alerts(self):
        alerts = ["Rain likely in the evening: 80% chance, about 3.0 mm."]
        for warnings in ([], None, ["", "   "]):
            with self.subTest(warnings=warnings):
                self.assertEqual(parse(dict(GOOD_ANSWER, warnings=warnings), alerts=alerts).warnings, tuple(alerts))

    def test_model_warnings_win_when_present(self):
        self.assertEqual(len(parse(GOOD_ANSWER, alerts=["Computed alert."]).warnings), 1)
        self.assertNotIn("Computed alert.", parse(GOOD_ANSWER, alerts=["Computed alert."]).warnings)

    def test_empty_wardrobe_gives_an_all_generic_outfit(self):
        answer = dict(GOOD_ANSWER, outfit=[piece(None, "Any warm sweater", "Mid layer"), piece(7, "Made up", "Top")])
        result = parse(answer, items=[])
        self.assertEqual([p.name for p in result.pieces], ["Made up", "Any warm sweater"])
        self.assertTrue(all(p.item is None for p in result.pieces))

    def test_saved_copy_round_trips_through_the_same_checks(self):
        original = parse(GOOD_ANSWER)
        saved = json.loads(json.dumps(recommender.as_answer(original)))
        self.assertEqual(parse(saved), original)

    def test_saved_copy_of_a_deleted_item_is_no_longer_shown_as_owned(self):
        saved = recommender.as_answer(parse(GOOD_ANSWER))
        without_hoodie = [i for i in ITEMS if i.name != "Grey hoodie"]
        hoodie = next(p for p in parse(saved, items=without_hoodie).pieces if p.name == "Grey hoodie")
        self.assertIsNone(hoodie.item)

    def test_long_output_is_capped(self):
        answer = {
            "summary": "s" * 2000,
            "outfit": [piece(None, f"Generic thing {n}", "Accessory", reason="r" * 2000) for n in range(40)],
            "warnings": ["w" * 2000] * 40,
        }
        result = parse(answer)
        self.assertEqual(len(result.summary), recommender.MAX_SUMMARY_LENGTH)
        self.assertEqual(len(result.pieces), recommender.MAX_PIECES)
        self.assertEqual(len(result.pieces[0].reason), recommender.MAX_REASON_LENGTH)
        self.assertEqual(len(result.warnings), recommender.MAX_WARNINGS)
        self.assertEqual(len(result.warnings[0]), recommender.MAX_WARNING_LENGTH)


def styled(item_id, name, category, colour, pattern="Solid", formality=2, warmth=2):
    return wardrobe.Item(item_id, name, category, warmth, False, None, "2026-11-11", "", colour, pattern, formality)


RED_TEE = styled(11, "Red tee", "Top", "Red")
WHITE_TEE = styled(12, "White tee", "Top", "White")
YELLOW_SHORTS = styled(13, "Yellow shorts", "Bottom", "Yellow")
CLASHING_ANSWER = {
    "summary": "A warm day, so the red tee and yellow shorts are enough.",
    "outfit": [
        piece(11, "tee", "Top", reason="Light for the heat."),
        piece(13, "shorts", "Bottom", reason="Pairs with the Red tee on a hot day."),
        piece(None, "Any sun hat", "Accessory", ["Afternoon"], reason="Shade at midday."),
    ],
    "warnings": ["Take the Red Tee off the line before the evening rain."],
}


class StyleTests(unittest.TestCase):
    def test_prompt_lists_style_details_and_guesses_colour_from_the_name(self):
        items = [styled(3, "Rain shell", "Outerwear", "Navy", "Striped", 1), *ITEMS[:1]]
        prompt = recommender.build_prompt(FORECAST, weather.Units(), items, [])
        self.assertIn("| water resistant | suits | colour | pattern | formality", prompt)
        self.assertIn("3 | Rain shell | Outerwear | 2 | no | not stated | Navy | Striped | Sporty", prompt)
        self.assertIn("1 | White tee | Top | 2 | no | not stated | White | unknown | unknown", prompt)
        self.assertIn("prefer ones that look good together", prompt)

    def test_outfit_that_already_works_is_returned_untouched(self):
        result = parse(GOOD_ANSWER)
        self.assertIs(recommender.restyle(result, ITEMS), result)

    def test_clashing_piece_is_swapped_for_an_equivalent_one(self):
        items = [RED_TEE, WHITE_TEE, YELLOW_SHORTS]
        result = recommender.restyle(parse(CLASHING_ANSWER, items=items), items)
        self.assertEqual([p.name for p in result.pieces], ["White tee", "Yellow shorts", "Any sun hat"])
        tee, shorts, hat = result.pieces
        self.assertEqual(tee.item, WHITE_TEE)
        self.assertEqual(tee.wear_when, tuple(PERIODS))
        self.assertEqual(
            tee.reason, "Chosen over Red tee: it suits the same weather and goes better with the rest of the outfit."
        )
        self.assertEqual((hat.item, hat.wear_when, hat.reason), (None, ("Afternoon",), "Shade at midday."))
        # Nothing the model wrote still talks about the piece that was dropped.
        self.assertEqual(result.summary, "A warm day, so the White tee and yellow shorts are enough.")
        self.assertEqual(shorts.reason, "Pairs with the White tee on a hot day.")
        self.assertEqual(result.warnings, ("Take the White tee off the line before the evening rain.",))

    def test_swap_text_stays_within_the_length_limits(self):
        long_name = "Red " + "x" * 76
        items = [styled(11, long_name, "Top", "Red"), styled(12, "White " + "y" * 74, "Top", "White"), YELLOW_SHORTS]
        answer = dict(CLASHING_ANSWER, summary=" ".join([long_name] * 4), warnings=[" ".join([long_name] * 3)])
        result = recommender.restyle(parse(answer, items=items), items)
        self.assertLessEqual(len(result.summary), recommender.MAX_SUMMARY_LENGTH)
        self.assertLessEqual(len(result.warnings[0]), recommender.MAX_WARNING_LENGTH)
        self.assertLessEqual(len(result.pieces[0].reason), recommender.MAX_REASON_LENGTH)

    def test_name_inside_a_longer_word_is_not_replaced(self):
        items = [styled(11, "Red", "Top", "Red"), styled(12, "White", "Top", "White"), YELLOW_SHORTS]
        answer = dict(CLASHING_ANSWER, summary="Prepared for heat: the red top it is.", warnings=[])
        result = recommender.restyle(parse(answer, items=items), items)
        self.assertEqual(result.summary, "Prepared for heat: the White top it is.")

    def test_clash_with_no_equivalent_item_is_kept(self):
        items = [RED_TEE, YELLOW_SHORTS, styled(14, "White parka", "Outerwear", "White", warmth=5)]
        result = parse(CLASHING_ANSWER, items=items)
        self.assertIs(recommender.restyle(result, items), result)

    def test_restyled_outfit_survives_being_saved_and_reloaded(self):
        items = [RED_TEE, WHITE_TEE, YELLOW_SHORTS]
        result = recommender.restyle(parse(CLASHING_ANSWER, items=items), items)
        saved = json.loads(json.dumps(recommender.as_answer(result)))
        self.assertEqual(parse(saved, items=items), result)


class RecommendTests(unittest.TestCase):
    def test_fresh_recommendation_is_restyled(self):
        items = [RED_TEE, WHITE_TEE, YELLOW_SHORTS]
        with mock.patch("ollama_client.requests.request", return_value=self.fake_chat(CLASHING_ANSWER)):
            result = recommender.recommend(FORECAST, weather.Units(), items, MODEL)
        self.assertEqual([p.name for p in result.pieces], ["White tee", "Yellow shorts", "Any sun hat"])

    def fake_chat(self, answer):
        fake = mock.Mock()
        fake.status_code = 200
        fake.json.return_value = {"message": {"content": json.dumps(answer)}}
        return fake

    def test_sends_prompt_and_schema_and_returns_checked_result(self):
        with mock.patch("ollama_client.requests.request", return_value=self.fake_chat(GOOD_ANSWER)) as request:
            result = recommender.recommend(FORECAST, weather.Units(), ITEMS, MODEL)
        self.assertEqual(len(result.pieces), 6)
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "words:1b")
        self.assertEqual(payload["format"], recommender.build_schema(PERIODS))
        self.assertIn("Navy rain jacket", payload["messages"][0]["content"])
        self.assertNotIn("images", payload["messages"][0])
        self.assertNotIn("num_ctx", payload["options"])

    def test_large_wardrobe_asks_for_a_bigger_context_window(self):
        many = [item(n, f"Item number {n} with a fairly long name", "Top") for n in range(1, 301)]
        with mock.patch("ollama_client.requests.request", return_value=self.fake_chat(GOOD_ANSWER)) as request:
            recommender.recommend(FORECAST, weather.Units(), many, MODEL)
        self.assertEqual(request.call_args.kwargs["json"]["options"]["num_ctx"], recommender.LONG_PROMPT_CONTEXT)

    def test_ollama_problems_become_recommendation_errors(self):
        with mock.patch("ollama_client.requests.request", side_effect=requests.ConnectionError("refused")):
            with self.assertRaisesRegex(recommender.RecommendationError, "not running"):
                recommender.recommend(FORECAST, weather.Units(), ITEMS, MODEL)


if __name__ == "__main__":
    unittest.main()
