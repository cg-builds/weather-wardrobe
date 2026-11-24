"""App-level tests: run the real Streamlit script headlessly and check what the user would see.

Uses Streamlit's own test harness. The weather service and Ollama are faked, and each
test gets its own temporary data folder.
"""

import base64
import hashlib
import json
import logging
import re
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wardrobe  # noqa: E402

DAY = date(2026, 11, 11)
TEXT_MODEL = {"words:1b": ["completion"]}
OUTFIT = {
    "summary": "Layer up for the cold morning.",
    "outfit": [
        {"item_id": 1, "name": "hoodie", "category": "Mid layer", "wear_when": ["Morning"], "reason": "Cold start."},
        {"item_id": None, "name": "Any light waterproof jacket", "category": "Outerwear", "wear_when": ["Evening"], "reason": "Rain."},
    ],
    "warnings": ["Rain arrives in the evening."],
}
GENERIC_OUTFIT = {
    "summary": "General advice for a cool day.",
    "outfit": [
        {"item_id": None, "name": "Any long sleeve top", "category": "Top", "wear_when": [], "reason": "Cool."},
        {"item_id": None, "name": "Any long trousers", "category": "Bottom", "wear_when": [], "reason": "Cool."},
    ],
    "warnings": [],
}
# A real one pixel PNG, because the wardrobe grid draws each saved photo.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
VISION_MODEL = {"eyes:1b": ["completion", "vision"]}
TAG = {
    "is_clothing": True,
    "name": "Navy rain jacket",
    "category": "Outerwear",
    "warmth_rating": 3,
    "water_resistant": True,
    "weather_suitability": "Wet days",
    "colour": "Navy",
    "pattern": "Solid",
    "formality": 1,
}


def edit_key(index=0):
    """The widget key prefix of an item's edit form, as app.edit_key() makes it."""
    item = wardrobe.list_items()[index]
    return f"edit_{item.id}_{hashlib.sha256(repr(item).encode('utf-8')).hexdigest()[:8]}"


def outfit_of(*pieces):
    """A model answer that picks the given (item id, category) pairs for the whole day."""
    outfit = [{"item_id": i, "name": "x", "category": c, "wear_when": [], "reason": "Fits."} for i, c in pieces]
    return {"summary": "Dressed for the day.", "outfit": outfit, "warnings": []}


def json_response(data, status=200):
    fake = mock.Mock()
    fake.status_code = status
    fake.json.return_value = data
    fake.raise_for_status.return_value = None
    return fake


def fake_weather(url, params=None, timeout=None):
    if "geocoding" in url:
        return json_response({"results": [{"name": "Testville", "admin1": "Region", "country": "Nowhere", "latitude": 1.0, "longitude": 2.0}]})
    hours = range(24)
    return json_response(
        {
            "hourly": {
                "time": [f"{DAY.isoformat()}T{h:02d}:00" for h in hours],
                "temperature_2m": [5.0 if h < 12 else 12.0 for h in hours],
                "apparent_temperature": [3.0 if h < 12 else 11.0 for h in hours],
                "precipitation_probability": [80 if h >= 17 else 0 for h in hours],
                "precipitation": [1.0 if h >= 17 else 0.0 for h in hours],
                "wind_speed_10m": [10.0] * 24,
                "wind_gusts_10m": [20.0] * 24,
                "weather_code": [61 if h >= 17 else 3 for h in hours],
            }
        }
    )


class FakeOllama:
    """Stands in for requests.request as used by ollama_client."""

    def __init__(self, models=None, answer=None, chat_error=None, pull_error=None):
        self.models = models if models is not None else TEXT_MODEL
        self.answer = answer
        self.chat_error = chat_error
        self.pull_error = pull_error
        self.chats = 0
        self.prompt = ""  # the last prompt sent to the model
        self.pulled = []  # names of models asked for with /api/pull

    def pull(self, name):
        """A streamed download: progress lines, then success (the model is installed) or an error."""
        self.pulled.append(name)
        events = [
            {"status": "pulling manifest"},
            {"status": "pulling abc", "digest": "sha256:abc", "total": 2_000_000_000, "completed": 500_000_000},
        ]
        if self.pull_error:
            events.append({"error": self.pull_error})
        else:
            events += [{"status": "verifying sha256 digest"}, {"status": "success"}]
            self.models = {**self.models, name: ["completion", "vision"] if "vision" in name else ["completion"]}
        fake = mock.Mock()
        fake.status_code = 200
        fake.iter_lines.return_value = [globals()["json"].dumps(event).encode() for event in events]
        return fake

    def __call__(self, method, url, json=None, timeout=None, stream=False):
        if url.endswith("/api/pull"):
            return self.pull(json["model"])
        if url.endswith("/api/tags"):
            return json_response({"models": [{"name": name} for name in self.models]})
        if url.endswith("/api/show"):
            return json_response({"capabilities": self.models[json["model"]]})
        self.chats += 1
        self.prompt = json["messages"][0]["content"]
        if self.chat_error:
            return json_response({"error": self.chat_error}, status=500)
        return json_response({"message": {"content": globals()["json"].dumps(self.answer)}})


class AppTestCase(unittest.TestCase):
    def setUp(self):
        # Clearing Streamlit's cache outside a running app logs harmless warnings on every
        # test; silence warnings (errors still show) to keep the output readable.
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.start(mock.patch.object(wardrobe, "DATA_DIR", Path(folder.name) / "data"))
        self.start(mock.patch("requests.get", side_effect=fake_weather))
        st.cache_data.clear()
        self.addCleanup(st.cache_data.clear)

    def start(self, patcher):
        started = patcher.start()
        self.addCleanup(patcher.stop)
        return started

    def use_ollama(self, fake):
        self.start(mock.patch("requests.request", side_effect=fake))
        return fake

    def ollama_is_down(self):
        self.start(mock.patch("requests.request", side_effect=requests.ConnectionError("refused")))

    def open_app(self, city="Testville"):
        if city:
            wardrobe.set_setting("city", city)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        return app

    def click(self, app, label):
        (button,) = [b for b in app.button if b.label == label]
        app = button.click().run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        return app

    @staticmethod
    def texts(elements):
        return [str(element.value) for element in elements]

    def shown(self, app):
        """All visible body text, as one string."""
        kinds = (app.markdown, app.caption, app.info, app.warning, app.error, app.success, app.subheader)
        return "\n".join(text for kind in kinds for text in self.texts(kind))


class StartupTests(AppTestCase):
    def test_first_launch_with_nothing_saved_and_ollama_down(self):
        self.ollama_is_down()
        app = self.open_app(city="")
        self.assertIn("Enter a city in the sidebar to see the forecast.", self.texts(app.info))
        self.assertIn("Your wardrobe is empty. Add your first item above.", self.texts(app.info))

    def test_forecast_is_shown_for_the_saved_city(self):
        self.ollama_is_down()
        app = self.open_app()
        self.assertIn("Testville, Region, Nowhere", self.texts(app.subheader))
        self.assertIn("What to wear", self.texts(app.subheader))
        self.assertTrue(any("Rain likely in the evening" in text for text in self.texts(app.warning)))


class WeatherFailureTests(AppTestCase):
    def test_weather_service_down_shows_a_message_and_a_retry_button(self):
        self.ollama_is_down()
        self.start(mock.patch("requests.get", side_effect=requests.ConnectionError("no internet")))
        app = self.open_app()
        self.assertEqual(self.texts(app.error), ["Could not reach the weather service. Check your internet connection."])
        self.assertIn("Try again", [b.label for b in app.button])
        self.assertNotIn("What to wear", self.texts(app.subheader))

    def test_retry_recovers_once_the_service_is_back(self):
        self.ollama_is_down()
        get = self.start(mock.patch("requests.get", side_effect=requests.ConnectionError("no internet")))
        app = self.open_app()
        get.side_effect = fake_weather
        app = self.click(app, "Try again")
        self.assertEqual(self.texts(app.error), [])
        self.assertIn("Testville, Region, Nowhere", self.texts(app.subheader))

    def test_unknown_city(self):
        self.ollama_is_down()
        self.start(mock.patch("requests.get", return_value=json_response({})))
        app = self.open_app(city="Zzzz")
        self.assertTrue(any('No place found called "Zzzz"' in text for text in self.texts(app.warning)))


class OllamaFailureTests(AppTestCase):
    def test_ollama_not_running_is_explained_in_both_tabs(self):
        self.ollama_is_down()
        app = self.open_app()
        warnings = self.texts(app.warning)
        self.assertIn("Outfit recommendations unavailable: Ollama is not running. Start the Ollama app and try again.", warnings)
        self.assertIn(
            "Auto-fill from photo unavailable: Ollama is not running. Start the Ollama app and try again. "
            "You can still fill in the details by hand.",
            warnings,
        )
        self.assertNotIn("Recommend an outfit", [b.label for b in app.button])
        self.assertEqual([b.label for b in app.button].count("Check again"), 2)

    def test_check_again_recovers_once_ollama_is_started(self):
        request = self.start(mock.patch("requests.request", side_effect=requests.ConnectionError("refused")))
        app = self.open_app()
        request.side_effect = FakeOllama()
        app = app.button(key="retry_text_model").click().run()
        self.assertIn("Recommend an outfit", [b.label for b in app.button])

    def test_no_suitable_model_installed_offers_a_download(self):
        self.use_ollama(FakeOllama(models={"embed:1b": ["embedding"]}))
        app = self.open_app()
        infos = "\n".join(self.texts(app.info))
        self.assertIn("Outfit recommendations needs a text model, and none is installed yet. Download llama3.2 (about 2 GB)", infos)
        self.assertIn("Auto-fill from photo needs a vision model, and none is installed yet. Download llama3.2-vision (about 8 GB)", infos)
        labels = [b.label for b in app.button]
        self.assertIn("Download llama3.2", labels)
        self.assertIn("Download llama3.2-vision", labels)
        self.assertNotIn("ollama pull", infos)  # no terminal needed

    def test_download_button_installs_the_model_and_turns_the_feature_on(self):
        fake = self.use_ollama(FakeOllama(models={}))
        app = self.open_app()
        app = app.button(key="pull_text_model").click().run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        self.assertEqual(fake.pulled, ["llama3.2"])
        self.assertIn("Recommend an outfit", [b.label for b in app.button])
        self.assertIn("Outfit recommendations: using llama3.2, running on this PC.", self.shown(app))

    def test_failed_download_is_explained_and_can_be_retried(self):
        self.use_ollama(FakeOllama(models={}, pull_error="pull model manifest: file does not exist"))
        app = self.open_app()
        app = app.button(key="pull_vision_model").click().run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        self.assertIn(
            "The download of llama3.2-vision failed: pull model manifest: file does not exist", self.texts(app.error)
        )
        self.assertIn("Download llama3.2-vision", [b.label for b in app.button])

    def test_model_error_during_recommendation_is_shown_not_crashed(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        self.use_ollama(FakeOllama(chat_error="model requires more system memory"))
        app = self.click(self.open_app(), "Recommend an outfit")
        self.assertEqual(self.texts(app.error), ["Ollama reported an error: model requires more system memory"])
        self.assertIn("Recommend an outfit", [b.label for b in app.button])

    def test_unusable_model_answer_is_shown_not_crashed(self):
        self.use_ollama(FakeOllama(answer={"summary": "Wear clothes.", "outfit": [], "warnings": []}))
        app = self.click(self.open_app(), "Recommend an outfit")
        self.assertEqual(self.texts(app.error), ["The model did not suggest any clothes. Try again or pick another model."])


class RecommendationTests(AppTestCase):
    def test_empty_wardrobe_gets_general_advice(self):
        fake = self.use_ollama(FakeOllama(answer=GENERIC_OUTFIT))
        app = self.open_app()
        self.assertTrue(any("Your wardrobe is empty, so this will be general advice." in t for t in self.texts(app.caption)))
        app = self.click(app, "Recommend an outfit")
        shown = self.shown(app)
        self.assertIn("General advice for a cool day.", shown)
        self.assertIn("**Any long sleeve top**", shown)
        self.assertIn("Not in your wardrobe, a general suggestion.", shown)
        self.assertNotIn("From your wardrobe.", shown)
        self.assertEqual(fake.chats, 1)

    def test_wardrobe_items_and_gaps_are_labelled_differently(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        self.use_ollama(FakeOllama(answer=OUTFIT))
        app = self.click(self.open_app(), "Recommend an outfit")
        shown = self.shown(app)
        self.assertIn("**Grey hoodie**", shown)  # the wardrobe's name, not the model's "hoodie"
        self.assertIn("Mid layer. Wear: morning. From your wardrobe.", shown)
        self.assertIn("Outerwear. Wear: evening. Not in your wardrobe, a general suggestion.", shown)
        self.assertIn("Rain arrives in the evening.", self.texts(app.warning))
        self.assertIn("Refresh recommendation", [b.label for b in app.button])

    def test_recommendation_survives_a_restart_without_asking_the_model_again(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        fake = self.use_ollama(FakeOllama(answer=OUTFIT))
        self.click(self.open_app(), "Recommend an outfit")
        self.assertEqual(fake.chats, 1)

        reopened = self.open_app()  # a brand new browser session
        self.assertIn("**Grey hoodie**", self.shown(reopened))
        self.assertIn("Refresh recommendation", [b.label for b in reopened.button])
        self.assertEqual(fake.chats, 1)

    def test_saved_recommendation_is_dropped_when_the_wardrobe_changes(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        self.use_ollama(FakeOllama(answer=OUTFIT))
        self.click(self.open_app(), "Recommend an outfit")
        wardrobe.add_item("Blue jeans", "Bottom", 3, False)

        reopened = self.open_app()
        self.assertIn("Recommend an outfit", [b.label for b in reopened.button])
        self.assertNotIn("Layer up for the cold morning.", self.shown(reopened))

    def test_damaged_saved_recommendation_is_ignored(self):
        wardrobe.set_setting("recommendation", "{not json")
        self.use_ollama(FakeOllama(answer=OUTFIT))
        app = self.open_app()
        self.assertIn("Recommend an outfit", [b.label for b in app.button])


class WardrobeTabTests(AppTestCase):
    def test_add_and_see_an_item_by_hand_while_ollama_is_down(self):
        self.ollama_is_down()
        app = self.open_app()
        app.text_input(key="add_name_0").set_value("Navy rain jacket")
        app.selectbox(key="add_category_0").set_value("Outerwear")
        app.checkbox(key="add_water_0").check()
        (submit,) = [b for b in app.button if b.label == "Add to wardrobe"]
        app = submit.click().run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        self.assertIn('Added "Navy rain jacket" to your wardrobe.', self.texts(app.success))
        (item,) = wardrobe.list_items()
        self.assertEqual((item.name, item.category, item.warmth_rating, item.water_resistant), ("Navy rain jacket", "Outerwear", 3, True))
        self.assertIn("**Navy rain jacket**", self.shown(app))

    def test_empty_name_is_rejected_with_a_message(self):
        self.ollama_is_down()
        app = self.open_app()
        (submit,) = [b for b in app.button if b.label == "Add to wardrobe"]
        app = submit.click().run()
        self.assertIn("Give the item a name.", self.texts(app.error))
        self.assertEqual(wardrobe.list_items(), [])


class StyleTests(AppTestCase):
    def test_add_an_item_with_style_by_hand(self):
        self.ollama_is_down()
        app = self.open_app()
        app.text_input(key="add_name_0").set_value("Striped shirt")
        app.selectbox(key="add_0_colour").set_value("Navy")
        app.selectbox(key="add_0_pattern").set_value("Striped")
        app.selectbox(key="add_0_formality").set_value(3)
        (submit,) = [b for b in app.button if b.label == "Add to wardrobe"]
        app = submit.click().run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        (item,) = wardrobe.list_items()
        self.assertEqual((item.colour, item.pattern, item.formality), ("Navy", "Striped", 3))
        self.assertIn("Style: Navy, striped, smart casual", self.texts(app.caption))

    def test_style_can_be_set_later_on_an_existing_item(self):
        self.ollama_is_down()
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        app = self.open_app()
        self.assertIn("Style: not set", self.texts(app.caption))
        key = edit_key()
        app.selectbox(key=f"{key}_colour").set_value("Grey")
        app.selectbox(key=f"{key}_pattern").set_value("Solid")
        app.selectbox(key=f"{key}_formality").set_value(2)
        app = app.button(key=f"{key}_save").click().run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        self.assertIn('Saved "Grey hoodie".', self.texts(app.success))
        self.assertEqual(wardrobe.list_items()[0].style_label, "Grey, solid, casual")
        self.assertIn("Style: Grey, solid, casual", self.texts(app.caption))
        # The form now starts from the saved values.
        self.assertEqual(app.selectbox(key=f"{edit_key()}_colour").value, "Grey")

    def test_missing_style_is_filled_in_from_saved_photos(self):
        wardrobe.add_item("Rain jacket", "Outerwear", 3, True, TINY_PNG)
        wardrobe.add_item("Work jacket", "Outerwear", 3, False, TINY_PNG, colour="Black")
        wardrobe.add_item("No photo tee", "Top", 2, False)
        wardrobe.add_item("Done tee", "Top", 2, False, TINY_PNG, colour="White", pattern="Solid", formality=2)
        fake = self.use_ollama(FakeOllama(models=VISION_MODEL, answer=TAG))
        app = self.click(self.open_app(), "Fill in style details from photos (2)")
        self.assertEqual(fake.chats, 2)
        self.assertIn("Style details are now complete for 2 of 2 items.", self.texts(app.success))
        by_name = {item.name: item.style_label for item in wardrobe.list_items()}
        self.assertEqual(by_name["Rain jacket"], "Navy, solid, sporty")
        self.assertEqual(by_name["Work jacket"], "Black, solid, sporty")  # the colour set by hand is kept
        self.assertEqual(by_name["No photo tee"], "")
        self.assertFalse(any(b.label.startswith("Fill in style details") for b in app.button))

    def test_photos_that_cannot_be_read_are_reported_and_left_as_they_were(self):
        wardrobe.add_item("Rain jacket", "Outerwear", 3, True, TINY_PNG)
        self.use_ollama(FakeOllama(models=VISION_MODEL, chat_error="out of memory"))
        app = self.click(self.open_app(), "Fill in style details from photos (1)")
        self.assertIn(
            "Style details are now complete for 0 of 1 items. Set the rest by hand with the Edit button on each item.",
            self.texts(app.success),
        )
        self.assertEqual(wardrobe.list_items()[0].style_label, "")

    def test_fill_in_button_needs_a_vision_model(self):
        wardrobe.add_item("Rain jacket", "Outerwear", 3, True, TINY_PNG)
        self.use_ollama(FakeOllama())  # a text model only
        app = self.open_app()
        self.assertFalse(any(b.label.startswith("Fill in style details") for b in app.button))

    def test_recommendation_says_why_the_colours_work(self):
        wardrobe.add_item("Red knit", "Mid layer", 4, False, colour="Red", pattern="Solid", formality=2)
        wardrobe.add_item("White tee", "Top", 2, False)  # colour read from the name
        wardrobe.add_item("Blue jeans", "Bottom", 3, False)
        self.use_ollama(FakeOllama(answer=outfit_of((1, "Mid layer"), (2, "Top"), (3, "Bottom"))))
        app = self.click(self.open_app(), "Recommend an outfit")
        self.assertIn(
            "**Why it works:** Red is the one accent colour, set against neutral white and denim.", self.shown(app)
        )

    def test_clashing_piece_is_swapped_and_the_swap_is_explained(self):
        wardrobe.add_item("Red tee", "Top", 2, False)
        wardrobe.add_item("White tee", "Top", 2, False)
        wardrobe.add_item("Yellow shorts", "Bottom", 2, False)
        self.use_ollama(FakeOllama(answer=outfit_of((1, "Top"), (3, "Bottom"))))
        shown = self.shown(self.click(self.open_app(), "Recommend an outfit"))
        # The plan for the day lists pieces as bullets. The wardrobe grid below it still shows every item.
        self.assertIn("- White tee", shown)
        self.assertNotIn("- Red tee", shown)
        self.assertIn("Chosen over Red tee: it suits the same weather", shown)
        self.assertNotIn("Style note:", shown)

    def test_clash_that_cannot_be_fixed_is_pointed_out(self):
        wardrobe.add_item("Red tee", "Top", 2, False)
        wardrobe.add_item("Yellow shorts", "Bottom", 2, False)
        self.use_ollama(FakeOllama(answer=outfit_of((1, "Top"), (2, "Bottom"))))
        app = self.click(self.open_app(), "Recommend an outfit")
        self.assertIn(
            "Style note: Red and yellow are hard to wear together (Red tee, Yellow shorts).", self.texts(app.info)
        )
        self.assertNotIn("Why it works", self.shown(app))


class EditTests(AppTestCase):
    def test_every_detail_of_an_item_can_be_changed(self):
        self.ollama_is_down()
        wardrobe.add_item("Grey hoodie", "Top", 2, False, TINY_PNG)
        app = self.open_app()
        key = edit_key()
        app.text_input(key=f"{key}_name").set_value("Navy rain jacket")
        app.selectbox(key=f"{key}_category").set_value("Outerwear")
        app.select_slider(key=f"{key}_warmth").set_value(3)
        app.checkbox(key=f"{key}_water").check()
        app.text_input(key=f"{key}_suitability").set_value("Wet days")
        app.selectbox(key=f"{key}_colour").set_value("Navy")
        app = app.button(key=f"{key}_save").click().run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        self.assertIn('Saved "Navy rain jacket".', self.texts(app.success))
        (item,) = wardrobe.list_items()
        self.assertEqual(
            (item.name, item.category, item.warmth_rating, item.water_resistant, item.weather_suitability, item.colour),
            ("Navy rain jacket", "Outerwear", 3, True, "Wet days", "Navy"),
        )
        self.assertIsNotNone(wardrobe.image_file(item))  # the photo is kept
        self.assertIn("**Navy rain jacket**", self.shown(app))

    def test_bad_edit_is_rejected_with_a_message(self):
        self.ollama_is_down()
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        app = self.open_app()
        key = edit_key()
        app.text_input(key=f"{key}_name").set_value("   ")
        app = app.button(key=f"{key}_save").click().run()
        self.assertIn("Give the item a name.", self.texts(app.error))
        self.assertEqual(wardrobe.list_items()[0].name, "Grey hoodie")


class OccasionTests(AppTestCase):
    def setUp(self):
        super().setUp()
        wardrobe.add_item("Grey hoodie", "Mid layer", 3, False, colour="Grey", pattern="Solid", formality=1)
        wardrobe.add_item("Navy knit", "Mid layer", 3, False, colour="Navy", pattern="Solid", formality=3)
        self.fake = self.use_ollama(FakeOllama(answer=outfit_of((1, "Mid layer"))))

    def test_no_occasion_is_picked_at_first(self):
        app = self.open_app()
        self.assertEqual(app.segmented_control(key="occasion").value, "Anything")
        app = self.click(app, "Recommend an outfit")
        self.assertNotIn("OCCASION", self.fake.prompt)
        self.assertIn("- Grey hoodie", self.shown(app))

    def test_work_swaps_the_sporty_piece_and_is_remembered(self):
        app = self.open_app()
        app = app.segmented_control(key="occasion").set_value("Work").run()
        app = self.click(app, "Recommend an outfit")
        self.assertIn("OCCASION: Work.", self.fake.prompt)
        shown = self.shown(app)
        self.assertIn("- Navy knit", shown)
        self.assertNotIn("- Grey hoodie", shown)
        self.assertIn("Chosen over Grey hoodie: it suits the same weather and goes better with the occasion", shown)
        self.assertEqual(wardrobe.get_setting("occasion"), "Work")

        reopened = self.open_app()  # a brand new browser session
        self.assertEqual(reopened.segmented_control(key="occasion").value, "Work")
        self.assertIn("- Navy knit", self.shown(reopened))
        self.assertEqual(self.fake.chats, 1)

    def test_changing_the_occasion_asks_for_a_new_outfit(self):
        app = self.click(self.open_app(), "Recommend an outfit")
        app = app.segmented_control(key="occasion").set_value("Gym").run()
        self.assertIn("Recommend an outfit", [b.label for b in app.button])


class FeelTests(AppTestCase):
    def test_runs_cold_adjusts_feels_like_and_the_prompt(self):
        fake = self.use_ollama(FakeOllama(answer=GENERIC_OUTFIT))
        app = self.open_app()
        app = app.select_slider(key="feel_offset").set_value(-2).run()
        self.assertIn(
            "Feels like values are adjusted for you: 2°C colder than the forecast. Change this in the sidebar.",
            self.texts(app.caption),
        )
        feels = [metric.value for metric in app.metric if metric.label == "Feels like"]
        self.assertEqual(feels[0], "1°C")  # the morning feels like 3°C, minus 2
        self.assertEqual(wardrobe.get_setting("feel_offset"), "-2")
        self.click(app, "Recommend an outfit")
        self.assertIn("This person runs cold", fake.prompt)
        self.assertEqual(self.open_app().select_slider(key="feel_offset").value, -2)

    def test_damaged_saved_adjustment_falls_back_to_none(self):
        self.ollama_is_down()
        wardrobe.set_setting("feel_offset", "lots")
        app = self.open_app()
        self.assertEqual(app.select_slider(key="feel_offset").value, 0)
        self.assertFalse(any("adjusted for you" in text for text in self.texts(app.caption)))

    def test_too_cold_nudges_the_adjustment_and_asks_for_a_new_outfit(self):
        self.use_ollama(FakeOllama(answer=GENERIC_OUTFIT))
        app = self.click(self.click(self.open_app(), "Recommend an outfit"), "Too cold")
        self.assertIn(
            "Noted. Outfits are now picked for weather that feels 1°C colder. Ask for a new outfit to use it.",
            self.texts(app.success),
        )
        self.assertEqual(app.select_slider(key="feel_offset").value, -1)
        self.assertEqual(wardrobe.get_setting("feel_offset"), "-1")
        self.assertIn("Recommend an outfit", [b.label for b in app.button])

    def test_too_warm_at_the_limit_says_so(self):
        self.use_ollama(FakeOllama(answer=GENERIC_OUTFIT))
        wardrobe.set_setting("feel_offset", "5")
        app = self.click(self.click(self.open_app(), "Recommend an outfit"), "Too warm")
        self.assertIn("The adjustment is already at its limit: 5°C warmer.", self.texts(app.success))
        self.assertEqual(wardrobe.get_setting("feel_offset"), "5")

    def test_just_right_keeps_the_outfit_and_hides_the_question(self):
        fake = self.use_ollama(FakeOllama(answer=GENERIC_OUTFIT))
        app = self.click(self.open_app(), "Recommend an outfit")
        self.assertIn("**Wore it? How did it feel?**", self.shown(app))
        app = self.click(app, "Just right")
        self.assertIn("Good to hear. Outfits stay matched to how the weather feels to you now.", self.texts(app.success))
        self.assertIn("General advice for a cool day.", self.shown(app))
        self.assertNotIn("Too cold", [b.label for b in app.button])
        reopened = self.open_app()
        self.assertNotIn("Too cold", [b.label for b in reopened.button])
        self.assertEqual(fake.chats, 1)


class LaundryTests(AppTestCase):
    def test_clothes_in_the_wash_are_left_out_of_outfits(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        wardrobe.add_item("Navy knit", "Mid layer", 4, False)
        wardrobe.set_in_wash(1, True)
        fake = self.use_ollama(FakeOllama(answer=outfit_of((1, "Mid layer"), (2, "Mid layer"))))
        app = self.click(self.open_app(), "Recommend an outfit")
        self.assertNotIn("Grey hoodie", fake.prompt)
        self.assertIn("2 | Navy knit", fake.prompt)
        shown = self.shown(app)
        self.assertIn("- Navy knit", shown)
        self.assertNotIn("- Grey hoodie", shown)  # the model's pick of a washed item is dropped

    def test_everything_in_the_wash_means_general_advice(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        wardrobe.set_in_wash(1, True)
        fake = self.use_ollama(FakeOllama(answer=GENERIC_OUTFIT))
        app = self.open_app()
        self.assertTrue(any("Everything is in the wash, so this will be general advice." in t for t in self.texts(app.caption)))
        self.click(app, "Recommend an outfit")
        self.assertIn("the wardrobe is empty", fake.prompt)

    def test_switch_puts_an_item_in_the_wash_and_laundry_done_clears_it(self):
        self.ollama_is_down()
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        wardrobe.add_item("Navy knit", "Mid layer", 4, False)
        app = self.open_app()
        self.assertNotIn("Laundry done", [b.label for b in app.button])
        app = app.toggle(key="wash_1").set_value(True).run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        self.assertEqual([item.in_wash for item in wardrobe.list_items()], [True, False])
        self.assertIn("1 in the wash, so left out of outfits.", self.texts(app.caption))

        app = self.click(app, "Laundry done")
        self.assertIn("Marked 1 item as clean.", self.texts(app.success))
        self.assertFalse(any(item.in_wash for item in wardrobe.list_items()))
        self.assertIs(app.toggle(key="wash_1").value, False)
        self.assertNotIn("Laundry done", [b.label for b in app.button])

    def test_putting_clothes_in_the_wash_asks_for_a_new_outfit(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        self.use_ollama(FakeOllama(answer=OUTFIT))
        app = self.click(self.open_app(), "Recommend an outfit")
        app = app.toggle(key="wash_1").set_value(True).run()
        self.assertIn("Recommend an outfit", [b.label for b in app.button])


class WearHistoryTests(AppTestCase):
    def test_answering_how_it_felt_logs_the_outfit_as_worn(self):
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        wardrobe.add_item("Blue jeans", "Bottom", 3, False)
        fake = self.use_ollama(FakeOllama(answer=outfit_of((1, "Mid layer"))))
        app = self.click(self.open_app(), "Recommend an outfit")
        self.assertIn("Not worn yet", self.texts(app.caption))
        app = self.click(app, "Just right")
        self.assertIn(
            "Logged 1 piece as worn today. Good to hear. Outfits stay matched to how the weather feels to you now.",
            self.texts(app.success),
        )
        self.assertEqual(wardrobe.wear_summary(), {1: wardrobe.Wear(1, DAY)})
        self.assertIn("- Grey hoodie", self.shown(app))  # logging a wear keeps the outfit

        # The next recommendation tells the model when the hoodie was last worn.
        app = self.click(app, "Refresh recommendation")
        self.assertRegex(fake.prompt, r"1 \| Grey hoodie \|.*\| today\n")
        self.assertRegex(fake.prompt, r"2 \| Blue jeans \|.*\| not recently\n")

    def test_wardrobe_shows_how_often_and_when_each_item_was_worn(self):
        self.ollama_is_down()
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        wardrobe.add_item("Navy knit", "Mid layer", 4, False)
        wardrobe.record_wear([1], date.today() - timedelta(days=5))
        wardrobe.record_wear([1], date.today() - timedelta(days=1))
        captions = self.texts(self.open_app().caption)
        self.assertIn("Worn 2 times, last yesterday", captions)
        self.assertIn("Not worn yet", captions)

    def test_tomorrows_outfit_cannot_be_logged_as_worn(self):
        self.start(mock.patch("requests.get", side_effect=two_day_weather))
        wardrobe.add_item("Grey hoodie", "Mid layer", 4, False)
        self.use_ollama(FakeOllama(answer=OUTFIT))
        app = self.open_app()
        (day,) = [radio for radio in app.radio if radio.label == "Day"]
        app = day.set_value("Tomorrow").run()
        app = self.click(app, "Recommend an outfit")
        self.assertIn("**Grey hoodie**", self.shown(app))
        self.assertNotIn("Wore it? How did it feel?", self.shown(app))
        self.assertNotIn("Just right", [b.label for b in app.button])


class TripTests(AppTestCase):
    def setUp(self):
        super().setUp()
        self.ollama_is_down()  # the packing list is plain rules and must not need Ollama
        self.start(mock.patch("requests.get", side_effect=lambda *a, **k: weather_for_days(6, *a, **k)))

    def add_clothes(self):
        wardrobe.add_item("White tee", "Top", 2, False, colour="White")
        wardrobe.add_item("Grey tee", "Top", 2, False, colour="Grey")
        wardrobe.add_item("Navy jeans", "Bottom", 3, False, colour="Navy")
        wardrobe.add_item("Grey hoodie", "Mid layer", 3, False, colour="Grey")
        wardrobe.add_item("Navy rain jacket", "Outerwear", 2, True, colour="Navy")
        wardrobe.add_item("White trainers", "Footwear", 3, False, colour="White")

    def open_trip(self):
        wardrobe.set_setting("trip_city", "Testville")
        return self.open_app(city="")

    def test_trip_tab_asks_where_to_go(self):
        app = self.open_app(city="")
        self.assertIn("Type where you are going to get a packing list.", self.texts(app.info))

    def test_packing_list_covers_the_first_four_days_from_the_wardrobe(self):
        self.add_clothes()
        app = self.open_trip()
        self.assertIn("Packing list for Testville", self.texts(app.subheader))
        self.assertIn(
            "Wed 11 Nov to Sat 14 Nov, 4 days. 6 things to pack, 6 from your wardrobe. Tick them off as they go in the bag.",
            self.texts(app.caption),
        )
        labels = [box.label for box in app.checkbox]
        self.assertIn("Navy rain jacket, worn every day", labels)  # rain every evening
        self.assertIn("White tee, worn 2 of 4 days", labels)
        self.assertIn("Grey tee, worn 2 of 4 days", labels)
        self.assertIn("Navy jeans, worn every day", labels)  # the only bottoms, so a wash is suggested below
        self.assertIn("Light rain, feels like 3°C to 11°C, 80% chance of rain", self.texts(app.caption))
        self.assertTrue(any("not enough bottoms for 4 days" in text for text in self.texts(app.warning)))

    def test_a_longer_trip_says_when_to_plan_a_wash(self):
        self.add_clothes()
        app = self.open_trip()
        app = app.date_input(key="trip_dates").set_value((DAY, DAY + timedelta(days=5))).run()
        self.assertEqual([str(e.value) for e in app.exception], [])
        self.assertTrue(any("6 days." in text for text in self.texts(app.caption)))
        self.assertTrue(any("not enough tops for 6 days" in text for text in self.texts(app.warning)))
        headings = [text for text in self.texts(app.markdown) if re.fullmatch(r"\*\*\w+day \d+ November\*\*", text)]
        self.assertEqual(len(headings), 6)  # one plan for each day of the trip

    def test_empty_wardrobe_gets_general_suggestions(self):
        app = self.open_trip()
        self.assertTrue(any("Your wardrobe is empty, so this is general advice." in text for text in self.texts(app.caption)))
        self.assertIn("Any top, pack 2. Not in your wardrobe, a general suggestion.", [box.label for box in app.checkbox])

    def test_ticking_a_piece_keeps_it_ticked(self):
        self.add_clothes()
        app = self.open_trip()
        (box,) = [box for box in app.checkbox if box.label.startswith("White trainers")]
        app = box.check().run()
        (box,) = [box for box in app.checkbox if box.label.startswith("White trainers")]
        self.assertTrue(box.value)

    def test_weather_service_down_on_the_trip_tab(self):
        self.start(mock.patch("requests.get", side_effect=requests.ConnectionError("no internet")))
        app = self.open_trip()
        self.assertEqual(self.texts(app.error), ["Could not reach the weather service. Check your internet connection."])
        self.assertIsNotNone(app.button(key="trip_retry"))

    def test_trip_city_is_remembered(self):
        app = self.open_app(city="")
        app = app.text_input(key="trip_city").input("Testville").run()
        self.assertIn("Packing list for Testville", self.texts(app.subheader))
        self.assertEqual(wardrobe.get_setting("trip_city"), "Testville")


def weather_for_days(count, url, params=None, timeout=None):
    """fake_weather, with the same hours repeated for each of count days from DAY."""
    response = fake_weather(url, params, timeout)
    data = response.json.return_value
    if "hourly" in data:
        hourly = data["hourly"]
        one_day = hourly["time"]
        hourly["time"] = [
            stamp.replace(DAY.isoformat(), (DAY + timedelta(days=offset)).isoformat())
            for offset in range(count)
            for stamp in one_day
        ]
        for field in hourly:
            if field != "time":
                hourly[field] = hourly[field] * count
    return response


def two_day_weather(url, params=None, timeout=None):
    """fake_weather, with the same hours again for the day after DAY."""
    return weather_for_days(2, url, params, timeout)


if __name__ == "__main__":
    unittest.main()
