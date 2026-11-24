"""Unit tests for wardrobe.py. Each test gets its own temporary data folder."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import wardrobe  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"fake image body"
JPG = b"\xff\xd8\xff\xe0" + b"fake image body"


class WardrobeTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data_dir = Path(folder.name) / "data"
        patcher = mock.patch.object(wardrobe, "DATA_DIR", self.data_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def stored_images(self):
        folder = self.data_dir / wardrobe.IMAGES_FOLDER
        return sorted(folder.iterdir()) if folder.exists() else []


class ItemTests(WardrobeTestCase):
    def test_add_then_list_round_trip(self):
        item_id = wardrobe.add_item("  Navy rain jacket ", "Outerwear", 3, True)
        (item,) = wardrobe.list_items()
        self.assertEqual(item.id, item_id)
        self.assertEqual((item.name, item.category, item.warmth_rating), ("Navy rain jacket", "Outerwear", 3))
        self.assertIs(item.water_resistant, True)
        self.assertIsNone(item.image_path)
        self.assertEqual(item.warmth_label, "Medium")
        self.assertTrue(item.created_at)

    def test_list_is_grouped_by_category_then_name(self):
        wardrobe.add_item("Wool socks", "Accessory", 4, False)
        wardrobe.add_item("white tee", "Top", 1, False)
        wardrobe.add_item("Parka", "Outerwear", 5, True)
        wardrobe.add_item("Black tee", "Top", 1, False)
        self.assertEqual([i.name for i in wardrobe.list_items()], ["Black tee", "white tee", "Parka", "Wool socks"])

    def test_empty_wardrobe_lists_nothing(self):
        self.assertEqual(wardrobe.list_items(), [])

    def test_invalid_input_is_rejected_and_nothing_is_stored(self):
        bad_inputs = [
            ("", "Top", 3),
            ("   ", "Top", 3),
            ("x" * 81, "Top", 3),
            ("Tee", "Spacesuit", 3),
            ("Tee", "Top", 0),
            ("Tee", "Top", 6),
            ("Tee", "Top", 2.5),
            ("Tee", "Top", True),
        ]
        for name, category, warmth in bad_inputs:
            with self.subTest(name=name[:10], category=category, warmth=warmth):
                with self.assertRaises(wardrobe.WardrobeError):
                    wardrobe.add_item(name, category, warmth, False)
        self.assertEqual(wardrobe.list_items(), [])

    def test_name_is_stored_as_data_not_sql(self):
        name = "Robert'); DROP TABLE clothing_items;--"
        wardrobe.add_item(name, "Top", 2, False)
        self.assertEqual(wardrobe.list_items()[0].name, name)

    def test_delete_removes_only_that_item(self):
        keep = wardrobe.add_item("Keep", "Top", 2, False)
        gone = wardrobe.add_item("Gone", "Top", 2, False)
        self.assertTrue(wardrobe.delete_item(gone))
        self.assertEqual([i.id for i in wardrobe.list_items()], [keep])

    def test_delete_missing_item_returns_false(self):
        self.assertFalse(wardrobe.delete_item(999))

    def test_database_constraint_backs_up_the_python_validation(self):
        wardrobe.list_items()  # creates the database
        connection = sqlite3.connect(self.data_dir / wardrobe.DB_NAME)
        self.addCleanup(connection.close)
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO clothing_items (name, category, warmth_rating) VALUES ('Tee', 'Top', 9)"
            )


class WeatherSuitabilityTests(WardrobeTestCase):
    def test_suitability_round_trip_and_default(self):
        wardrobe.add_item("Parka", "Outerwear", 5, True, weather_suitability="  Freezing, snowy days ")
        wardrobe.add_item("Tee", "Top", 1, False)
        tee, parka = wardrobe.list_items()
        self.assertEqual(parka.weather_suitability, "Freezing, snowy days")
        self.assertEqual(tee.weather_suitability, "")

    def test_overlong_suitability_is_rejected(self):
        with self.assertRaises(wardrobe.WardrobeError):
            wardrobe.add_item("Tee", "Top", 1, False, weather_suitability="x" * 201)
        self.assertEqual(wardrobe.list_items(), [])

    def test_database_from_before_the_column_existed_is_upgraded_in_place(self):
        self.data_dir.mkdir(parents=True)
        old = sqlite3.connect(self.data_dir / wardrobe.DB_NAME)
        old.executescript(
            """
            CREATE TABLE clothing_items (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
                warmth_rating INTEGER NOT NULL, water_resistant INTEGER NOT NULL DEFAULT 0,
                image_path TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO clothing_items (name, category, warmth_rating) VALUES ('Old tee', 'Top', 2);
            """
        )
        old.close()

        (item,) = wardrobe.list_items()
        self.assertEqual((item.name, item.weather_suitability), ("Old tee", ""))
        wardrobe.add_item("New parka", "Outerwear", 5, True, weather_suitability="Snow")
        self.assertEqual([i.weather_suitability for i in wardrobe.list_items()], ["", "Snow"])


class StyleTests(WardrobeTestCase):
    def test_style_round_trip_and_default(self):
        wardrobe.add_item("Shirt", "Top", 2, False, colour="Navy", pattern="Striped", formality=3)
        wardrobe.add_item("Tee", "Top", 1, False)
        shirt, tee = wardrobe.list_items()
        self.assertEqual((shirt.colour, shirt.pattern, shirt.formality), ("Navy", "Striped", 3))
        self.assertEqual((shirt.styled, shirt.style_label), (True, "Navy, striped, smart casual"))
        self.assertEqual((tee.colour, tee.pattern, tee.formality), ("", "", 0))
        self.assertEqual((tee.styled, tee.style_label), (False, ""))

    def test_partly_known_style(self):
        wardrobe.add_item("Tee", "Top", 1, False, colour="Red")
        (tee,) = wardrobe.list_items()
        self.assertEqual((tee.styled, tee.style_label), (False, "Red"))

    def test_style_outside_the_lists_is_rejected_and_nothing_is_stored(self):
        bad_styles = [
            {"colour": "Turquoise"},
            {"colour": "navy"},
            {"pattern": "Zigzag"},
            {"formality": 6},
            {"formality": -1},
            {"formality": 2.5},
            {"formality": "3"},
            {"formality": True},
        ]
        for bad in bad_styles:
            with self.subTest(bad=bad):
                with self.assertRaises(wardrobe.WardrobeError):
                    wardrobe.add_item("Tee", "Top", 1, False, **bad)
        self.assertEqual(wardrobe.list_items(), [])

    def test_set_style_changes_only_that_item(self):
        tee = wardrobe.add_item("Tee", "Top", 1, False, colour="Red", pattern="Solid", formality=2)
        other = wardrobe.add_item("Zip hoodie", "Mid layer", 4, False)
        self.assertTrue(wardrobe.set_style(tee, "Blue", "Graphic", 1))
        by_id = {item.id: item for item in wardrobe.list_items()}
        self.assertEqual(by_id[tee].style_label, "Blue, graphic, sporty")
        self.assertEqual(by_id[other].style_label, "")
        self.assertTrue(wardrobe.set_style(tee, "", "", 0))  # back to unknown is allowed
        self.assertFalse(wardrobe.list_items()[0].styled)

    def test_set_style_rejects_bad_values_and_missing_items(self):
        tee = wardrobe.add_item("Tee", "Top", 1, False, colour="Red")
        for bad in [("Turquoise", "", 0), ("Red", "Zigzag", 0), ("Red", "", 9)]:
            with self.subTest(bad=bad):
                with self.assertRaises(wardrobe.WardrobeError):
                    wardrobe.set_style(tee, *bad)
        self.assertEqual(wardrobe.list_items()[0].colour, "Red")
        self.assertFalse(wardrobe.set_style(999, "Red", "Solid", 2))


class UpdateTests(WardrobeTestCase):
    def test_update_changes_every_detail_but_keeps_the_photo(self):
        tee = wardrobe.add_item("Tee", "Top", 1, False, PNG)
        other = wardrobe.add_item("Zip hoodie", "Mid layer", 4, False)
        photo = next(item.image_path for item in wardrobe.list_items() if item.id == tee)
        self.assertTrue(
            wardrobe.update_item(tee, "  Navy rain jacket ", "Outerwear", 3, True, " Wet days ", "Navy", "Solid", 1)
        )
        by_id = {item.id: item for item in wardrobe.list_items()}
        updated = by_id[tee]
        self.assertEqual(
            (updated.name, updated.category, updated.warmth_rating, updated.water_resistant, updated.weather_suitability),
            ("Navy rain jacket", "Outerwear", 3, True, "Wet days"),
        )
        self.assertEqual(updated.style_label, "Navy, solid, sporty")
        self.assertEqual(updated.image_path, photo)
        self.assertEqual(len(self.stored_images()), 1)
        self.assertEqual(by_id[other].name, "Zip hoodie")

    def test_update_rejects_bad_details_and_changes_nothing(self):
        tee = wardrobe.add_item("Tee", "Top", 1, False)
        good = ("Tee", "Top", 1, False, "", "", "", 0)
        bad_cases = {
            "empty name": ("  ",),
            "long name": ("x" * (wardrobe.MAX_NAME_LENGTH + 1),),
            "category": ("Tee", "Hat"),
            "warmth": ("Tee", "Top", 6),
            "warmth bool": ("Tee", "Top", True),
            "suitability": ("Tee", "Top", 1, False, "x" * (wardrobe.MAX_SUITABILITY_LENGTH + 1)),
            "colour": ("Tee", "Top", 1, False, "", "Turquoise"),
            "formality": ("Tee", "Top", 1, False, "", "", "", 9),
        }
        for case, bad in bad_cases.items():
            with self.subTest(case=case):
                with self.assertRaises(wardrobe.WardrobeError):
                    wardrobe.update_item(tee, *bad, *good[len(bad):])
        (item,) = wardrobe.list_items()
        self.assertEqual((item.name, item.category, item.warmth_rating), ("Tee", "Top", 1))

    def test_update_of_a_missing_item_returns_false(self):
        self.assertFalse(wardrobe.update_item(999, "Tee", "Top", 1, False))

    def test_database_from_before_the_style_columns_existed_is_upgraded_in_place(self):
        self.data_dir.mkdir(parents=True)
        old = sqlite3.connect(self.data_dir / wardrobe.DB_NAME)
        old.executescript(
            """
            CREATE TABLE clothing_items (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
                warmth_rating INTEGER NOT NULL, water_resistant INTEGER NOT NULL DEFAULT 0,
                image_path TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                weather_suitability TEXT NOT NULL DEFAULT ''
            );
            INSERT INTO clothing_items (name, category, warmth_rating, weather_suitability)
            VALUES ('Old tee', 'Top', 2, 'Warm days');
            """
        )
        old.close()

        (item,) = wardrobe.list_items()
        self.assertEqual((item.name, item.weather_suitability, item.style_label), ("Old tee", "Warm days", ""))
        self.assertTrue(wardrobe.set_style(item.id, "White", "Solid", 2))
        self.assertEqual(wardrobe.list_items()[0].style_label, "White, solid, casual")

    def test_database_constraint_backs_up_the_formality_validation(self):
        wardrobe.list_items()  # creates the database
        connection = sqlite3.connect(self.data_dir / wardrobe.DB_NAME)
        self.addCleanup(connection.close)
        with self.assertRaises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO clothing_items (name, category, warmth_rating, formality) VALUES ('Tee', 'Top', 2, 9)"
            )


class ImageTests(WardrobeTestCase):
    def test_photo_is_saved_under_a_generated_name(self):
        wardrobe.add_item("Tee", "Top", 1, False, PNG)
        wardrobe.add_item("Jeans", "Bottom", 3, False, JPG)
        jeans, tee = wardrobe.list_items()[1], wardrobe.list_items()[0]
        self.assertTrue(tee.image_path.startswith("images/") and tee.image_path.endswith(".png"))
        self.assertTrue(jeans.image_path.endswith(".jpg"))
        self.assertEqual(wardrobe.image_file(tee).read_bytes(), PNG)
        self.assertEqual(len(self.stored_images()), 2)

    def test_non_image_is_rejected_and_nothing_is_stored(self):
        with self.assertRaises(wardrobe.WardrobeError):
            wardrobe.add_item("Tee", "Top", 1, False, b"MZ this is not an image")
        self.assertEqual(wardrobe.list_items(), [])
        self.assertEqual(self.stored_images(), [])

    def test_oversized_photo_is_rejected(self):
        with mock.patch.object(wardrobe, "MAX_IMAGE_BYTES", 10):
            with self.assertRaises(wardrobe.WardrobeError):
                wardrobe.add_item("Tee", "Top", 1, False, PNG)
        self.assertEqual(self.stored_images(), [])

    def test_delete_removes_the_photo_file(self):
        item_id = wardrobe.add_item("Tee", "Top", 1, False, PNG)
        self.assertEqual(len(self.stored_images()), 1)
        wardrobe.delete_item(item_id)
        self.assertEqual(self.stored_images(), [])

    def test_photo_is_cleaned_up_if_the_database_insert_fails(self):
        wardrobe.list_items()  # creates the database
        with mock.patch.object(wardrobe, "DB_NAME", "missing_folder/wardrobe.db"):
            with self.assertRaises(wardrobe.WardrobeError):
                wardrobe.add_item("Tee", "Top", 1, False, PNG)
        self.assertEqual(self.stored_images(), [])

    def test_image_path_outside_the_images_folder_is_never_touched(self):
        outside = self.data_dir.parent / "precious.txt"
        self.data_dir.mkdir(parents=True)
        outside.write_text("keep me")
        item = wardrobe.Item(1, "Evil", "Top", 1, False, "../precious.txt", "")
        self.assertIsNone(wardrobe.image_file(item))
        wardrobe._remove_image("../precious.txt")
        self.assertTrue(outside.exists())

    def test_missing_photo_file_is_reported_as_no_photo(self):
        wardrobe.add_item("Tee", "Top", 1, False, PNG)
        self.stored_images()[0].unlink()
        self.assertIsNone(wardrobe.image_file(wardrobe.list_items()[0]))


class SettingsTests(WardrobeTestCase):
    def test_default_then_set_then_overwrite(self):
        self.assertEqual(wardrobe.get_setting("city"), "")
        self.assertEqual(wardrobe.get_setting("city", "Nowhere"), "Nowhere")
        wardrobe.set_setting("city", "Chicago")
        wardrobe.set_setting("city", "Paris")
        self.assertEqual(wardrobe.get_setting("city"), "Paris")


if __name__ == "__main__":
    unittest.main()
