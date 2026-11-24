"""Unit tests for packing.py. Plain rules, so no network and no model."""

import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import packing  # noqa: E402
import wardrobe  # noqa: E402
import weather  # noqa: E402

START = date(2026, 11, 24)


def day(index, feels=(8.0, 14.0, 10.0), rain=0, wind=10.0):
    """A forecast for trip day `index` with the given feels like per period (morning, afternoon, evening)."""
    periods = tuple(
        weather.Period(
            name=name,
            start_hour=start,
            end_hour=end,
            temp_min=feel,
            temp_max=feel,
            feels_like=feel,
            wind_max=wind,
            gust_max=wind,
            rain_chance=rain,
            rain_mm=0.0,
            code=63 if rain >= 50 else 2,
        )
        for (name, (start, end)), feel in zip(weather.PERIODS.items(), feels)
    )
    return weather.DayForecast(day=START + timedelta(days=index), periods=periods, hourly=())


def trip(count, **kwargs):
    return [day(index, **kwargs) for index in range(count)]


def item(item_id, name, category, warmth=3, water=False, colour="", pattern="", formality=0, in_wash=False):
    return wardrobe.Item(
        id=item_id,
        name=name,
        category=category,
        warmth_rating=warmth,
        water_resistant=water,
        image_path=None,
        created_at="2026-11-01",
        colour=colour,
        pattern=pattern,
        formality=formality,
        in_wash=in_wash,
    )


WARDROBE = [
    item(1, "White tee", "Top", 2, colour="White"),
    item(2, "Grey tee", "Top", 2, colour="Grey"),
    item(3, "Black tee", "Top", 2, colour="Black"),
    item(4, "Navy jeans", "Bottom", 3, colour="Navy"),
    item(5, "Beige chinos", "Bottom", 3, colour="Beige"),
    item(6, "Grey hoodie", "Mid layer", 3, colour="Grey"),
    item(7, "Navy rain jacket", "Outerwear", 2, water=True, colour="Navy"),
    item(8, "Wool coat", "Outerwear", 5, colour="Black"),
    item(9, "White trainers", "Footwear", 3, colour="White"),
    item(10, "Beanie", "Accessory", 4, colour="Black"),
    item(11, "Umbrella", "Accessory", 1, water=True, colour="Black"),
]


def names(trip_day):
    return [piece.name for piece in trip_day.pieces]


class WarmthTests(unittest.TestCase):
    def test_warmer_weather_needs_lighter_clothes(self):
        self.assertEqual([packing.warmth_for(c) for c in (30, 22, 18, 16, 12, 9, 5, 2, 0, -10)], [1, 1, 2, 2, 3, 3, 4, 4, 5, 5])


class RewearTests(unittest.TestCase):
    def test_every_day_has_a_full_outfit(self):
        result = packing.build(trip(5), WARDROBE)
        self.assertEqual([d.day for d in result.days], [START + timedelta(days=i) for i in range(5)])
        for trip_day in result.days:
            categories = {piece.category for piece in trip_day.pieces}
            self.assertTrue({"Top", "Bottom", "Footwear"} <= categories, names(trip_day))

    def test_tops_are_worn_twice_with_a_day_off_between(self):
        result = packing.build(trip(4), WARDROBE)
        tops = [next(p.name for p in d.pieces if p.category == "Top") for d in result.days]
        self.assertEqual(len(set(tops)), 2)  # two tops cover four days
        for yesterday, today in zip(tops, tops[1:]):
            self.assertNotEqual(yesterday, today)
        self.assertTrue(all(len(p.days) <= 2 for p in result.pieces if p.category == "Top"))

    def test_shoes_and_bottoms_are_reused_instead_of_packing_more(self):
        result = packing.build(trip(6), WARDROBE)
        (shoes,) = [p for p in result.pieces if p.category == "Footwear"]
        self.assertEqual(len(shoes.days), 6)
        bottoms = [p for p in result.pieces if p.category == "Bottom"]
        self.assertEqual(sorted(len(p.days) for p in bottoms), [3, 3])

    def test_running_out_of_tops_says_to_plan_a_wash(self):
        result = packing.build(trip(8), WARDROBE)  # three tops, worn twice each, cover six days
        self.assertTrue(any("not enough tops for 8 days" in note and "Plan a wash" in note for note in result.notes))
        self.assertEqual(len([p for p in result.pieces if p.category == "Top"]), 3)
        self.assertEqual(len(result.days[-1].pieces), len(result.days[0].pieces))  # still dressed every day

    def test_a_short_trip_has_no_laundry_note(self):
        self.assertEqual(packing.build(trip(3), WARDROBE).notes, ())


class WeatherTests(unittest.TestCase):
    def test_warm_dry_days_need_no_layers(self):
        result = packing.build(trip(2, feels=(20.0, 26.0, 22.0)), WARDROBE)
        for trip_day in result.days:
            self.assertEqual({p.category for p in trip_day.pieces}, {"Top", "Bottom", "Footwear"})

    def test_cold_days_add_a_mid_layer_a_warm_coat_and_a_warm_accessory(self):
        result = packing.build(trip(1, feels=(-2.0, 4.0, 0.0)), WARDROBE)
        self.assertIn("Grey hoodie", names(result.days[0]))
        self.assertIn("Wool coat", names(result.days[0]))
        self.assertIn("Beanie", names(result.days[0]))

    def test_rain_brings_the_waterproof_jacket(self):
        result = packing.build(trip(1, feels=(12.0, 16.0, 14.0), rain=80), WARDROBE)
        self.assertIn("Navy rain jacket", names(result.days[0]))
        self.assertNotIn("Umbrella", names(result.days[0]))  # the jacket already keeps the rain off

    def test_rain_with_only_a_warm_coat_adds_the_umbrella(self):
        no_shell = [i for i in WARDROBE if i.id != 7]
        result = packing.build(trip(1, feels=(2.0, 6.0, 4.0), rain=80), no_shell)
        self.assertIn("Wool coat", names(result.days[0]))
        self.assertIn("Umbrella", names(result.days[0]))

    def test_mixed_trip_packs_the_coat_once_for_the_cold_days_only(self):
        forecasts = [day(0, feels=(20.0, 25.0, 22.0)), day(1, feels=(0.0, 5.0, 2.0)), day(2, feels=(1.0, 6.0, 3.0))]
        result = packing.build(forecasts, WARDROBE)
        (coat,) = [p for p in result.pieces if p.name == "Wool coat"]
        self.assertEqual(coat.days, (START + timedelta(days=1), START + timedelta(days=2)))

    def test_feels_like_adjustment_changes_the_packing(self):
        mild = trip(1, feels=(16.0, 18.0, 17.0))
        self.assertNotIn("Grey hoodie", names(packing.build(mild, WARDROBE).days[0]))
        cold_person = [weather.personalise(forecast, -3) for forecast in mild]
        self.assertIn("Grey hoodie", names(packing.build(cold_person, WARDROBE).days[0]))


class GapAndStyleTests(unittest.TestCase):
    def test_empty_wardrobe_gives_general_suggestions_with_how_many_to_pack(self):
        result = packing.build(trip(5, feels=(4.0, 8.0, 6.0), rain=80), [])
        self.assertTrue(all(piece.item is None for piece in result.pieces))
        by_name = {piece.name: piece for piece in result.pieces}
        self.assertEqual(by_name["Any top"].quantity, 3)  # five days, a top for every two
        self.assertEqual(by_name["Any waterproof jacket"].quantity, 1)
        self.assertIn("Any sweater or fleece", by_name)

    def test_dresses_are_used_when_there_are_no_bottoms(self):
        dresses = [item(1, "Blue dress", "Dress", 2), item(2, "Black dress", "Dress", 2), item(3, "Flats", "Footwear", 2)]
        result = packing.build(trip(2, feels=(20.0, 24.0, 22.0)), dresses)
        self.assertEqual([names(d) for d in result.days], [["Blue dress", "Flats"], ["Black dress", "Flats"]])

    def test_occasion_keeps_sporty_pieces_out_of_a_work_trip(self):
        clothes = [
            item(1, "Gym tee", "Top", 2, formality=1),
            item(2, "Oxford shirt", "Top", 2, formality=4),
            item(3, "Trousers", "Bottom", 3, formality=4),
            item(4, "Loafers", "Footwear", 3, formality=4),
        ]
        result = packing.build(trip(1, feels=(18.0, 20.0, 19.0)), clothes, "Work")
        self.assertEqual(names(result.days[0]), ["Oxford shirt", "Trousers", "Loafers"])

    def test_clashing_colours_are_avoided_when_something_else_fits(self):
        clothes = [
            item(1, "Red tee", "Top", 2, colour="Red"),
            item(2, "Yellow trousers", "Bottom", 3, colour="Yellow"),
            item(3, "Navy trousers", "Bottom", 3, colour="Navy"),
            item(4, "Black shoes", "Footwear", 3, colour="Black"),
        ]
        result = packing.build(trip(1, feels=(18.0, 20.0, 19.0)), clothes)
        self.assertIn("Navy trousers", names(result.days[0]))

    def test_clothes_in_the_wash_are_packed_with_a_reminder(self):
        clothes = [item(1, "Only tee", "Top", 2, in_wash=True), item(2, "Jeans", "Bottom", 3), item(3, "Shoes", "Footwear", 3)]
        result = packing.build(trip(1, feels=(18.0, 20.0, 19.0)), clothes)
        self.assertIn("Only tee", names(result.days[0]))
        self.assertIn("In the wash right now, so wash before you go: Only tee.", result.notes)

    def test_same_input_gives_the_same_list(self):
        self.assertEqual(packing.build(trip(7), WARDROBE), packing.build(trip(7), WARDROBE))


class ValidationTests(unittest.TestCase):
    def test_bad_trips_are_rejected_with_a_message(self):
        for forecasts, occasion in (([], ""), (trip(17), ""), (trip(2), "Party")):
            with self.subTest(days=len(forecasts), occasion=occasion):
                with self.assertRaises(packing.PackingError):
                    packing.build(forecasts, WARDROBE, occasion)

    def test_sixteen_days_is_allowed(self):
        self.assertEqual(len(packing.build(trip(16), WARDROBE).days), 16)


class OutlineTests(unittest.TestCase):
    def test_outline_mentions_feel_rain_and_wind(self):
        text = packing.outline(day(0, feels=(3.0, 11.0, 6.0), rain=80, wind=40.0), weather.Units())
        self.assertEqual(text, "Rain, feels like 3°C to 11°C, 80% chance of rain, windy")

    def test_outline_in_imperial(self):
        text = packing.outline(day(0, feels=(0.0, 10.0, 5.0)), weather.Units(imperial=True))
        self.assertEqual(text, "Partly cloudy, feels like 32°F to 50°F")


if __name__ == "__main__":
    unittest.main()
