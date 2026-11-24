"""Unit tests for style.py: the fixed rules for which clothes look good together."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import style  # noqa: E402
import wardrobe  # noqa: E402


def item(item_id, name, category, colour="", pattern="", formality=0, warmth=3, water=False):
    return wardrobe.Item(item_id, name, category, warmth, water, None, "2026-11-11", "", colour, pattern, formality)


WHITE_TEE = item(1, "White tee", "Top", "White", "Solid", 2)
RED_TEE = item(2, "Red tee", "Top", "Red", "Solid", 2)
JEANS = item(3, "Blue jeans", "Bottom", "Denim", "Solid", 2)
YELLOW_SHORTS = item(4, "Yellow shorts", "Bottom", "Yellow", "Solid", 2)
SNEAKERS = item(5, "White sneakers", "Footwear", "White", "Solid", 2)


class ColourTests(unittest.TestCase):
    def test_every_colour_is_either_a_neutral_or_on_the_wheel(self):
        self.assertEqual(style.NEUTRALS | set(style.WHEEL), set(wardrobe.COLOURS))
        self.assertEqual(style.NEUTRALS & set(style.WHEEL), set())
        self.assertLessEqual(style.EASY, set(style.WHEEL))

    def test_stored_colour_wins_over_the_name(self):
        self.assertEqual(style.colour_of(item(1, "Red tee", "Top", "Navy")), "Navy")

    def test_colour_is_read_from_the_name_when_none_is_stored(self):
        cases = {
            "Navy rain jacket": "Navy",
            "Light gray hoodie": "Grey",
            "KHAKI chinos": "Beige",
            "Blue jeans": "Denim",
            "Black jeans": "Black",
            "Blue shirt": "Blue",
            "Wool socks": "",
            "Tanned leather boots": "",  # only whole words count
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(style.colour_of(item(1, name, "Top")), expected)

    def test_stored_colour_outside_the_list_is_ignored(self):
        self.assertEqual(style.colour_of(item(1, "Red tee", "Top", "Turquoise")), "Red")


class ReviewTests(unittest.TestCase):
    def test_all_neutrals(self):
        verdict = style.review([WHITE_TEE, JEANS, SNEAKERS])
        self.assertEqual(verdict.problems, ())
        self.assertEqual(verdict.praise, "White and denim are all neutrals, so they go together without effort.")

    def test_one_accent_on_neutrals(self):
        verdict = style.review([RED_TEE, JEANS, SNEAKERS])
        self.assertEqual(verdict.problems, ())
        self.assertEqual(verdict.praise, "Red is the one accent colour, set against neutral denim and white.")

    def test_two_accents_that_work_say_why(self):
        cases = [
            ("Red", "Orange", "Red and orange sit next to each other on the colour wheel, so they blend."),
            ("Purple", "Yellow", "Purple and yellow are opposites on the colour wheel, a bold pair that sets each other off."),
            ("Red", "Blue", "Red and blue are a relaxed pair, because blue sits well next to most colours."),
            ("Burgundy", "Yellow", "Burgundy and yellow are a relaxed pair, because burgundy sits well next to most colours."),
        ]
        for top, bottom, expected in cases:
            with self.subTest(top=top, bottom=bottom):
                verdict = style.review([item(1, "Tee", "Top", top), item(2, "Trousers", "Bottom", bottom)])
                self.assertEqual((verdict.problems, verdict.praise), ((), expected))

    def test_two_strong_colours_that_are_neither_neighbours_nor_opposites_clash(self):
        for top, bottom in [("Red", "Yellow"), ("Green", "Purple"), ("Orange", "Purple"), ("Pink", "Orange")]:
            with self.subTest(top=top, bottom=bottom):
                verdict = style.review([item(1, "Tee", "Top", top), item(2, "Trousers", "Bottom", bottom)])
                self.assertEqual(len(verdict.problems), 1)
                self.assertIn("are hard to wear together (Tee, Trousers).", verdict.problems[0])
                self.assertEqual(verdict.praise, "")

    def test_clash_names_the_colours_and_the_pieces(self):
        verdict = style.review([RED_TEE, YELLOW_SHORTS, SNEAKERS])
        self.assertEqual(verdict.problems, ("Red and yellow are hard to wear together (Red tee, Yellow shorts).",))

    def test_more_than_two_accent_colours_is_a_problem(self):
        outfit = [item(1, "Tee", "Top", "Red"), item(2, "Knit", "Mid layer", "Orange"), item(3, "Chinos", "Bottom", "Blue")]
        self.assertEqual(style.review(outfit).problems, ("Red, orange and blue is a lot of colour for one outfit.",))

    def test_only_one_patterned_piece(self):
        striped = item(1, "Striped shirt", "Top", "White", "Striped")
        checked = item(2, "Checked trousers", "Bottom", "Grey", "Checked")
        plain = item(3, "Grey trousers", "Bottom", "Grey", "Solid")
        self.assertEqual(style.review([striped, plain]).problems, ())
        self.assertEqual(
            style.review([striped, checked]).problems,
            ("Striped shirt and Checked trousers are both patterned and compete with each other.",),
        )

    def test_formality_within_one_step(self):
        joggers = item(1, "Grey joggers", "Bottom", "Grey", "Solid", 1)
        dress_shirt = item(2, "White dress shirt", "Top", "White", "Solid", 4)
        chinos = item(3, "Beige chinos", "Bottom", "Beige", "Solid", 3)
        self.assertEqual(style.review([dress_shirt, chinos]).problems, ())
        self.assertEqual(
            style.review([dress_shirt, joggers]).problems,
            ("Grey joggers is sporty and White dress shirt is business, a big jump in formality.",),
        )

    def test_outerwear_is_not_judged_on_formality(self):
        dress_shirt = item(1, "White dress shirt", "Top", "White", "Solid", 4)
        rain_shell = item(2, "Black rain shell", "Outerwear", "Black", "Solid", 1)
        self.assertEqual(style.review([dress_shirt, rain_shell]).problems, ())

    def test_accessories_are_ignored(self):
        scarf = item(9, "Yellow floral scarf", "Accessory", "Yellow", "Floral", 5)
        striped_red_tee = item(1, "Red striped tee", "Top", "Red", "Striped", 2)
        self.assertEqual(style.review([striped_red_tee, JEANS, scarf]).problems, ())

    def test_unknown_details_are_never_a_problem_and_earn_no_praise(self):
        mystery = [item(1, "Tee", "Top"), item(2, "Trousers", "Bottom"), item(3, "Boots", "Footwear")]
        self.assertEqual(style.review(mystery), style.Verdict((), ""))
        self.assertEqual(style.review([]), style.Verdict((), ""))
        self.assertEqual(style.review([RED_TEE]), style.Verdict((), ""))


class ImproveTests(unittest.TestCase):
    def test_outfit_without_problems_is_left_alone(self):
        self.assertEqual(style.improve([WHITE_TEE, JEANS], [WHITE_TEE, RED_TEE, JEANS, YELLOW_SHORTS]), {})

    def test_clash_is_fixed_with_an_item_that_does_the_same_job(self):
        pool = [RED_TEE, YELLOW_SHORTS, WHITE_TEE]
        self.assertEqual(style.improve([RED_TEE, YELLOW_SHORTS], pool), {RED_TEE.id: WHITE_TEE})

    def test_replacement_must_match_category_rain_protection_and_warmth(self):
        unsuitable = [
            item(10, "White knit", "Mid layer", "White", "Solid", 2),  # another category
            item(11, "White thermal tee", "Top", "White", "Solid", 2, warmth=5),  # far warmer
            item(12, "White rain tee", "Top", "White", "Solid", 2, water=True),  # different rain protection
            item(13, "Denim ski trousers", "Bottom", "Denim", "Solid", 2, warmth=5),
        ]
        self.assertEqual(style.improve([RED_TEE, YELLOW_SHORTS], [RED_TEE, YELLOW_SHORTS, *unsuitable]), {})

    def test_item_with_unknown_details_is_never_used_as_a_fix(self):
        mystery_tee = item(10, "Plain tee", "Top")
        self.assertEqual(style.improve([RED_TEE, YELLOW_SHORTS], [RED_TEE, YELLOW_SHORTS, mystery_tee]), {})

    def test_closest_warmth_is_preferred(self):
        warmer = item(10, "Grey tee", "Top", "Grey", "Solid", 2, warmth=4)
        same = item(11, "Black tee", "Top", "Black", "Solid", 2, warmth=3)
        self.assertEqual(style.improve([RED_TEE, YELLOW_SHORTS], [warmer, same]), {RED_TEE.id: same})

    def test_pattern_and_formality_problems_are_fixed_too(self):
        striped = item(1, "Striped shirt", "Top", "White", "Striped", 4)
        checked = item(2, "Checked joggers", "Bottom", "Grey", "Checked", 1)
        plain = item(3, "Navy trousers", "Bottom", "Navy", "Solid", 4)
        self.assertEqual(style.improve([striped, checked], [striped, checked, plain]), {checked.id: plain})

    def test_several_swaps_when_one_is_not_enough(self):
        outfit = [
            item(1, "Striped shirt", "Top", "White", "Striped"),
            item(2, "Checked knit", "Mid layer", "Grey", "Checked"),
            item(3, "Floral trousers", "Bottom", "Navy", "Floral"),
        ]
        plain_knit = item(4, "Grey knit", "Mid layer", "Grey", "Solid")
        plain_trousers = item(5, "Navy trousers", "Bottom", "Navy", "Solid")
        swaps = style.improve(outfit, [*outfit, plain_knit, plain_trousers])
        self.assertEqual(swaps, {2: plain_knit, 3: plain_trousers})

    def test_problem_that_no_swap_can_reduce_is_left_alone(self):
        green_tee = item(10, "Green tee", "Top", "Green", "Solid", 2)
        purple_shorts = item(11, "Purple shorts", "Bottom", "Purple", "Solid", 2)
        orange_tee = item(12, "Orange tee", "Top", "Orange", "Solid", 2)  # clashes with purple just as much
        self.assertEqual(style.improve([green_tee, purple_shorts], [green_tee, purple_shorts, orange_tee]), {})


HOODIE = item(20, "Grey hoodie", "Mid layer", "Grey", "Solid", 1)
KNIT = item(21, "Navy knit", "Mid layer", "Navy", "Solid", 3)
CHINOS = item(22, "Beige chinos", "Bottom", "Beige", "Solid", 3)
SHELL = item(23, "Black rain shell", "Outerwear", "Black", "Solid", 1, water=True)
BLAZER = item(24, "Navy blazer", "Mid layer", "Navy", "Solid", 5)


class OccasionTests(unittest.TestCase):
    def test_every_occasion_is_a_valid_formality_range(self):
        for name, (low, high, phrase) in style.OCCASIONS.items():
            with self.subTest(occasion=name):
                self.assertIn(low, wardrobe.FORMALITY_LABELS)
                self.assertIn(high, wardrobe.FORMALITY_LABELS)
                self.assertLessEqual(low, high)
                self.assertTrue(phrase)

    def test_formality_range_in_words(self):
        self.assertEqual(style.formality_range("Work"), "smart casual to business")
        self.assertEqual(style.formality_range("Gym"), "sporty to casual")
        self.assertEqual(style.formality_range(""), "")
        self.assertEqual(style.formality_range("Wedding"), "")

    def test_no_occasion_judges_only_the_look(self):
        self.assertEqual(style.review([HOODIE, JEANS]).problems, ())
        self.assertEqual(style.review([HOODIE, JEANS], "Wedding").problems, ())  # unknown occasions are ignored

    def test_piece_too_casual_for_work_is_pointed_out(self):
        verdict = style.review([HOODIE, JEANS], "Work")
        self.assertEqual(
            verdict.problems,
            ("Grey hoodie is sporty, too casual for work.", "Blue jeans is casual, too casual for work."),
        )
        self.assertEqual(verdict.praise, "")

    def test_piece_too_dressy_for_the_gym_is_pointed_out(self):
        self.assertEqual(style.review([BLAZER], "Gym").problems, ("Navy blazer is formal, too dressy for the gym.",))

    def test_outerwear_accessories_and_unknown_formality_are_never_judged_on_occasion(self):
        scarf = item(25, "Wool scarf", "Accessory", "Grey", "Solid", 1)
        unknown = item(26, "Old tee", "Top", "White", "Solid", 0)
        self.assertEqual(style.review([KNIT, CHINOS, SHELL, scarf, unknown], "Work").problems, ())

    def test_piece_that_does_not_suit_the_occasion_is_swapped(self):
        # Each swap does the same job in the weather: same category, no rain protection, warmth 3.
        pool = [HOODIE, JEANS, KNIT, CHINOS]
        self.assertEqual(style.improve([HOODIE, JEANS], pool, "Work"), {HOODIE.id: KNIT, JEANS.id: CHINOS})
        self.assertEqual(style.improve([HOODIE, JEANS], pool), {})  # fine for an ordinary day


if __name__ == "__main__":
    unittest.main()
