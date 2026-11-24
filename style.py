"""Rules of thumb for whether clothes look good together: colour, pattern and formality.

Plain code with no model, so the same outfit always gets the same verdict. These are
common guidelines, not laws of taste. The tables and limits below are meant to be tuned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

import wardrobe

# Neutrals go with anything, so they never count against an outfit.
NEUTRALS = frozenset({"Black", "White", "Grey", "Navy", "Beige", "Brown", "Denim"})
# Every other colour, as degrees around the painter's colour wheel (red, yellow, blue).
WHEEL = {
    "Red": 0,
    "Orange": 60,
    "Yellow": 120,
    "Olive": 150,
    "Green": 180,
    "Blue": 240,
    "Purple": 300,
    "Burgundy": 340,
    "Pink": 350,
}
# Easygoing colours never clash: the muted ones, and blue, which is worn almost like a neutral.
EASY = frozenset({"Blue", "Olive", "Burgundy"})
NEIGHBOUR_DEGREES = 60  # up to this far apart, two colours are neighbours and blend
OPPOSITE_DEGREES = 150  # from this far apart, they are opposites and set each other off
MAX_ACCENT_COLOURS = 2  # colours on top of the neutrals
MAX_FORMALITY_GAP = 1
MAX_WARMTH_GAP = 1  # how far a replacement may differ in warmth from the piece it replaces

# What the day is for: the formality range that suits it (see wardrobe.FORMALITY_LABELS),
# and how to say it in a sentence. "" means no occasion was picked, so any formality is fine.
OCCASIONS = {
    "Casual": (2, 3, "a casual day"),
    "Work": (3, 4, "work"),
    "Gym": (1, 2, "the gym"),
    "Going out": (3, 4, "going out"),
}

# Colour words that may appear in an item's name, for items with no stored colour.
NAME_WORDS = {colour.lower(): colour for colour in wardrobe.COLOURS} | {
    "gray": "Grey",
    "cream": "Beige",
    "tan": "Beige",
    "khaki": "Beige",
    "maroon": "Burgundy",
    "jeans": "Denim",
}


@dataclass(frozen=True)
class Verdict:
    problems: tuple[str, ...]  # one sentence each; empty when the outfit follows the rules
    praise: str  # why the colours work; empty when there are problems or too little is known


def colour_of(item: wardrobe.Item) -> str:
    """The item's colour: the stored one, or else the first colour word in its name. "" if unknown."""
    if item.colour in wardrobe.COLOURS:
        return item.colour
    found = [NAME_WORDS[word] for word in re.findall(r"[a-z]+", item.name.lower()) if word in NAME_WORDS]
    if found[:1] == ["Blue"] and "Denim" in found:
        return "Denim"  # "Blue jeans" are denim, which behaves as a neutral
    return found[0] if found else ""


def _listing(words: list[str]) -> str:
    """ "a", "a and b" or "a, b and c". """
    return " and ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def _colours(colours: list[str]) -> str:
    """Colour names as the start of a sentence, for example "Red, navy and white"."""
    return _listing([colour.lower() for colour in colours]).capitalize()


def _gap(first: str, second: str) -> int:
    distance = abs(WHEEL[first] - WHEEL[second])
    return min(distance, 360 - distance)


def _clash(first: str, second: str) -> bool:
    """Two strong colours that are neither neighbours nor opposites on the wheel."""
    return not {first, second} & EASY and NEIGHBOUR_DEGREES < _gap(first, second) < OPPOSITE_DEGREES


def _looked_at(items: list[wardrobe.Item]) -> list[wardrobe.Item]:
    """Accessories are left out: a scarf or an umbrella is picked for the weather, not the look."""
    return [item for item in items if item.category != "Accessory"]


def _accents(items: list[wardrobe.Item]) -> dict[str, wardrobe.Item]:
    """Each colour in the outfit that is not a neutral, with the first piece that has it."""
    accents: dict[str, wardrobe.Item] = {}
    for item in items:
        colour = colour_of(item)
        if colour in WHEEL:
            accents.setdefault(colour, item)
    return accents


def _dressed(items: list[wardrobe.Item]) -> list[wardrobe.Item]:
    """Pieces whose formality is known and counts. Outerwear is skipped: a sporty rain shell
    over a smart shirt is normal."""
    return [item for item in items if item.category != "Outerwear" and item.formality in wardrobe.FORMALITY_LABELS]


def formality_range(occasion: str) -> str:
    """The formality that suits an occasion in words, for example "smart casual to business". "" if none."""
    if occasion not in OCCASIONS:
        return ""
    low, high, _ = OCCASIONS[occasion]
    return " to ".join(dict.fromkeys(wardrobe.FORMALITY_LABELS[level].lower() for level in (low, high)))


def _occasion_problems(items: list[wardrobe.Item], occasion: str) -> list[tuple[int, str]]:
    """Pieces too casual or too dressy for the occasion, as (how bad, sentence)."""
    if occasion not in OCCASIONS:
        return []
    low, high, phrase = OCCASIONS[occasion]
    found = []
    for item in _dressed(items):
        label = wardrobe.FORMALITY_LABELS[item.formality].lower()
        if item.formality < low:
            found.append((2 * (low - item.formality), f"{item.name} is {label}, too casual for {phrase}."))
        elif item.formality > high:
            found.append((2 * (item.formality - high), f"{item.name} is {label}, too dressy for {phrase}."))
    return found


def _weighted_problems(items: list[wardrobe.Item], occasion: str = "") -> list[tuple[int, str]]:
    """What breaks the rules, as (how bad, sentence). Unknown details never count as a problem."""
    worn = _looked_at(items)
    found: list[tuple[int, str]] = []

    accents = _accents(worn)
    for (first, first_item), (second, second_item) in combinations(accents.items(), 2):
        if _clash(first, second):
            found.append(
                (3, f"{_colours([first, second])} are hard to wear together ({first_item.name}, {second_item.name}).")
            )
    extra = len(accents) - MAX_ACCENT_COLOURS
    if extra > 0:
        found.append((2 * extra, f"{_colours(list(accents))} is a lot of colour for one outfit."))

    patterned = [item for item in worn if item.pattern in wardrobe.PATTERNS and item.pattern != "Solid"]
    if len(patterned) > 1:
        names = _listing([item.name for item in patterned])
        both = "both" if len(patterned) == 2 else "all"
        found.append((2 * (len(patterned) - 1), f"{names} are {both} patterned and compete with each other."))

    dressed = _dressed(worn)
    if dressed:
        low = min(dressed, key=lambda item: item.formality)
        high = max(dressed, key=lambda item: item.formality)
        gap = high.formality - low.formality
        if gap > MAX_FORMALITY_GAP:
            low_label, high_label = (wardrobe.FORMALITY_LABELS[item.formality].lower() for item in (low, high))
            found.append(
                (
                    2 * (gap - MAX_FORMALITY_GAP),
                    f"{low.name} is {low_label} and {high.name} is {high_label}, a big jump in formality.",
                )
            )
    return found + _occasion_problems(worn, occasion)


def _praise(items: list[wardrobe.Item]) -> str:
    """One sentence on why the colours work. Only called for an outfit without problems."""
    colours = list(dict.fromkeys(filter(None, (colour_of(item) for item in _looked_at(items)))))
    if len(colours) < 2:
        return ""  # one known colour says nothing about how the outfit goes together
    accents = [colour for colour in colours if colour in WHEEL]
    neutrals = [colour for colour in colours if colour in NEUTRALS]
    if not accents:
        return f"{_colours(neutrals)} are all neutrals, so they go together without effort."
    if len(accents) == 1:
        return f"{accents[0]} is the one accent colour, set against neutral {_colours(neutrals).lower()}."
    if _gap(*accents) <= NEIGHBOUR_DEGREES:
        return f"{_colours(accents)} sit next to each other on the colour wheel, so they blend."
    if _gap(*accents) >= OPPOSITE_DEGREES:
        return f"{_colours(accents)} are opposites on the colour wheel, a bold pair that sets each other off."
    easy = next(colour for colour in accents if colour in EASY)
    return f"{_colours(accents)} are a relaxed pair, because {easy.lower()} sits well next to most colours."


def review(items: list[wardrobe.Item], occasion: str = "") -> Verdict:
    """Judge how well the pieces of one outfit go together, and with the occasion if one is given."""
    problems = tuple(sentence for _, sentence in _weighted_problems(items, occasion))
    return Verdict(problems, "" if problems else _praise(items))


def _penalty(items: list[wardrobe.Item], occasion: str) -> int:
    return sum(weight for weight, _ in _weighted_problems(items, occasion))


def _same_job(candidate: wardrobe.Item, piece: wardrobe.Item) -> bool:
    """True if the candidate could stand in for the piece in the same weather."""
    return (
        candidate.category == piece.category
        and candidate.water_resistant == piece.water_resistant
        and abs(candidate.warmth_rating - piece.warmth_rating) <= MAX_WARMTH_GAP
    )


def _known_as_well(candidate: wardrobe.Item, piece: wardrobe.Item) -> bool:
    """True if every style detail known about the piece is also known about the candidate.

    Without this, an item with no details would look like a fix just because nothing is known about it.
    """
    ours, theirs = ((colour_of(item), item.pattern, item.formality) for item in (piece, candidate))
    return all(their_detail or not our_detail for our_detail, their_detail in zip(ours, theirs))


def improve(outfit: list[wardrobe.Item], pool: list[wardrobe.Item], occasion: str = "") -> dict[int, wardrobe.Item]:
    """Swaps that make an outfit look better, as {id of the piece to drop: item to wear instead}.

    A replacement always does the same job in the weather as the piece it replaces: same
    category, same rain protection, warmth within one step. An outfit with no problems,
    or with none that a swap can reduce, is left alone. A piece that does not suit the
    occasion counts as a problem too.
    """
    current = list(outfit)
    for _ in outfit:  # one swap per round, and never more rounds than pieces
        penalty = _penalty(current, occasion)
        if not penalty:
            break
        worn = {item.id for item in current}
        options = [
            (
                _penalty(current[:index] + [candidate] + current[index + 1 :], occasion),
                abs(candidate.warmth_rating - original.warmth_rating),
                index,
                candidate.id,
                candidate,
            )
            for index, original in enumerate(outfit)
            for candidate in pool
            if candidate.id not in worn and _same_job(candidate, original) and _known_as_well(candidate, original)
        ]
        if not options:
            break
        # Fewest problems first, then the closest warmth. Position and id only keep the choice repeatable.
        best_penalty, _, index, _, candidate = min(options, key=lambda option: option[:4])
        if best_penalty >= penalty:
            break
        current[index] = candidate
    return {original.id: new for original, new in zip(outfit, current) if new.id != original.id}
