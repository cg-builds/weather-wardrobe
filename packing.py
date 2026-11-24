"""A packing list for a trip: one set of clothes from the wardrobe that covers every day.

Plain rules with no model, so it is instant, always gives the same answer and works
without Ollama. Each day is dressed for how it feels (see weather.personalise), and
pieces are worn again the way people do when travelling: shoes, coats and accessories
all trip, bottoms a few days, tops twice with a day off in between. The tables below
are meant to be tuned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import style
import wardrobe
import weather

MAX_TRIP_DAYS = weather.MAX_FORECAST_DAYS

# The warmth rating (see wardrobe.WARMTH_LABELS) that suits a feels like temperature:
# the first row whose lower bound in °C the temperature reaches. Colder than all of them: 5.
WARMTH_FOR_FEEL = ((22, 1), (16, 2), (9, 3), (2, 4))
WARMTH_TOLERANCE = 1  # a piece this many steps away from the ideal warmth still suits the day

# Feels like temperatures (°C) at the coldest part of the day that call for an extra piece.
MID_LAYER_BELOW_C = 15
COAT_BELOW_C = 10
WARM_ACCESSORY_BELOW_C = 3
WARM_ACCESSORY_MIN_WARMTH = 4  # a hat, scarf or gloves rather than sunglasses

# Days a piece is worn between washes (None means the whole trip), and whether it gets
# a day off before it is worn again.
REWEAR = {
    "Top": (2, True),
    "Dress": (2, True),
    "Bottom": (3, False),
    "Mid layer": (4, False),
    "Outerwear": (None, False),
    "Footwear": (None, False),
    "Accessory": (None, False),
}
PLURALS = {
    "Top": "tops",
    "Mid layer": "mid layers",
    "Outerwear": "outerwear",
    "Bottom": "bottoms",
    "Dress": "dresses",
    "Footwear": "footwear",
    "Accessory": "accessories",
}


class PackingError(Exception):
    """No packing list could be made; the message is safe to show the user."""


@dataclass(frozen=True)
class PackedPiece:
    name: str
    category: str
    item: wardrobe.Item | None  # None means a general suggestion, not something in the wardrobe
    days: tuple[date, ...]  # the days of the trip it is worn
    quantity: int = 1  # more than 1 only for a general suggestion, for example 3 tops


@dataclass(frozen=True)
class TripDay:
    forecast: weather.DayForecast
    pieces: tuple[PackedPiece, ...]  # what to wear that day, in the order it was picked

    @property
    def day(self) -> date:
        return self.forecast.day


@dataclass(frozen=True)
class PackingList:
    pieces: tuple[PackedPiece, ...]  # everything to pack, grouped by category
    days: tuple[TripDay, ...]
    notes: tuple[str, ...]  # things to sort out before leaving, one sentence each


def warmth_for(feels_like_c: float) -> int:
    """The warmth rating from 1 to 5 that suits a feels like temperature in °C."""
    for bound, rating in WARMTH_FOR_FEEL:
        if feels_like_c >= bound:
            return rating
    return 5


def rainy(forecast: weather.DayForecast) -> bool:
    """True if any part of the day is wet enough for a rain warning (same limits as the alerts)."""
    return any(
        period.rain_chance >= weather.RAIN_ALERT_PERCENT or period.rain_mm >= weather.RAIN_ALERT_MM
        for period in forecast.periods
    )


def windy(forecast: weather.DayForecast) -> bool:
    """True if any part of the day is windy enough for a wind warning."""
    return any(
        period.wind_max >= weather.WIND_ALERT_KMH or period.gust_max >= weather.GUST_ALERT_KMH
        for period in forecast.periods
    )


def outline(forecast: weather.DayForecast, units: weather.Units) -> str:
    """One day's weather in a few words, for example "Rain, feels like 3°C to 11°C, windy"."""
    feels = [period.feels_like for period in forecast.periods]
    worst = max(forecast.periods, key=lambda period: period.code)  # WMO codes rise with severity
    parts = [worst.condition, f"feels like {units.temp(min(feels))} to {units.temp(max(feels))}"]
    if rainy(forecast):
        parts.append(f"{max(period.rain_chance for period in forecast.periods)}% chance of rain")
    if windy(forecast):
        parts.append("windy")
    return ", ".join(parts)


def _suits_occasion(item: wardrobe.Item, occasion: str) -> bool:
    """Same rule as style.py: outerwear, accessories and unknown formality are never judged."""
    if (
        occasion not in style.OCCASIONS
        or item.category in ("Outerwear", "Accessory")
        or item.formality not in wardrobe.FORMALITY_LABELS
    ):
        return True
    low, high, _ = style.OCCASIONS[occasion]
    return low <= item.formality <= high


def _times(count: int) -> str:
    return "once" if count == 1 else "twice" if count == 2 else f"{count} times"


class _Planner:
    """Dresses the trip one day at a time, remembering what is already in the bag."""

    def __init__(self, items: list[wardrobe.Item], occasion: str):
        self.items = list(items)
        self.categories = {item.category for item in self.items}
        self.occasion = occasion
        self.worn: dict[int | str, list[int]] = {}  # item id, or a suggestion's name: trip day numbers
        self.pieces: dict[int | str, tuple[str, str, wardrobe.Item | None]] = {}
        self.outfits: list[list[int | str]] = []
        self.short: list[str] = []  # categories that ran out of fresh pieces before the trip did

    def dress(self, index: int, forecast: weather.DayForecast) -> None:
        feels = [period.feels_like for period in forecast.periods]
        cold, warm = min(feels), max(feels)
        wet = rainy(forecast)
        outfit: list[wardrobe.Item] = []
        keys: list[int | str] = []
        self.outfits.append(keys)

        def pick(category, warmth, suggestion, prefer_water=False, accept=None):
            return self._pick(index, outfit, keys, category, warmth, suggestion, prefer_water, accept)

        # The base layer is what is worn when it is warmest, since layers go on top when it is cold.
        if ("Top" not in self.categories or "Bottom" not in self.categories) and "Dress" in self.categories:
            pick("Dress", warmth_for(warm), "Any dress")
        else:
            pick("Top", warmth_for(warm), "Any top")
            pick("Bottom", warmth_for((cold + warm) / 2), "Any trousers, shorts or skirt")
        if cold < MID_LAYER_BELOW_C:
            pick("Mid layer", warmth_for(cold), "Any sweater or fleece")
        coat = None
        if cold < COAT_BELOW_C or wet or windy(forecast):
            suggestion = "Any waterproof jacket" if wet else "Any warm coat" if cold < COAT_BELOW_C else "Any windproof jacket"
            coat = pick("Outerwear", warmth_for(cold), suggestion, prefer_water=wet)
        pick("Footwear", warmth_for((cold + warm) / 2), "Any comfortable shoes", prefer_water=wet)
        if cold < WARM_ACCESSORY_BELOW_C:
            pick(
                "Accessory",
                warmth_for(cold),
                "Any warm hat and gloves",
                accept=lambda item: item.warmth_rating >= WARM_ACCESSORY_MIN_WARMTH,
            )
        if wet and coat is not None and not coat.water_resistant:
            pick("Accessory", 1, "Any umbrella", accept=lambda item: item.water_resistant)

    def _pick(self, index, outfit, keys, category, warmth, suggestion, prefer_water, accept):
        """Choose one piece for the day and note it as worn. Returns None for a general suggestion."""
        taken = {item.id for item in outfit}
        options = [
            item
            for item in self.items
            if item.category == category and item.id not in taken and (accept is None or accept(item))
        ]
        if not options:
            self._wear(suggestion, suggestion, category, None, index, keys)
            return None
        limit, rest = REWEAR[category]
        fresh = [item for item in options if limit is None or len(self.worn.get(item.id, ())) < limit]
        if not fresh and category not in self.short:
            self.short.append(category)

        def rank(item: wardrobe.Item) -> tuple:
            worn = self.worn.get(item.id, [])
            return (
                prefer_water and not item.water_resistant,  # the weather comes first
                abs(item.warmth_rating - warmth) > WARMTH_TOLERANCE,
                not _suits_occasion(item, self.occasion),
                rest and bool(worn) and worn[-1] == index - 1,  # worn yesterday
                len(style.review(outfit + [item], self.occasion).problems),
                item.id not in self.worn,  # already in the bag beats packing one more
                len(worn),
                abs(item.warmth_rating - warmth),
                item.id,  # only keeps the choice repeatable
            )

        best = min(fresh or options, key=rank)
        outfit.append(best)
        self._wear(best.id, best.name, category, best, index, keys)
        return best

    def _wear(self, key, name, category, item, index, keys) -> None:
        self.pieces.setdefault(key, (name, category, item))
        self.worn.setdefault(key, []).append(index)
        keys.append(key)

    def result(self, forecasts: list[weather.DayForecast]) -> PackingList:
        packed = {}
        for key, (name, category, item) in self.pieces.items():
            days = tuple(forecasts[index].day for index in self.worn[key])
            limit, _ = REWEAR[category]
            quantity = math.ceil(len(days) / limit) if item is None and limit else 1
            packed[key] = PackedPiece(name, category, item, days, quantity)

        order = {category: index for index, category in enumerate(wardrobe.CATEGORIES)}
        pieces = sorted(packed.values(), key=lambda piece: (order[piece.category], piece.item is None, piece.name.lower()))
        days = tuple(TripDay(forecast, tuple(packed[key] for key in keys)) for forecast, keys in zip(forecasts, self.outfits))

        notes = []
        for category in self.short:
            plural = PLURALS[category]
            notes.append(
                f"There are not enough {plural} for {len(forecasts)} days, so some are worn more than "
                f"{_times(REWEAR[category][0])}. Plan a wash on the trip, or add more {plural} to your wardrobe."
            )
        washing = [piece.name for piece in pieces if piece.item and piece.item.in_wash]
        if washing:
            notes.append(f"In the wash right now, so wash before you go: {', '.join(washing)}.")
        return PackingList(tuple(pieces), days, tuple(notes))


def build(forecasts: list[weather.DayForecast], items: list[wardrobe.Item], occasion: str = "") -> PackingList:
    """One packing list for the trip. forecasts holds one entry per day, in order.

    items is the whole wardrobe. Clothes in the wash are included and listed in a note,
    since there is usually time to wash them before leaving. occasion is a key of
    style.OCCASIONS, or "" for none. Raises PackingError with a message for the user.
    """
    if not forecasts:
        raise PackingError("Pick at least one day for the trip.")
    if len(forecasts) > MAX_TRIP_DAYS:
        raise PackingError(f"Trips are limited to {MAX_TRIP_DAYS} days, as far ahead as the forecast goes.")
    if occasion and occasion not in style.OCCASIONS:
        raise PackingError("Pick what the trip is for from the list.")
    planner = _Planner(items, occasion)
    for index, forecast in enumerate(forecasts):
        planner.dress(index, forecast)
    return planner.result(forecasts)
