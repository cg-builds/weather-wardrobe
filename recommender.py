"""Builds a layered outfit recommendation for the day from the forecast and the wardrobe.

A local text model does the choosing. Its answer is treated as untrusted: item ids are
checked against the real wardrobe, and anything it made up is clearly marked as generic.
Pieces that look wrong together are then swapped by the fixed rules in style.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date

import ollama_client
import style
import wardrobe
import weather

MAX_PIECES = 12
MAX_WARNINGS = 6
MAX_SUMMARY_LENGTH = 400
MAX_REASON_LENGTH = 200
MAX_WARNING_LENGTH = 300
# Above this prompt size, ask Ollama for a bigger context window so a large wardrobe is not cut off.
LONG_PROMPT_CHARACTERS = 8000
LONG_PROMPT_CONTEXT = 16384
# Clothes worn this many days ago or less should not be picked again if something else will do.
REPEAT_DAYS = 2


class RecommendationError(Exception):
    """No recommendation could be made; the message is safe to show the user."""


@dataclass(frozen=True)
class Piece:
    name: str
    category: str
    wear_when: tuple[str, ...]  # period names, in the order of the day
    reason: str
    item: wardrobe.Item | None  # None means a generic suggestion, not something in the wardrobe


@dataclass(frozen=True)
class Recommendation:
    summary: str
    pieces: tuple[Piece, ...]
    warnings: tuple[str, ...]

    def worn_in(self, period: str) -> tuple[Piece, ...]:
        return tuple(piece for piece in self.pieces if period in piece.wear_when)


def build_schema(period_names: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "outfit": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": ["integer", "null"]},
                        "name": {"type": "string"},
                        "category": {"type": "string", "enum": list(wardrobe.CATEGORIES)},
                        "wear_when": {"type": "array", "items": {"type": "string", "enum": period_names}},
                        "reason": {"type": "string"},
                    },
                    "required": ["item_id", "name", "category", "wear_when", "reason"],
                },
            },
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "outfit", "warnings"],
    }


def worn_ago(last: date, today: date) -> str:
    """When something was last worn, in words: "today", "yesterday" or "3 days ago"."""
    days = (today - last).days
    if days <= 0:
        return "today"
    return "yesterday" if days == 1 else f"{days} days ago"


def build_prompt(
    forecast: weather.DayForecast,
    units: weather.Units,
    items: list[wardrobe.Item],
    alerts: list[str],
    occasion: str = "",
    last_worn: dict[int, date] | None = None,
) -> str:
    """The prompt for the model. items should only hold clothes that are available to wear.
    last_worn maps item ids to the day each was last worn."""
    last_worn = last_worn or {}
    period_names = [period.name for period in forecast.periods]
    personal_lines = []
    if forecast.feel_offset:
        runs = "cold" if forecast.feel_offset < 0 else "warm"
        direction = "lower" if forecast.feel_offset < 0 else "higher"
        personal_lines = [
            f"This person runs {runs}, so every feels like value above is already "
            f"{units.temp_delta(abs(forecast.feel_offset))} {direction} than the forecast says. Dress for those values."
        ]
    occasion_lines = []
    if occasion in style.OCCASIONS:
        occasion_lines = [
            "",
            f"OCCASION: {occasion}. Every piece except outerwear and accessories should be "
            f"{style.formality_range(occasion)} in formality.",
        ]
    weather_lines = [
        f"- {p.name} ({p.hours}): {p.condition}, {units.temp(p.temp_min)} to {units.temp(p.temp_max)}, "
        f"feels like {units.temp(p.feels_like)}, wind {units.speed(p.wind_max)} with gusts {units.speed(p.gust_max)}, "
        f"rain chance {p.rain_chance}% ({units.rain(p.rain_mm)})"
        for p in forecast.periods
    ]
    change_lines = [f"- {alert}" for alert in alerts] or ["- None. The weather is steady all day."]
    wardrobe_lines = [
        f"{item.id} | {item.name} | {item.category} | {item.warmth_rating} | "
        f"{'yes' if item.water_resistant else 'no'} | {item.weather_suitability or 'not stated'} | "
        f"{style.colour_of(item) or 'unknown'} | {item.pattern or 'unknown'} | "
        f"{wardrobe.FORMALITY_LABELS.get(item.formality, 'unknown')} | "
        f"{worn_ago(last_worn[item.id], forecast.day) if item.id in last_worn else 'not recently'}"
        for item in items
    ] or ["(the wardrobe is empty, so every piece must be a generic suggestion with item_id null)"]

    return "\n".join(
        [
            "You are a practical clothing advisor. Plan what one person should wear for the whole day.",
            "",
            f"WEATHER for {forecast.day:%A %d %B}:",
            *weather_lines,
            f"Day low {units.temp(forecast.temp_min)}, high {units.temp(forecast.temp_max)}, "
            f"swing {units.temp_delta(forecast.swing)}.",
            *personal_lines,
            *occasion_lines,
            "",
            "NOTABLE CHANGES during the day:",
            *change_lines,
            "",
            "WARDROBE, one item per line as: id | name | category | warmth 1 (very light) to 5 (very warm) "
            "| water resistant | suits | colour | pattern | formality | last worn",
            *wardrobe_lines,
            "",
            "RULES:",
            "1. Build ONE outfit for the whole day out of layers, so the wearer can add or remove pieces "
            "as the weather shifts. Do not suggest a full change of clothes.",
            "2. Use wardrobe items whenever a suitable one exists, and give its exact id as item_id. "
            "Never invent an id.",
            "3. If the wardrobe has nothing suitable for a need (for example no rain protection), add a "
            'generic suggestion with item_id null and a name such as "Any light waterproof jacket".',
            f"4. wear_when lists the parts of the day the piece is worn, chosen from: {', '.join(period_names)}. "
            "A piece worn all day lists every part. A layer that comes off when it warms up lists only "
            "the cooler parts.",
            "5. Always include a top and a bottom (or a dress), and footwear. Add mid layers, outerwear "
            "and accessories only when the weather calls for them.",
            "6. reason: one short sentence on why this piece fits today's weather.",
            "7. warnings: one short sentence for each notable change during the day, saying what the "
            "wearer should do about it. Use an empty list if the weather is steady.",
            "8. summary: one or two sentences describing the plan for the day.",
            "9. In summary, reason and warnings, refer to pieces by name only. Never write an id number.",
            "10. The weather always comes first. Among pieces that suit it equally well, prefer ones that "
            "look good together: build on neutral colours (black, white, grey, navy, beige, brown, denim), "
            "add at most two other colours, wear at most one patterned piece, and keep every piece within "
            "one step of the same formality.",
            f"11. Do not repeat a top, mid layer, bottom or dress worn in the last {REPEAT_DAYS} days when "
            "another wardrobe item suits the weather just as well. Outerwear, footwear and accessories "
            "are fine to wear often.",
            "Answer in JSON.",
        ]
    )


def _text(value: object, limit: int) -> str:
    return " ".join(value.split())[:limit].strip() if isinstance(value, str) else ""


def _item_id(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def parse_recommendation(
    data: dict, items: list[wardrobe.Item], period_names: list[str], alerts: list[str]
) -> Recommendation:
    """Check a model answer against the real wardrobe. Raises RecommendationError if it is unusable."""
    by_id = {item.id: item for item in items}
    category_order = {category: index for index, category in enumerate(wardrobe.CATEGORIES)}
    pieces: list[Piece] = []
    seen: set[object] = set()

    outfit = data.get("outfit")
    for entry in outfit if isinstance(outfit, list) else []:
        if not isinstance(entry, dict) or len(pieces) >= MAX_PIECES:
            continue
        item = by_id.get(_item_id(entry.get("item_id")))
        # A real item is shown with the wardrobe's own name and category, never the model's wording.
        name = item.name if item else _text(entry.get("name"), wardrobe.MAX_NAME_LENGTH)
        category = item.category if item else entry.get("category")
        if not name or not isinstance(category, str) or category not in category_order:
            continue
        key = item.id if item else name.lower()
        if key in seen:
            continue
        seen.add(key)

        wanted = entry.get("wear_when")
        wanted = wanted if isinstance(wanted, list) else []
        wear_when = tuple(period for period in period_names if period in wanted) or tuple(period_names)
        pieces.append(Piece(name, category, wear_when, _text(entry.get("reason"), MAX_REASON_LENGTH), item))

    if not pieces:
        raise RecommendationError("The model did not suggest any clothes. Try again or pick another model.")
    pieces.sort(key=lambda piece: category_order[piece.category])

    raw_warnings = data.get("warnings")
    warnings = [_text(w, MAX_WARNING_LENGTH) for w in (raw_warnings if isinstance(raw_warnings, list) else [])]
    warnings = [w for w in warnings if w][:MAX_WARNINGS]
    # The weather changes must always be called out, even if the model forgot to.
    if not warnings:
        warnings = list(alerts)

    return Recommendation(
        summary=_text(data.get("summary"), MAX_SUMMARY_LENGTH),
        pieces=tuple(pieces),
        warnings=tuple(warnings),
    )


def _renamed(text: str, names: dict[str, str], limit: int) -> str:
    """The text with each old piece name replaced by the name of the piece that took its place."""
    for old, new in names.items():
        text = re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, text, flags=re.IGNORECASE)
    return _text(text, limit)


def restyle(result: Recommendation, items: list[wardrobe.Item], occasion: str = "") -> Recommendation:
    """Swap pieces that look wrong together, or wrong for the occasion, for wardrobe items
    that do the same job in the weather."""
    swaps = style.improve([piece.item for piece in result.pieces if piece.item], items, occasion)
    if not swaps:
        return result
    # The model's own sentences may mention a piece that is no longer in the outfit.
    names = {piece.name: swaps[piece.item.id].name for piece in result.pieces if piece.item and piece.item.id in swaps}
    pieces = []
    for piece in result.pieces:
        new = swaps.get(piece.item.id) if piece.item else None
        if new is None:
            pieces.append(replace(piece, reason=_renamed(piece.reason, names, MAX_REASON_LENGTH)))
            continue
        fits = "the occasion and the rest of the outfit" if occasion in style.OCCASIONS else "the rest of the outfit"
        reason = f"Chosen over {piece.name}: it suits the same weather and goes better with {fits}."
        pieces.append(Piece(new.name, new.category, piece.wear_when, _text(reason, MAX_REASON_LENGTH), new))
    return Recommendation(
        summary=_renamed(result.summary, names, MAX_SUMMARY_LENGTH),
        pieces=tuple(pieces),
        warnings=tuple(_renamed(warning, names, MAX_WARNING_LENGTH) for warning in result.warnings),
    )


def recommend(
    forecast: weather.DayForecast,
    units: weather.Units,
    items: list[wardrobe.Item],
    model: ollama_client.Model,
    occasion: str = "",
    last_worn: dict[int, date] | None = None,
) -> Recommendation:
    """Ask the local model for today's outfit. Raises RecommendationError with a message for the user.

    items should only hold clothes that are available, so not in the wash. occasion is a key
    of style.OCCASIONS, or "" for none. last_worn maps item ids to the day each was last worn.
    A forecast made with weather.personalise() is dressed for how the weather feels to this person.
    """
    period_names = [period.name for period in forecast.periods]
    alerts = weather.build_alerts(forecast, units)
    prompt = build_prompt(forecast, units, items, alerts, occasion, last_worn)
    context = LONG_PROMPT_CONTEXT if len(prompt) > LONG_PROMPT_CHARACTERS else None
    try:
        answer = ollama_client.chat_json(model, prompt, build_schema(period_names), context_size=context)
    except ollama_client.OllamaError as exc:
        raise RecommendationError(str(exc)) from exc
    return restyle(parse_recommendation(answer, items, period_names, alerts), items, occasion)


def as_answer(result: Recommendation) -> dict:
    """A recommendation in the same shape as a model answer, so it can be saved as JSON
    and later checked again with parse_recommendation()."""
    return {
        "summary": result.summary,
        "outfit": [
            {
                "item_id": piece.item.id if piece.item else None,
                "name": piece.name,
                "category": piece.category,
                "wear_when": list(piece.wear_when),
                "reason": piece.reason,
            }
            for piece in result.pieces
        ],
        "warnings": list(result.warnings),
    }


def when_label(piece: Piece, period_names: list[str]) -> str:
    """Human wording for when a piece is worn, for example "All day" or "Morning and evening"."""
    if len(piece.wear_when) == len(period_names):
        return "All day"
    return " and ".join(piece.wear_when).capitalize()
