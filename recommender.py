"""Builds a layered outfit recommendation for the day from the forecast and the wardrobe.

A local text model does the choosing. Its answer is treated as untrusted: item ids are
checked against the real wardrobe, and anything it made up is clearly marked as generic.
"""

from __future__ import annotations

from dataclasses import dataclass

import ollama_client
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


def build_prompt(
    forecast: weather.DayForecast, units: weather.Units, items: list[wardrobe.Item], alerts: list[str]
) -> str:
    period_names = [period.name for period in forecast.periods]
    weather_lines = [
        f"- {p.name} ({p.hours}): {p.condition}, {units.temp(p.temp_min)} to {units.temp(p.temp_max)}, "
        f"feels like {units.temp(p.feels_like)}, wind {units.speed(p.wind_max)} with gusts {units.speed(p.gust_max)}, "
        f"rain chance {p.rain_chance}% ({units.rain(p.rain_mm)})"
        for p in forecast.periods
    ]
    change_lines = [f"- {alert}" for alert in alerts] or ["- None. The weather is steady all day."]
    wardrobe_lines = [
        f"{item.id} | {item.name} | {item.category} | {item.warmth_rating} | "
        f"{'yes' if item.water_resistant else 'no'} | {item.weather_suitability or 'not stated'}"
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
            "",
            "NOTABLE CHANGES during the day:",
            *change_lines,
            "",
            "WARDROBE, one item per line as: id | name | category | warmth 1 (very light) to 5 (very warm) "
            "| water resistant | suits",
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


def recommend(
    forecast: weather.DayForecast,
    units: weather.Units,
    items: list[wardrobe.Item],
    model: ollama_client.Model,
) -> Recommendation:
    """Ask the local model for today's outfit. Raises RecommendationError with a message for the user."""
    period_names = [period.name for period in forecast.periods]
    alerts = weather.build_alerts(forecast, units)
    prompt = build_prompt(forecast, units, items, alerts)
    context = LONG_PROMPT_CONTEXT if len(prompt) > LONG_PROMPT_CHARACTERS else None
    try:
        answer = ollama_client.chat_json(model, prompt, build_schema(period_names), context_size=context)
    except ollama_client.OllamaError as exc:
        raise RecommendationError(str(exc)) from exc
    return parse_recommendation(answer, items, period_names, alerts)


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
