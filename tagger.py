"""Turns a photo of a clothing item into suggested wardrobe details using a local vision model.

The model's answer is treated as untrusted: every field is checked before it is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import ollama_client
import wardrobe


class TaggingError(Exception):
    """Auto-fill did not work; the user can still fill in the details by hand."""


@dataclass(frozen=True)
class Suggestion:
    name: str
    category: str
    warmth_rating: int
    water_resistant: bool
    weather_suitability: str


SCHEMA = {
    "type": "object",
    "properties": {
        "is_clothing": {"type": "boolean"},
        "name": {"type": "string"},
        "category": {"type": "string", "enum": list(wardrobe.CATEGORIES)},
        "warmth_rating": {"type": "integer", "enum": list(wardrobe.WARMTH_LABELS)},
        "water_resistant": {"type": "boolean"},
        "weather_suitability": {"type": "string"},
    },
    "required": ["is_clothing", "name", "category", "warmth_rating", "water_resistant", "weather_suitability"],
}

PROMPT = """You are cataloguing one clothing item from a photo for a wardrobe app.
Describe the main item in the photo and answer in JSON.

is_clothing: false if the photo does not show something a person wears, otherwise true.
name: 2 to 5 words with the colour and the type, for example "Navy rain jacket".
category: exactly one of:
  Top (t-shirts, shirts, blouses, tank tops)
  Mid layer (sweaters, hoodies, cardigans, fleeces)
  Outerwear (jackets, coats, parkas, raincoats)
  Bottom (trousers, jeans, shorts, skirts)
  Dress (dresses, jumpsuits)
  Footwear (shoes, boots, sandals)
  Accessory (hats, scarves, gloves, socks, umbrellas)
warmth_rating: how warm it keeps the wearer, from 1 to 5:
  1 very light (tank top, sandals, shorts)
  2 light (t-shirt, thin shirt, light dress)
  3 medium (jeans, long sleeve shirt, sneakers, thin sweater)
  4 warm (hoodie, fleece, wool sweater, lined jacket, boots)
  5 very warm (winter coat, parka, thermal layers)
water_resistant: true only if it clearly keeps rain out (rain jacket, shell, rubber boots, umbrella).
weather_suitability: one short sentence on the weather it suits, for example "Cool, wet and windy days"."""

UNUSABLE_ANSWER = "The model's answer was incomplete, so nothing was filled in. Try again or fill in the details by hand."


def parse_suggestion(data: dict) -> Suggestion:
    """Check a model answer field by field. Raises TaggingError if any part cannot be trusted."""
    if data.get("is_clothing") is False:
        raise TaggingError("That photo does not look like a clothing item. Try another photo or fill in the details by hand.")

    name = data.get("name")
    name = " ".join(name.split())[: wardrobe.MAX_NAME_LENGTH].strip() if isinstance(name, str) else ""

    category = data.get("category")
    by_lowercase = {known.lower(): known for known in wardrobe.CATEGORIES}
    category = by_lowercase.get(category.strip().lower()) if isinstance(category, str) else None

    warmth = data.get("warmth_rating")
    if isinstance(warmth, float) and warmth.is_integer():
        warmth = int(warmth)
    warmth_ok = isinstance(warmth, int) and not isinstance(warmth, bool) and warmth in wardrobe.WARMTH_LABELS

    water_resistant = data.get("water_resistant")

    if not name or category is None or not warmth_ok or not isinstance(water_resistant, bool):
        raise TaggingError(UNUSABLE_ANSWER)

    suitability = data.get("weather_suitability")
    suitability = " ".join(suitability.split()) if isinstance(suitability, str) else ""
    return Suggestion(
        name=name,
        category=category,
        warmth_rating=warmth,
        water_resistant=water_resistant,
        weather_suitability=suitability[: wardrobe.MAX_SUITABILITY_LENGTH].strip(),
    )


def suggest(image_bytes: bytes, model: ollama_client.Model) -> Suggestion:
    """Ask the vision model to describe the photo. Raises TaggingError with a message for the user."""
    try:
        wardrobe.check_image(image_bytes)
        answer = ollama_client.chat_json(model, PROMPT, SCHEMA, images=(image_bytes,))
    except (wardrobe.WardrobeError, ollama_client.OllamaError) as exc:
        raise TaggingError(str(exc)) from exc
    return parse_suggestion(answer)
