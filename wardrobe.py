"""Local wardrobe storage: a SQLite database plus a folder of photos.

Everything lives in the data folder next to this file and never leaves the PC.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_NAME = "wardrobe.db"
IMAGES_FOLDER = "images"

# Fixed vocabularies keep the data consistent for the AI in later milestones.
CATEGORIES = ("Top", "Mid layer", "Outerwear", "Bottom", "Dress", "Footwear", "Accessory")
WARMTH_LABELS = {1: "Very light", 2: "Light", 3: "Medium", 4: "Warm", 5: "Very warm"}
# How an item looks. Each one may also be unknown: "" for colour and pattern, 0 for formality.
COLOURS = (
    *("Black", "White", "Grey", "Navy", "Beige", "Brown", "Denim", "Olive"),
    *("Red", "Orange", "Yellow", "Green", "Blue", "Purple", "Pink", "Burgundy"),
)
PATTERNS = ("Solid", "Striped", "Checked", "Floral", "Graphic", "Other")
FORMALITY_LABELS = {1: "Sporty", 2: "Casual", 3: "Smart casual", 4: "Business", 5: "Formal"}

MAX_NAME_LENGTH = 80
MAX_SUITABILITY_LENGTH = 200
MAX_IMAGE_BYTES = 10 * 1024 * 1024
# Photos are identified by their first bytes, never by the file name the user gave.
IMAGE_SIGNATURES = {b"\xff\xd8\xff": ".jpg", b"\x89PNG\r\n\x1a\n": ".png"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS clothing_items (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL,
    category        TEXT NOT NULL,
    warmth_rating   INTEGER NOT NULL CHECK (warmth_rating BETWEEN 1 AND 5),
    water_resistant INTEGER NOT NULL DEFAULT 0 CHECK (water_resistant IN (0, 1)),
    image_path      TEXT,
    created_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    weather_suitability TEXT NOT NULL DEFAULT '',
    colour          TEXT NOT NULL DEFAULT '',
    pattern         TEXT NOT NULL DEFAULT '',
    formality       INTEGER NOT NULL DEFAULT 0 CHECK (formality BETWEEN 0 AND 5),
    in_wash         INTEGER NOT NULL DEFAULT 0 CHECK (in_wash IN (0, 1))
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS wears (
    item_id INTEGER NOT NULL,
    worn_on TEXT NOT NULL,
    PRIMARY KEY (item_id, worn_on)
);
"""
# Columns added after the first version. Databases created before then are upgraded in place.
ADDED_COLUMNS = {
    "weather_suitability": "TEXT NOT NULL DEFAULT ''",
    "colour": "TEXT NOT NULL DEFAULT ''",
    "pattern": "TEXT NOT NULL DEFAULT ''",
    "formality": "INTEGER NOT NULL DEFAULT 0 CHECK (formality BETWEEN 0 AND 5)",
    "in_wash": "INTEGER NOT NULL DEFAULT 0 CHECK (in_wash IN (0, 1))",
}


class WardrobeError(Exception):
    """A problem the user can be told about (bad input, bad photo, database trouble)."""


@dataclass(frozen=True)
class Item:
    id: int
    name: str
    category: str
    warmth_rating: int
    water_resistant: bool
    image_path: str | None  # relative to DATA_DIR, so the data folder can be moved
    created_at: str
    weather_suitability: str = ""
    colour: str = ""
    pattern: str = ""
    formality: int = 0
    in_wash: bool = False  # in the laundry, so not available to wear

    @property
    def warmth_label(self) -> str:
        return WARMTH_LABELS.get(self.warmth_rating, "Unknown")

    @property
    def styled(self) -> bool:
        """True once colour, pattern and formality are all known."""
        return bool(self.colour and self.pattern and self.formality)

    @property
    def style_label(self) -> str:
        """The known style details in words, for example "Navy, striped, casual"."""
        parts = [self.colour, self.pattern, FORMALITY_LABELS.get(self.formality, "")]
        return ", ".join(part for part in parts if part).capitalize()


@contextmanager
def _connect():
    """Open the database, creating it on first use. Commits on success, rolls back on error."""
    connection = None
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(DATA_DIR / DB_NAME)
        connection.row_factory = sqlite3.Row
        connection.executescript(SCHEMA)
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(clothing_items)")}
        for column, definition in ADDED_COLUMNS.items():
            if column not in columns:
                connection.execute(f"ALTER TABLE clothing_items ADD COLUMN {column} {definition}")
        with connection:
            yield connection
    except (sqlite3.Error, OSError) as exc:
        raise WardrobeError(f"The wardrobe database could not be used: {exc}") from exc
    finally:
        if connection is not None:
            connection.close()


def _image_extension(data: bytes) -> str:
    if len(data) > MAX_IMAGE_BYTES:
        raise WardrobeError(f"Photos are limited to {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    for signature, extension in IMAGE_SIGNATURES.items():
        if data.startswith(signature):
            return extension
    raise WardrobeError("That file is not a JPG or PNG image.")


def check_image(data: bytes) -> None:
    """Raise WardrobeError unless the bytes are a JPG or PNG within the size limit."""
    _image_extension(data)


def _save_image(data: bytes) -> str:
    extension = _image_extension(data)
    relative = f"{IMAGES_FOLDER}/{uuid.uuid4().hex}{extension}"
    try:
        (DATA_DIR / IMAGES_FOLDER).mkdir(parents=True, exist_ok=True)
        (DATA_DIR / relative).write_bytes(data)
    except OSError as exc:
        raise WardrobeError(f"The photo could not be saved: {exc}") from exc
    return relative


def _resolve_image(relative: str | None) -> Path | None:
    """Absolute path of a stored photo, or None if it is not inside the images folder."""
    if not relative:
        return None
    images_dir = (DATA_DIR / IMAGES_FOLDER).resolve()
    path = (DATA_DIR / relative).resolve()
    return path if path.parent == images_dir else None


def _remove_image(relative: str | None) -> None:
    path = _resolve_image(relative)
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # a leftover photo file is harmless; the item itself is already gone


def image_file(item: Item) -> Path | None:
    """The item's photo on disk, or None if it has no photo or the file is missing."""
    path = _resolve_image(item.image_path)
    return path if path is not None and path.is_file() else None


def _check_style(colour: str, pattern: str, formality: int) -> None:
    """Raise WardrobeError unless each style detail is from its list or left unknown."""
    if colour and colour not in COLOURS:
        raise WardrobeError("Pick a colour from the list.")
    if pattern and pattern not in PATTERNS:
        raise WardrobeError("Pick a pattern from the list.")
    if isinstance(formality, bool) or not isinstance(formality, int) or formality not in (0, *FORMALITY_LABELS):
        raise WardrobeError("Pick a formality from the list.")


def _check_details(name: str, category: str, warmth_rating: int, weather_suitability: str) -> tuple[str, str]:
    """Raise WardrobeError unless the item's details are valid. Returns the name and
    weather suitability with surrounding spaces removed."""
    if not isinstance(name, str):
        raise WardrobeError("Give the item a name.")
    if not isinstance(weather_suitability, str):
        raise WardrobeError("Weather suitability must be text.")
    name = name.strip()
    weather_suitability = weather_suitability.strip()
    if len(weather_suitability) > MAX_SUITABILITY_LENGTH:
        raise WardrobeError(f"Weather suitability is limited to {MAX_SUITABILITY_LENGTH} characters.")
    if not name:
        raise WardrobeError("Give the item a name.")
    if len(name) > MAX_NAME_LENGTH:
        raise WardrobeError(f"Names are limited to {MAX_NAME_LENGTH} characters.")
    if category not in CATEGORIES:
        raise WardrobeError("Pick a category from the list.")
    if isinstance(warmth_rating, bool) or not isinstance(warmth_rating, int) or warmth_rating not in WARMTH_LABELS:
        raise WardrobeError("Warmth must be a whole number from 1 to 5.")
    return name, weather_suitability


def add_item(
    name: str,
    category: str,
    warmth_rating: int,
    water_resistant: bool,
    image_bytes: bytes | None = None,
    weather_suitability: str = "",
    colour: str = "",
    pattern: str = "",
    formality: int = 0,
) -> int:
    """Validate and store a clothing item. Returns the new item's id."""
    name, weather_suitability = _check_details(name, category, warmth_rating, weather_suitability)
    _check_style(colour, pattern, formality)

    image_path = _save_image(image_bytes) if image_bytes else None
    try:
        with _connect() as connection:
            cursor = connection.execute(
                "INSERT INTO clothing_items "
                "(name, category, warmth_rating, water_resistant, image_path, weather_suitability, "
                "colour, pattern, formality) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (name, category, warmth_rating, int(bool(water_resistant)), image_path, weather_suitability)
                + (colour, pattern, formality),
            )
            return cursor.lastrowid
    except WardrobeError:
        _remove_image(image_path)  # do not leave an orphan photo behind
        raise


def update_item(
    item_id: int,
    name: str,
    category: str,
    warmth_rating: int,
    water_resistant: bool,
    weather_suitability: str = "",
    colour: str = "",
    pattern: str = "",
    formality: int = 0,
) -> bool:
    """Change everything about an item except its photo. Returns False if the item does not exist."""
    name, weather_suitability = _check_details(name, category, warmth_rating, weather_suitability)
    _check_style(colour, pattern, formality)
    with _connect() as connection:
        cursor = connection.execute(
            "UPDATE clothing_items SET name = ?, category = ?, warmth_rating = ?, water_resistant = ?, "
            "weather_suitability = ?, colour = ?, pattern = ?, formality = ? WHERE id = ?",
            (name, category, warmth_rating, int(bool(water_resistant)), weather_suitability)
            + (colour, pattern, formality, item_id),
        )
        return cursor.rowcount > 0


def set_style(item_id: int, colour: str, pattern: str, formality: int) -> bool:
    """Change how an item looks. Returns False if the item does not exist."""
    _check_style(colour, pattern, formality)
    with _connect() as connection:
        cursor = connection.execute(
            "UPDATE clothing_items SET colour = ?, pattern = ?, formality = ? WHERE id = ?",
            (colour, pattern, formality, item_id),
        )
        return cursor.rowcount > 0


def list_items() -> list[Item]:
    """All items, grouped by category in CATEGORIES order, then by name."""
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, name, category, warmth_rating, water_resistant, image_path, created_at, "
            "weather_suitability, colour, pattern, formality, in_wash FROM clothing_items"
        ).fetchall()
    items = [
        Item(
            id=row["id"],
            name=row["name"],
            category=row["category"],
            warmth_rating=row["warmth_rating"],
            water_resistant=bool(row["water_resistant"]),
            image_path=row["image_path"],
            created_at=row["created_at"],
            weather_suitability=row["weather_suitability"],
            colour=row["colour"],
            pattern=row["pattern"],
            formality=row["formality"],
            in_wash=bool(row["in_wash"]),
        )
        for row in rows
    ]
    order = {category: index for index, category in enumerate(CATEGORIES)}
    return sorted(items, key=lambda item: (order.get(item.category, len(order)), item.name.lower(), item.id))


def delete_item(item_id: int) -> bool:
    """Delete an item and its photo. Returns False if the item did not exist."""
    with _connect() as connection:
        row = connection.execute("SELECT image_path FROM clothing_items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            return False
        connection.execute("DELETE FROM clothing_items WHERE id = ?", (item_id,))
        connection.execute("DELETE FROM wears WHERE item_id = ?", (item_id,))
    _remove_image(row["image_path"])
    return True


def set_in_wash(item_id: int, in_wash: bool) -> bool:
    """Put an item in the wash or take it out. Returns False if the item does not exist."""
    if not isinstance(in_wash, bool):
        raise WardrobeError("In the wash must be yes or no.")
    with _connect() as connection:
        cursor = connection.execute("UPDATE clothing_items SET in_wash = ? WHERE id = ?", (int(in_wash), item_id))
        return cursor.rowcount > 0


def all_clean() -> int:
    """Take every item out of the wash. Returns how many items were in it."""
    with _connect() as connection:
        return connection.execute("UPDATE clothing_items SET in_wash = 0 WHERE in_wash = 1").rowcount


@dataclass(frozen=True)
class Wear:
    times: int  # days the item was logged as worn
    last: date  # the most recent of those days


def record_wear(item_ids: list[int], day: date) -> int:
    """Log the items as worn on the day. Ids that are not in the wardrobe are skipped, and an
    item is counted at most once a day. Returns how many new entries were logged."""
    if not isinstance(day, date) or isinstance(day, datetime):
        raise WardrobeError("Pick the day the clothes were worn.")
    ids = [item_id for item_id in item_ids if isinstance(item_id, int) and not isinstance(item_id, bool)]
    if len(ids) != len(item_ids):
        raise WardrobeError("Only wardrobe items can be logged as worn.")
    added = 0
    with _connect() as connection:
        for item_id in dict.fromkeys(ids):
            added += connection.execute(
                "INSERT OR IGNORE INTO wears (item_id, worn_on) SELECT id, ? FROM clothing_items WHERE id = ?",
                (day.isoformat(), item_id),
            ).rowcount
    return added


def wear_summary() -> dict[int, Wear]:
    """How often and how recently each item was worn. Items never worn are left out."""
    with _connect() as connection:
        rows = connection.execute(
            "SELECT item_id, COUNT(*) AS times, MAX(worn_on) AS last FROM wears GROUP BY item_id"
        ).fetchall()
    summary = {}
    for row in rows:
        try:
            summary[row["item_id"]] = Wear(row["times"], date.fromisoformat(row["last"]))
        except (TypeError, ValueError):
            continue  # a damaged entry is skipped rather than breaking the whole wardrobe
    return summary


def get_setting(key: str, default: str = "") -> str:
    with _connect() as connection:
        row = connection.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    with _connect() as connection:
        connection.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
