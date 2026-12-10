"""Weather Wardrobe: Streamlit UI.

Run with:  streamlit run app.py
"""

import hashlib
import html
import json
from datetime import date
from pathlib import Path

import streamlit as st

import ollama_client
import packing
import recommender
import style
import tagger
import wardrobe
import weather

METRIC_LABEL = "Metric (°C, km/h)"
IMPERIAL_LABEL = "Imperial (°F, mph)"
GRID_COLUMNS = 3
OUTFIT_COLUMNS = 2  # pieces of a recommended outfit per row; each carries a sentence of reasoning
# Style details may be left unknown, shown as "Not set".
COLOUR_CHOICES = ("", *wardrobe.COLOURS)
PATTERN_CHOICES = ("", *wardrobe.PATTERNS)
FORMALITY_CHOICES = (0, *wardrobe.FORMALITY_LABELS)
# Whole degrees Celsius added to "feels like". Negative is for people who run cold.
FEEL_OFFSETS = tuple(range(-weather.MAX_FEEL_OFFSET_C, weather.MAX_FEEL_OFFSET_C + 1))
ANY_OCCASION = "Anything"
OCCASION_CHOICES = (ANY_OCCASION, *style.OCCASIONS)
# One button per answer to "how did it feel?": label, icon, and the change to the feels like offset.
FEEL_RATINGS = (
    ("Too cold", ":material/ac_unit:", -1),
    ("Just right", ":material/check:", 0),
    ("Too warm", ":material/sunny:", 1),
)
TRIP_DEFAULT_DAYS = 4  # a new trip starts as today and the next three days
# The model offered for download when no installed model can do a kind of job, with its size.
STARTER_MODELS = {"text": ("llama3.2", "about 2 GB"), "vision": ("llama3.2-vision", "about 8 GB")}
GIGABYTE = 1_000_000_000
# The look: colour is the data. app.css holds the layout of the colour wraps;
# .streamlit/config.toml the theme colours and the font.
STYLESHEET = Path(__file__).with_name("app.css")
# The shade scale for feels like temperatures: (below this many °C, name, colour).
# Anything at or above the last limit takes the last shade.
SHADES = (
    (-8, "Bitter", "#1E3F9E"),
    (-3, "Freezing", "#2B59C3"),
    (2, "Frosty", "#4F8FE0"),
    (6, "Cold", "#36B3D9"),
    (10, "Chilly", "#19A7A0"),
    (14, "Cool", "#5DBB63"),
    (18, "Mild", "#B5D33D"),
    (23, "Warm", "#F2C230"),
    (31, "Hot", "#F07A2A"),
    (float("inf"), "Scorching", "#D7263D"),
)
# A swatch for each clothing colour the wardrobe knows.
COLOUR_SWATCHES = {
    "Black": "#1B1B1F",
    "White": "#FAFAF7",
    "Grey": "#8E9196",
    "Navy": "#1F2A44",
    "Beige": "#D8C3A0",
    "Brown": "#6B4426",
    "Denim": "#3E5C8A",
    "Olive": "#6B7038",
    "Red": "#C62B2B",
    "Orange": "#EE7A2A",
    "Yellow": "#F2C230",
    "Green": "#2E8B57",
    "Blue": "#2F6FD6",
    "Purple": "#6D3FA6",
    "Pink": "#F08CB4",
    "Burgundy": "#7A1F35",
}
INK, PAPER = "#15171C", "#FFFFFF"


@st.cache_data(ttl=3600, show_spinner=False)
def find_locations(place: str) -> list[weather.Location]:
    return weather.geocode(place)


@st.cache_data(ttl=900, show_spinner=False)
def load_forecast(latitude: float, longitude: float) -> dict:
    return weather.fetch_forecast(latitude, longitude)


@st.cache_data(ttl=30, show_spinner=False)
def installed_models() -> list[ollama_client.Model]:
    return ollama_client.list_models()


def saved_preferences() -> dict[str, str]:
    """Saved preferences, read once per browser session. Widget defaults must stay
    the same between reruns, or Streamlit would treat them as new widgets."""
    return st.session_state.setdefault(
        "saved",
        {
            key: recall(key)
            for key in (
                *("city", "imperial", "location", "vision_model", "text_model", "occasion", "feel_offset"),
                *("trip_city", "trip_location"),
            )
        },
    )


def saved_offset(text: str) -> int:
    """The saved feels like adjustment, or 0 if it is missing or damaged."""
    try:
        value = int(text)
    except ValueError:
        return 0
    return value if value in FEEL_OFFSETS else 0


def feel_label(offset: float, units: weather.Units) -> str:
    """How the weather feels to the user in words, for example "2°C colder"."""
    if not offset:
        return "Like the forecast"
    return f"{units.temp_delta(abs(offset))} {'colder' if offset < 0 else 'warmer'}"


def recall(key: str) -> str:
    """Read a saved preference. Preferences are a convenience, so a database
    problem here falls back to the default; the Wardrobe tab reports the real error."""
    try:
        return wardrobe.get_setting(key)
    except wardrobe.WardrobeError:
        return ""


def remember(key: str, value: str) -> None:
    """Save a preference if it changed. See recall() for why errors are not shown here."""
    try:
        if wardrobe.get_setting(key) != value:
            wardrobe.set_setting(key, value)
    except wardrobe.WardrobeError:
        pass


def shade(feels_like_c: float) -> tuple[str, str]:
    """The shade name and colour for a feels like temperature in °C."""
    for limit, name, colour in SHADES:
        if feels_like_c < limit:
            return name, colour
    return SHADES[-1][1], SHADES[-1][2]


def _luminance(colour: str) -> float:
    """Relative luminance of a #RRGGBB colour, as WCAG defines it."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def text_on(colour: str) -> str:
    """Ink or white, whichever reads better on the colour. Never a grey."""
    light = _luminance(colour)
    ink_contrast = (light + 0.05) / (_luminance(INK) + 0.05)
    white_contrast = (_luminance(PAPER) + 0.05) / (light + 0.05)
    return INK if ink_contrast >= white_contrast else PAPER


def wrap(colour: str, label: str, extra: str = "") -> str:
    """One colour wrap: a solid block with its label in ink or white."""
    return (
        f'<div class="ww-wrap{extra}" style="background:{colour};color:{text_on(colour)}">'
        f"{html.escape(label)}</div>"
    )


def shade_band(forecast: weather.DayForecast, units: weather.Units) -> None:
    """The signature: the day as a shade card, one wrap per hour coloured by how it feels to you.
    Only the hours the parts of the day cover, so the band matches the date line above it."""
    first, last = forecast.periods[0].start_hour, forecast.periods[-1].end_hour
    hours = [point for point in forecast.hourly if first <= point.hour <= last] or list(forecast.hourly)
    wraps = "".join(
        f'<div class="ww-hour" style="background:{colour};color:{text_on(colour)}" '
        f'title="{point.hour:02d}:00, {name.lower()}, feels like {html.escape(units.temp(point.feels_like))}">'
        f"<span>{point.hour:02d}</span></div>"
        for point in hours
        for name, colour in [shade(point.feels_like)]
    )
    names = list(dict.fromkeys(shade(point.feels_like)[0] for point in hours))
    label = f"Hourly feels like, from {names[0].lower()} to {names[-1].lower()}" if names else "Hourly feels like"
    st.html(f'<div class="ww-band" role="img" aria-label="{html.escape(label)}">{wraps}</div>')
    shade_key(set(names), units)


def shade_key(present: set[str], units: weather.Units) -> None:
    """The whole scale in order, coldest first, so any one colour can be placed.
    The shades the day reaches stand taller than the rest."""
    steps = []
    lower = None
    for limit, name, colour in SHADES:
        if lower is None:
            span = f"below {units.temp(limit)}"
        elif limit == float("inf"):
            span = f"{units.temp(lower)} and above"
        else:
            span = f"{units.temp(lower)} to {units.temp(limit)}"
        lower = limit
        today = " ww-key-today" if name in present else ""
        steps.append(
            f'<li class="ww-key-step{today}" style="background:{colour};color:{text_on(colour)}" '
            f'title="{html.escape(name)}, feels like {html.escape(span)}">{html.escape(name)}</li>'
        )
    st.html(f'<ol class="ww-key" aria-label="Shade scale, coldest first">{"".join(steps)}</ol>')


def range_chips(forecast: weather.DayForecast, units: weather.Units) -> None:
    """The day's low and high as two shade chips, coloured by the coldest and warmest it feels."""
    feels = [point.feels_like for point in forecast.hourly] or [
        forecast.temp_min + forecast.feel_offset,
        forecast.temp_max + forecast.feel_offset,
    ]
    chips = []
    for title, temp, feel in (("Low", forecast.temp_min, min(feels)), ("High", forecast.temp_max, max(feels))):
        name, colour = shade(feel)
        chips.append(
            f'<div class="ww-chip"><div class="ww-chip-swatch" style="background:{colour};color:{text_on(colour)}">'
            f"{html.escape(name)}</div><p><span>{title}</span><strong>{html.escape(units.temp(temp))}</strong></p></div>"
        )
    st.html(
        f'<div class="ww-range">{"".join(chips)}<p class="ww-range-note">A swing of '
        f"<strong>{html.escape(units.temp_delta(forecast.swing))}</strong> from the coldest hour to the warmest.</p></div>"
    )


def colour_wrap(item: wardrobe.Item | None) -> None:
    """A wrap of the garment's own colour, named, under its photo. Nothing when the colour is unknown."""
    colour = style.colour_of(item) if item else ""
    if colour in COLOUR_SWATCHES:
        st.html(wrap(COLOUR_SWATCHES[colour], colour, " ww-wrap-white" if colour == "White" else ""))


def show_forecast(location: weather.Location, forecast: weather.DayForecast, units: weather.Units) -> None:
    st.subheader(location.label)
    st.caption(f"{forecast.day:%A %d %B %Y}, 06:00 to 23:00 local time")

    shade_band(forecast, units)
    range_chips(forecast, units)
    if forecast.feel_offset:
        st.caption(
            f"Feels like values are adjusted for you: {feel_label(forecast.feel_offset, units)} "
            "than the forecast. Change this in the sidebar."
        )

    alerts = weather.build_alerts(forecast, units)
    for alert in alerts:
        st.warning(alert)
    if not alerts:
        st.success("Steady weather all day. No big changes to plan around.")


def show_periods(forecast: weather.DayForecast, units: weather.Units) -> None:
    """The day in parts, after the outfit: detail to check, not the headline. Each part opens
    with a wrap in the shade of how it feels, the same scale as the hourly band."""
    st.subheader("The day in detail")
    for index, (column, period) in enumerate(zip(st.columns(len(forecast.periods)), forecast.periods)):
        with column, st.container(border=True, key=f"period_{index}"):
            st.html(wrap(shade(period.feels_like)[1], shade(period.feels_like)[0], " ww-wrap-top"))
            st.markdown(f"**{period.name}**")
            st.caption(period.hours)
            st.metric("Feels like", units.temp(period.feels_like))
            st.markdown(
                f"**{period.condition}**  \n"
                f"{units.temp(period.temp_min)} to {units.temp(period.temp_max)}  \n"
                f"Wind {units.speed(period.wind_max)}, gusts {units.speed(period.gust_max)}  \n"
                f"Rain {period.rain_chance}%, {units.rain(period.rain_mm)}"
            )

    with st.expander("Hourly temperature"):
        st.line_chart(
            {
                "Hour": [point.hour for point in forecast.hourly],
                "Temperature": [round(units.temp_value(point.temp), 1) for point in forecast.hourly],
                "Feels like": [round(units.temp_value(point.feels_like), 1) for point in forecast.hourly],
            },
            x="Hour",
            y=["Temperature", "Feels like"],
            y_label="°F" if units.imperial else "°C",
        )


def sidebar() -> tuple[str, weather.Units, int, str]:
    """Draw the sidebar settings. Returns the city, the units, the feels like adjustment
    and which day to show. Units and the adjustment apply to every tab."""
    saved = saved_preferences()
    with st.sidebar:
        place = st.text_input(
            "City",
            value=saved["city"],
            placeholder="For example: Chicago",
            max_chars=weather.MAX_PLACE_LENGTH,
        ).strip()
        unit_choice = st.radio("Units", [METRIC_LABEL, IMPERIAL_LABEL], index=int(saved["imperial"] == "1"))
        units = weather.Units(imperial=unit_choice == IMPERIAL_LABEL)
        remember("imperial", "1" if units.imperial else "0")
        st.session_state.setdefault("feel_offset", saved_offset(saved["feel_offset"]))
        offset = st.select_slider(
            "How the weather feels to you",
            options=FEEL_OFFSETS,
            format_func=lambda value: feel_label(value, units),
            key="feel_offset",
            help="Move left if you are often colder than people around you, right if you are often warmer. "
            "Outfits are picked for how the weather feels to you.",
        )
        remember("feel_offset", str(offset))
        day_choice = st.radio("Day", ["Today", "Tomorrow"], horizontal=True)
    return place, units, offset, day_choice


def pick_location(matches: list[weather.Location], saved_label: str, where, key: str | None = None) -> weather.Location:
    """The first match, or the user's pick when the name fits several places."""
    if len(matches) == 1:
        return matches[0]
    saved_index = next((i for i, match in enumerate(matches) if match.label == saved_label), 0)
    return where.selectbox("Which one?", matches, index=saved_index, format_func=lambda match: match.label, key=key)


def forecast_tab(place: str, units: weather.Units, offset: int, day_choice: str) -> None:
    saved = saved_preferences()
    if not place:
        st.info("Enter a city in the sidebar to see the forecast.")
        return

    try:
        with st.spinner("Fetching the forecast..."):
            matches = find_locations(place)
            if not matches:
                st.warning(f'No place found called "{place}". Check the spelling or try a bigger city nearby.')
                return
            location = pick_location(matches, saved["location"], st.sidebar)
            remember("city", place)
            remember("location", location.label)

            payload = load_forecast(location.latitude, location.longitude)
            days = weather.available_days(payload)
            day = days[1] if day_choice == "Tomorrow" and len(days) > 1 else days[0]
            forecast = weather.personalise(weather.parse_day(payload, day), offset)
    except weather.WeatherError as error:
        st.error(str(error))
        st.button("Try again")  # failed lookups are never cached, so a rerun retries
        return

    show_forecast(location, forecast, units)
    recommendation_section(location, forecast, units, today=forecast.day == days[0])
    show_periods(forecast, units)


def trip_dates(days: list[date]) -> list[date]:
    """Draw the trip's date range picker, limited to the days the forecast covers.
    Returns the days of the trip, or an empty list while no range is picked."""
    default = (days[0], days[min(TRIP_DEFAULT_DAYS, len(days)) - 1])
    stored = st.session_state.get("trip_dates")
    # The forecast moves on a day at midnight, and another city may be in another time zone.
    if stored is not None and not all(days[0] <= day <= days[-1] for day in stored):
        del st.session_state["trip_dates"]
    picked = st.date_input(
        "Dates",
        value=default,
        min_value=days[0],
        max_value=days[-1],
        key="trip_dates",
        help=f"Up to {len(days)} days, as far ahead as the forecast goes.",
    )
    if not picked:
        return []
    return [day for day in days if picked[0] <= day <= picked[-1]]


def packed_label(piece: packing.PackedPiece, trip_days: int) -> str:
    """One line of the packing list, for example "Navy jeans, worn 3 of 5 days"."""
    if piece.item is None:
        amount = f", pack {piece.quantity}" if piece.quantity > 1 else ""
        return f"{piece.name}{amount}. Not in your wardrobe, a general suggestion."
    worn = "worn every day" if len(piece.days) == trip_days else f"worn {len(piece.days)} of {trip_days} days"
    return f"{piece.name}, {worn}"


def trip_band(result: packing.PackingList) -> None:
    """The trip as a shade card: one wrap per day, coloured by the day's average feels like."""
    wraps = []
    for day in result.days:
        feels = [period.feels_like for period in day.forecast.periods]
        if not feels:
            continue
        name, colour = shade(sum(feels) / len(feels))
        wraps.append(
            f'<div class="ww-day" style="background:{colour};color:{text_on(colour)}" title="{html.escape(name)}">'
            f"<span>{day.day:%a}</span>{day.day:%d}<small>{html.escape(name)}</small></div>"
        )
    if wraps:
        st.html(f'<div class="ww-band ww-band-days" role="img" aria-label="Each trip day by how it feels">{"".join(wraps)}</div>')


def show_packing_list(location: weather.Location, result: packing.PackingList, units: weather.Units) -> None:
    count = len(result.days)
    first, last = result.days[0].day, result.days[-1].day
    span = f"{first:%A %d %B}" if count == 1 else f"{first:%a %d %b} to {last:%a %d %b}"
    own = sum(1 for piece in result.pieces if piece.item)
    st.subheader(f"Packing list for {location.name}")
    st.caption(
        f"{span}, {count} day{'s' if count != 1 else ''}. {len(result.pieces)} things to pack, "
        f"{own} from your wardrobe. Tick them off as they go in the bag."
    )
    offset = result.days[0].forecast.feel_offset
    if offset:
        st.caption(f"Dressed for how the weather feels to you: {feel_label(offset, units)} than the forecast.")
    for note in result.notes:
        st.warning(note)
    trip_band(result)

    for category in wardrobe.CATEGORIES:
        pieces = [piece for piece in result.pieces if piece.category == category]
        if pieces:
            st.markdown(f"**{packing.PLURALS[category].capitalize()}**")
        for piece in pieces:
            st.checkbox(packed_label(piece, count), key=f"packed_{piece.item.id if piece.item else piece.name}")

    with st.expander("What to wear each day", expanded=count <= TRIP_DEFAULT_DAYS):
        for day in result.days:
            with st.container(border=True, key=f"tripday_{day.day:%Y%m%d}"):
                feels = [period.feels_like for period in day.forecast.periods]
                name, colour = shade(sum(feels) / len(feels)) if feels else ("", "")
                if name:
                    st.html(wrap(colour, name, " ww-wrap-top"))
                st.markdown(f"**{day.day:%A %d %B}**")
                st.caption(packing.outline(day.forecast, units))
                st.write(", ".join(piece.name for piece in day.pieces))


def trip_tab(units: weather.Units, offset: int) -> None:
    st.caption(
        f"Pick where you are going and when, up to {weather.MAX_FORECAST_DAYS} days from today. You get one "
        "packing list from your own wardrobe that covers every day, with pieces worn again the way people "
        "do when travelling: shoes and coats all trip, bottoms a few days, tops twice with a day off between."
    )
    saved = saved_preferences()
    place = st.text_input(
        "Where to",
        value=saved["trip_city"],
        placeholder="For example: Lisbon",
        max_chars=weather.MAX_PLACE_LENGTH,
        key="trip_city",
    ).strip()
    if not place:
        st.info("Type where you are going to get a packing list.")
        return

    try:
        with st.spinner("Fetching the forecast..."):
            matches = find_locations(place)
            if not matches:
                st.warning(f'No place found called "{place}". Check the spelling or try a bigger city nearby.')
                return
            location = pick_location(matches, saved["trip_location"], st, "trip_location")
            remember("trip_city", place)
            remember("trip_location", location.label)
            payload = load_forecast(location.latitude, location.longitude)
            days = weather.available_days(payload)
    except weather.WeatherError as error:
        st.error(str(error))
        st.button("Try again", key="trip_retry")  # failed lookups are never cached, so a rerun retries
        return

    chosen = trip_dates(days)
    st.session_state.setdefault("trip_occasion", ANY_OCCASION)
    choice = st.segmented_control(
        "What is the trip for?",
        OCCASION_CHOICES,
        key="trip_occasion",
        help="A work trip skips sporty pieces, and a gym trip skips dressy ones.",
    )
    occasion = choice if choice in style.OCCASIONS else ""
    if not chosen:
        st.info("Pick the first and last day of the trip.")
        return

    try:
        items = wardrobe.list_items()
        forecasts = [weather.personalise(weather.parse_day(payload, day), offset) for day in chosen]
        result = packing.build(forecasts, items, occasion)
    except (wardrobe.WardrobeError, weather.WeatherError, packing.PackingError) as error:
        st.error(str(error))
        return
    if not items:
        st.caption(
            "Your wardrobe is empty, so this is general advice. Add your clothes in the Wardrobe tab "
            "to pack from what you own."
        )
    show_packing_list(location, result, units)


def show_recommendation(result: recommender.Recommendation, forecast: weather.DayForecast, occasion: str) -> None:
    period_names = [period.name for period in forecast.periods]
    if result.summary:
        st.write(result.summary)
    for warning in result.warnings:
        st.warning(warning)
    verdict = style.review([piece.item for piece in result.pieces if piece.item], occasion)
    if verdict.praise:
        st.markdown(f"**Why it works:** {verdict.praise}")
    for problem in verdict.problems:
        st.info(f"Style note: {problem}")

    # The outfit as a shade card: each piece's photo sits on a wrap of its own colour.
    # A fresh row of columns per pair keeps the cards of each row level with each other.
    width = min(OUTFIT_COLUMNS, max(len(result.pieces), 1))
    for index, piece in enumerate(result.pieces):
        if index % width == 0:
            columns = st.columns(width)
        with columns[index % width].container(border=True, key=f"piece_{index}"):
            picture = wardrobe.image_file(piece.item) if piece.item else None
            if picture:
                st.image(str(picture), width="stretch")
            colour_wrap(piece.item)
            st.markdown(f"**{piece.name}**")
            source = "From your wardrobe" if piece.item else "Not in your wardrobe, a general suggestion"
            st.caption(f"{piece.category}. Wear: {recommender.when_label(piece, period_names).lower()}. {source}.")
            if piece.reason:
                st.write(piece.reason)

    # Kept close at hand but folded away: people adjust layers as the day goes without being told.
    with st.expander("Through the day", icon=":material/schedule:"):
        for column, period in zip(st.columns(len(period_names)), forecast.periods):
            with column:
                st.markdown(f"**{period.name}**")
                st.caption(period.hours)
                st.markdown("\n".join(f"- {piece.name}" for piece in result.worn_in(period.name)) or "Nothing listed.")


def recommendation_section(
    location: weather.Location, forecast: weather.DayForecast, units: weather.Units, today: bool
) -> None:
    """today is True when the forecast shown is for the current day, the only day clothes can be worn."""
    st.subheader("What to wear")
    message = st.session_state.pop("feel_flash", None)  # set by rate_outfit()
    if message:
        st.success(message)
    try:
        items = wardrobe.list_items()
        wears = wardrobe.wear_summary()
    except wardrobe.WardrobeError as error:
        st.error(str(error))
        return
    available = [item for item in items if not item.in_wash]
    if not items:
        st.caption(
            "Your wardrobe is empty, so this will be general advice. Add your clothes in the "
            "Wardrobe tab to get outfits picked from what you own."
        )
    elif not available:
        st.caption(
            "Everything is in the wash, so this will be general advice. Mark clean clothes in the Wardrobe tab."
        )

    # The occasion leads; the model sits beside it, so the button stays in the first screen.
    occasion_column, model_column = st.columns([3, 2], vertical_alignment="bottom")
    with model_column:
        model = pick_model("Outfit recommendations", "text", "text_model")
    if model is None:
        return

    saved = saved_preferences()["occasion"]
    st.session_state.setdefault("occasion", saved if saved in style.OCCASIONS else ANY_OCCASION)
    choice = occasion_column.segmented_control(
        "What is today for?",
        OCCASION_CHOICES,
        key="occasion",
        help="Outfits for work or going out skip sporty pieces, and gym outfits skip dressy ones.",
    )
    occasion = choice if choice in style.OCCASIONS else ""  # nothing picked means anything goes
    remember("occasion", occasion)

    # A recommendation is kept until the day, place, units, feel, occasion, model or wardrobe changes.
    # Putting clothes in the wash changes the wardrobe. Logging what was worn does not.
    wardrobe_fingerprint = hashlib.sha256(repr(items).encode("utf-8")).hexdigest()
    key = [
        location.label,
        forecast.day.isoformat(),
        units.imperial,
        model.name,
        wardrobe_fingerprint,
        forecast.feel_offset,
        occasion,
    ]
    result = saved_recommendation(key, available, forecast, units)

    if st.button("Refresh recommendation" if result else "Recommend an outfit", type="secondary" if result else "primary"):
        waiting = f"Choosing an outfit with {model.name}. The first one can take a minute while the model loads."
        with st.spinner(waiting, show_time=True):
            try:
                last_worn = {item_id: wear.last for item_id, wear in wears.items()}
                result = recommender.recommend(forecast, units, available, model, occasion, last_worn)
            except recommender.RecommendationError as error:
                st.error(f"{error} Your earlier recommendation is still shown below." if result else str(error))
            else:
                st.session_state.recommendation = (key, result)
                remember("recommendation", json.dumps({"for": key, "answer": recommender.as_answer(result)}))
                st.rerun()

    if result:
        show_recommendation(result, forecast, occasion)
        if today:  # tomorrow's outfit has not been worn yet
            feel_feedback(key, units, result, forecast.day)


def feel_feedback(key: list, units: weather.Units, result: recommender.Recommendation, day: date) -> None:
    """Buttons to say how the outfit felt. Any answer logs its wardrobe pieces as worn on the day,
    and a too cold or too warm answer nudges the feels like adjustment one degree.

    Each recommendation can be answered once. A changed adjustment changes the recommendation
    key, so that outfit is replaced by the button to ask for a new one.
    """
    if recall("rated") == json.dumps(key):
        return
    item_ids = [piece.item.id for piece in result.pieces if piece.item]
    st.markdown("**Wore it? How did it feel?**")
    if item_ids:
        st.caption("Your answer also logs these clothes as worn today, so they are not picked again straight away.")
    row = st.container(horizontal=True)
    for label, icon, step in FEEL_RATINGS:
        row.button(
            label, icon=icon, key=f"feel_{step}", on_click=rate_outfit, args=(step, key, units, item_ids, day)
        )


def rate_outfit(step: int, key: list, units: weather.Units, item_ids: list[int], day: date) -> None:
    """Button callback: runs before the next run draws the sidebar slider, so it may change its value."""
    current = st.session_state.get("feel_offset", 0)
    new = max(min(current + step, FEEL_OFFSETS[-1]), FEEL_OFFSETS[0])
    remember("rated", json.dumps(key))
    if step == 0:
        message = "Good to hear. Outfits stay matched to how the weather feels to you now."
    elif new == current:
        message = f"The adjustment is already at its limit: {feel_label(new, units)}."
    else:
        st.session_state.feel_offset = new
        remember("feel_offset", str(new))
        feel = "the forecast as it is" if not new else f"weather that feels {feel_label(new, units)}"
        message = f"Noted. Outfits are now picked for {feel}. Ask for a new outfit to use it."
    if item_ids:
        try:
            logged = wardrobe.record_wear(item_ids, day)
        except wardrobe.WardrobeError as error:
            message += f" What you wore could not be logged: {error}"
        else:
            if logged:
                message = f"Logged {logged} piece{'s' if logged != 1 else ''} as worn today. {message}"
    st.session_state.feel_flash = message


def saved_recommendation(
    key: list, items: list[wardrobe.Item], forecast: weather.DayForecast, units: weather.Units
) -> recommender.Recommendation | None:
    """The recommendation made earlier for exactly this day, place, units, model and wardrobe, if any.

    It is kept in the browser session and also in the database, so it survives a page
    reload or an app restart. The saved copy goes through the same checks as a fresh answer.
    """
    in_session = st.session_state.get("recommendation")
    if in_session and in_session[0] == key:
        return in_session[1]
    try:
        saved = json.loads(recall("recommendation") or "{}")
        if saved.get("for") != key:
            return None
        result = recommender.parse_recommendation(
            saved["answer"], items, [period.name for period in forecast.periods], weather.build_alerts(forecast, units)
        )
    except (ValueError, KeyError, TypeError, AttributeError, recommender.RecommendationError):
        return None  # a damaged saved copy is simply ignored
    st.session_state.recommendation = (key, result)
    return result


def pick_model(feature: str, kind: str, setting: str, otherwise: str = "") -> ollama_client.Model | None:
    """Say which local model powers a feature (or why it is unavailable) and return it.

    kind is "vision" or "text". setting is the saved preference that remembers the choice.
    When no installed model can do the job, offers to download one.
    """
    try:
        models = [model for model in installed_models() if getattr(model, kind)]
    except ollama_client.OllamaError as error:
        st.warning(f"{feature} unavailable: {error} {otherwise}".strip())
        st.button("Check again", key=f"retry_{setting}")  # failed lookups are never cached, so a rerun retries
        return None
    if not models:
        name, size = STARTER_MODELS[kind]
        st.info(
            f"{feature} needs a {kind} model, and none is installed yet. Download {name} ({size}) to turn it on. "
            f"It runs on this PC, so nothing is uploaded. {otherwise}".strip()
        )
        row = st.container(horizontal=True)
        download = row.button(f"Download {name}", icon=":material/download:", type="primary", key=f"pull_{setting}")
        check = row.button("Check again", key=f"retry_{setting}")
        if download:
            download_model(name)
        elif check:
            installed_models.clear()
            st.rerun()
        return None
    if len(models) == 1:
        st.caption(f"{feature}: using {models[0].name}, running on this PC.")
        return models[0]

    names = [model.name for model in models]
    saved_name = saved_preferences()[setting]
    choice = st.selectbox(
        f"Model for {feature.lower()}",
        names,
        index=names.index(saved_name) if saved_name in names else 0,
        help="Runs on this PC through Ollama. Smaller models answer faster.",
    )
    remember(setting, choice)
    return models[names.index(choice)]


def download_text(name: str, progress: ollama_client.PullProgress) -> str:
    """What the progress bar says at each stage of a download."""
    if progress.status == "success":
        return f"{name} is ready."
    if progress.status.startswith(("verifying", "writing")):
        return f"Checking {name}. Almost done..."
    if progress.total:
        return (
            f"Downloading {name}: {progress.completed / GIGABYTE:.1f} of {progress.total / GIGABYTE:.1f} GB. "
            "Keep this page open until it finishes."
        )
    return f"Getting ready to download {name}..."


def download_model(name: str) -> None:
    """Download a model with a progress bar, then rerun so the features can use it.

    Clicking anything else in the app stops the download, and the next try carries on from there.
    """
    bar = st.progress(0.0, text=f"Getting ready to download {name}...")
    shown = [0.0]  # last fraction drawn; kept while Ollama is between parts

    def show(progress: ollama_client.PullProgress) -> None:
        if progress.fraction is not None:
            shown[0] = progress.fraction
        bar.progress(shown[0], text=download_text(name, progress))

    try:
        ollama_client.pull_model(name, show)
    except ollama_client.OllamaError as error:
        bar.empty()
        st.error(str(error))
        return
    installed_models.clear()
    st.rerun()


def autofill_from_photo(photo, model: ollama_client.Model, version: int) -> None:
    """Run the vision model once per uploaded photo and put its answer into the form fields.

    Must be called before the form is drawn: Streamlit only accepts new field values
    for widgets that have not been created yet in the current run.
    """
    if st.session_state.get("tagged_photo") != photo.file_id:
        waiting = f"Reading the photo with {model.name}. The first photo can take a minute while the model loads."
        with st.spinner(waiting, show_time=True):
            try:
                suggestion = tagger.suggest(photo.getvalue(), model)
            except tagger.TaggingError as error:
                st.session_state.tag_result = ("warning", str(error))
            else:
                st.session_state[f"add_name_{version}"] = suggestion.name
                st.session_state[f"add_category_{version}"] = suggestion.category
                st.session_state[f"add_warmth_{version}"] = suggestion.warmth_rating
                st.session_state[f"add_water_{version}"] = suggestion.water_resistant
                st.session_state[f"add_suitability_{version}"] = suggestion.weather_suitability
                st.session_state[f"add_{version}_colour"] = suggestion.colour
                st.session_state[f"add_{version}_pattern"] = suggestion.pattern
                st.session_state[f"add_{version}_formality"] = suggestion.formality
                st.session_state.tag_result = (
                    "success",
                    "Filled in from the photo. Check the details below, then add the item.",
                )
        st.session_state.tagged_photo = photo.file_id

    kind, message = st.session_state.tag_result
    (st.success if kind == "success" else st.warning)(message)
    if st.button("Read the photo again"):
        del st.session_state["tagged_photo"]
        st.rerun()


def style_inputs(key: str, places: list, colour: str = "", pattern: str = "", formality: int = 0) -> tuple[str, str, int]:
    """Dropdowns for colour, pattern and formality, one in each of the three places given.

    The starting values only apply the first time a key is used. After that the
    dropdowns keep what was last picked, or what auto-fill put into the session.
    """
    fields = (
        ("Colour", "colour", COLOUR_CHOICES, colour, lambda value: value or "Not set"),
        ("Pattern", "pattern", PATTERN_CHOICES, pattern, lambda value: value or "Not set"),
        ("Formality", "formality", FORMALITY_CHOICES, formality, lambda value: wardrobe.FORMALITY_LABELS.get(value, "Not set")),
    )
    picked = []
    for place, (label, name, choices, start, show) in zip(places, fields):
        st.session_state.setdefault(f"{key}_{name}", start if start in choices else choices[0])
        picked.append(place.selectbox(label, choices, format_func=show, key=f"{key}_{name}"))
    return tuple(picked)


def add_item_form(start_open: bool) -> ollama_client.Model | None:
    """Draw the add form. Returns the vision model in use, if there is one."""
    # A new version number gives the form fresh, empty widgets after a successful add,
    # while a failed add keeps what the user typed.
    version = st.session_state.setdefault("add_form_version", 0)
    st.session_state.setdefault(f"add_warmth_{version}", 3)
    # Decided once per session, so the section does not snap shut after the first item.
    expanded = st.session_state.setdefault("add_form_open", start_open)

    with st.expander("Add an item", expanded=expanded):
        model = pick_model(
            "Auto-fill from photo",
            "vision",
            "vision_model",
            otherwise="You can still fill in the details by hand.",
        )
        photo = st.file_uploader(
            "Photo (optional, JPG or PNG)", type=["jpg", "jpeg", "png"], key=f"add_photo_{version}"
        )
        if photo and model:
            autofill_from_photo(photo, model, version)

        with st.form(f"add_item_{version}"):
            name = st.text_input(
                "Name",
                placeholder="For example: Navy rain jacket",
                max_chars=wardrobe.MAX_NAME_LENGTH,
                key=f"add_name_{version}",
            )
            category = st.selectbox(
                "Category",
                wardrobe.CATEGORIES,
                help="Mid layer: sweaters, hoodies, cardigans. Outerwear: jackets and coats.",
                key=f"add_category_{version}",
            )
            warmth = st.select_slider(
                "Warmth",
                options=list(wardrobe.WARMTH_LABELS),
                format_func=lambda rating: f"{rating}: {wardrobe.WARMTH_LABELS[rating]}",
                key=f"add_warmth_{version}",
            )
            water_resistant = st.checkbox("Water resistant", key=f"add_water_{version}")
            suitability = st.text_input(
                "Weather suitability (optional)",
                placeholder="For example: Cool, wet and windy days",
                max_chars=wardrobe.MAX_SUITABILITY_LENGTH,
                key=f"add_suitability_{version}",
            )
            colour, pattern, formality = style_inputs(f"add_{version}", st.columns(3))
            st.caption("Colour, pattern and formality are optional. Outfits are matched on them as well as on the weather.")
            submitted = st.form_submit_button("Add to wardrobe", type="primary")

        if submitted:
            try:
                image = photo.getvalue() if photo else None
                wardrobe.add_item(name, category, warmth, water_resistant, image, suitability, colour, pattern, formality)
            except wardrobe.WardrobeError as error:
                st.error(str(error))
            else:
                st.session_state.add_form_version = version + 1
                st.session_state.pop("tagged_photo", None)
                st.session_state.flash = f'Added "{name.strip()}" to your wardrobe.'
                st.rerun()
    return model


def fill_in_style(items: list[wardrobe.Item], model: ollama_client.Model) -> None:
    """Read each item's saved photo again and store the style details that are still missing.

    Details already set are kept, so anything the user chose by hand is never overwritten.
    """
    complete = 0
    progress = st.progress(0.0)
    for index, item in enumerate(items):
        progress.progress(index / len(items), text=f"Reading {item.name} ({index + 1} of {len(items)}) with {model.name}")
        picture = wardrobe.image_file(item)
        if picture is None:
            continue
        try:
            found = tagger.suggest(picture.read_bytes(), model)
            new = (item.colour or found.colour, item.pattern or found.pattern, item.formality or found.formality)
            wardrobe.set_style(item.id, *new)
        except (tagger.TaggingError, wardrobe.WardrobeError, OSError):
            continue  # this item simply stays as it was
        complete += all(new)
    message = f"Style details are now complete for {complete} of {len(items)} items."
    if complete < len(items):
        message += " Set the rest by hand with the Edit button on each item."
    st.session_state.flash = message
    st.rerun()


def edit_key(item: wardrobe.Item) -> str:
    """Widget key prefix for an item's edit form. The saved details are part of it, so the
    fields start again from the saved values whenever the item changes."""
    return f"edit_{item.id}_{hashlib.sha256(repr(item).encode('utf-8')).hexdigest()[:8]}"


def edit_item_form(item: wardrobe.Item) -> None:
    """Change any detail of an item except its photo."""
    key = edit_key(item)
    with st.form(key, border=False):
        name = st.text_input("Name", value=item.name, max_chars=wardrobe.MAX_NAME_LENGTH, key=f"{key}_name")
        category = st.selectbox(
            "Category",
            wardrobe.CATEGORIES,
            index=wardrobe.CATEGORIES.index(item.category) if item.category in wardrobe.CATEGORIES else 0,
            key=f"{key}_category",
        )
        warmth = st.select_slider(
            "Warmth",
            options=list(wardrobe.WARMTH_LABELS),
            value=item.warmth_rating if item.warmth_rating in wardrobe.WARMTH_LABELS else 3,
            format_func=lambda rating: f"{rating}: {wardrobe.WARMTH_LABELS[rating]}",
            key=f"{key}_warmth",
        )
        water_resistant = st.checkbox("Water resistant", value=item.water_resistant, key=f"{key}_water")
        suitability = st.text_input(
            "Weather suitability (optional)",
            value=item.weather_suitability,
            max_chars=wardrobe.MAX_SUITABILITY_LENGTH,
            key=f"{key}_suitability",
        )
        colour, pattern, formality = style_inputs(key, [st, st, st], item.colour, item.pattern, item.formality)
        submitted = st.form_submit_button("Save changes", type="primary", key=f"{key}_save")

    if submitted:
        try:
            found = wardrobe.update_item(
                item.id, name, category, warmth, water_resistant, suitability, colour, pattern, formality
            )
        except wardrobe.WardrobeError as error:
            st.error(str(error))
        else:
            st.session_state.flash = (
                f'Saved "{name.strip()}".' if found else f'"{item.name}" is no longer in your wardrobe.'
            )
            st.rerun()


def toggle_wash(item_id: int) -> None:
    """Toggle callback: save the In the wash switch of one item."""
    try:
        wardrobe.set_in_wash(item_id, bool(st.session_state[f"wash_{item_id}"]))
    except wardrobe.WardrobeError as error:
        st.session_state.wardrobe_error = str(error)  # the switch snaps back to the saved value


def laundry_done() -> None:
    """Button callback: take everything out of the wash."""
    try:
        count = wardrobe.all_clean()
    except wardrobe.WardrobeError as error:
        st.session_state.wardrobe_error = str(error)
    else:
        st.session_state.flash = f"Marked {count} item{'s' if count != 1 else ''} as clean."


def show_item(item: wardrobe.Item, wear: wardrobe.Wear | None) -> None:
    picture = wardrobe.image_file(item)
    if picture:
        st.image(str(picture), width="stretch")
    colour_wrap(item)
    st.markdown(f"**{item.name}**")
    details = f"{item.category}, {item.warmth_label.lower()} ({item.warmth_rating}/5)"
    st.caption(details + (", water resistant" if item.water_resistant else ""))
    if item.weather_suitability:
        st.caption(f"Suits: {item.weather_suitability}")
    st.caption(f"Style: {item.style_label or 'not set'}")
    if wear:
        times = f"{wear.times} time{'s' if wear.times != 1 else ''}"
        st.caption(f"Worn {times}, last {recommender.worn_ago(wear.last, date.today())}")
    else:
        st.caption("Not worn yet")

    # Always start from the saved value, so the switch matches the database even after
    # "Laundry done" or a failed save.
    st.session_state[f"wash_{item.id}"] = item.in_wash
    st.toggle("In the wash", key=f"wash_{item.id}", on_change=toggle_wash, args=(item.id,))

    with st.popover("Edit", icon=":material/edit:"):
        edit_item_form(item)

    with st.popover("Delete"):
        st.write(f'Delete "{item.name}"? This cannot be undone.')
        if st.button("Yes, delete", key=f"delete_{item.id}", type="primary"):
            try:
                wardrobe.delete_item(item.id)
            except wardrobe.WardrobeError as error:
                st.error(str(error))
            else:
                st.session_state.flash = f'Deleted "{item.name}".'
                st.rerun()


def wardrobe_tab() -> None:
    message = st.session_state.pop("flash", None)
    if message:
        st.success(message)
    problem = st.session_state.pop("wardrobe_error", None)  # set by the wash callbacks
    if problem:
        st.error(problem)

    try:
        items = wardrobe.list_items()
        wears = wardrobe.wear_summary()
    except wardrobe.WardrobeError as error:
        st.error(str(error))
        return

    vision_model = add_item_form(start_open=not items)

    if not items:
        st.info("Your wardrobe is empty. Add your first item above.")
        return

    unstyled = [item for item in items if not item.styled and wardrobe.image_file(item)]
    if vision_model and unstyled:
        count = f"{len(unstyled)} item{'s' if len(unstyled) != 1 else ''}"
        st.caption(f"{count} with a photo still miss a colour, pattern or formality. Outfit matching uses all three.")
        if st.button(f"Fill in style details from photos ({len(unstyled)})"):
            fill_in_style(unstyled, vision_model)

    st.subheader(f"{len(items)} item{'s' if len(items) != 1 else ''}")
    washing = sum(item.in_wash for item in items)
    if washing:
        row = st.container(horizontal=True, vertical_alignment="center")
        row.caption(f"{washing} in the wash, so left out of outfits.")
        row.button("Laundry done", icon=":material/local_laundry_service:", on_click=laundry_done)
    columns = st.columns(GRID_COLUMNS)
    for index, item in enumerate(items):
        with columns[index % GRID_COLUMNS].container(border=True, key=f"item_{item.id}"):
            show_item(item, wears.get(item.id))


def main() -> None:
    st.set_page_config(page_title="Weather Wardrobe", page_icon=":material/checkroom:", layout="centered")
    st.html(STYLESHEET)
    with st.container(key="masthead"):
        st.title("Weather Wardrobe")
        st.caption("The whole day's weather, and what to wear for it from your own wardrobe.")

    place, units, offset, day_choice = sidebar()
    forecast, clothes, trip = st.tabs(
        [":material/partly_cloudy_day: Forecast", ":material/checkroom: Wardrobe", ":material/luggage: Trip"]
    )
    with forecast:
        forecast_tab(place, units, offset, day_choice)
    with clothes:
        wardrobe_tab()
    with trip:
        trip_tab(units, offset)


main()
