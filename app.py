"""Weather Wardrobe: Streamlit UI.

Run with:  streamlit run app.py
"""

import streamlit as st

import ollama_client
import tagger
import wardrobe
import weather

METRIC_LABEL = "Metric (°C, km/h)"
IMPERIAL_LABEL = "Imperial (°F, mph)"
GRID_COLUMNS = 3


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
        "saved", {key: recall(key) for key in ("city", "imperial", "location", "vision_model")}
    )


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


def show_forecast(location: weather.Location, forecast: weather.DayForecast, units: weather.Units) -> None:
    st.subheader(location.label)
    st.caption(f"{forecast.day:%A %d %B %Y}, 06:00 to 23:00 local time")

    low, high, swing = st.columns(3)
    low.metric("Low", units.temp(forecast.temp_min))
    high.metric("High", units.temp(forecast.temp_max))
    swing.metric("Swing", units.temp_delta(forecast.swing))

    alerts = weather.build_alerts(forecast, units)
    for alert in alerts:
        st.warning(alert)
    if not alerts:
        st.success("Steady weather all day. No big changes to plan around.")

    for column, period in zip(st.columns(len(forecast.periods)), forecast.periods):
        with column, st.container(border=True):
            st.markdown(f"**{period.name}**")
            st.caption(period.hours)
            st.metric("Feels like", units.temp(period.feels_like))
            st.write(period.condition)
            st.write(f"Temp: {units.temp(period.temp_min)} to {units.temp(period.temp_max)}")
            st.write(f"Wind: {units.speed(period.wind_max)}, gusts {units.speed(period.gust_max)}")
            st.write(f"Rain: {period.rain_chance}% chance, {units.rain(period.rain_mm)}")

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


def forecast_tab() -> None:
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
        day_choice = st.radio("Day", ["Today", "Tomorrow"], horizontal=True)

    if not place:
        st.info("Enter a city in the sidebar to see the forecast.")
        return

    try:
        with st.spinner("Fetching the forecast..."):
            matches = find_locations(place)
            if not matches:
                st.warning(f'No place found called "{place}". Check the spelling or try a bigger city nearby.')
                return
            location = matches[0]
            if len(matches) > 1:
                saved_index = next((i for i, match in enumerate(matches) if match.label == saved["location"]), 0)
                location = st.sidebar.selectbox(
                    "Which one?", matches, index=saved_index, format_func=lambda match: match.label
                )
            remember("city", place)
            remember("location", location.label)

            payload = load_forecast(location.latitude, location.longitude)
            days = weather.available_days(payload)
            day = days[1] if day_choice == "Tomorrow" and len(days) > 1 else days[0]
            forecast = weather.parse_day(payload, day)
    except weather.WeatherError as error:
        st.error(str(error))
        return

    show_forecast(location, forecast, units)


def pick_vision_model() -> ollama_client.Model | None:
    """Say which local model reads photos (or why auto-fill is off) and return it."""
    by_hand = "You can still fill in the details by hand."
    try:
        models = [model for model in installed_models() if model.vision]
    except ollama_client.OllamaError as error:
        st.caption(f"Auto-fill from photo is off: {error} {by_hand}")
        return None
    if not models:
        st.caption(
            "Auto-fill from photo is off: Ollama has no vision model installed. "
            f"Run `ollama pull llama3.2-vision` in a terminal to get one. {by_hand}"
        )
        return None
    if len(models) == 1:
        st.caption(f"Photos are read on this PC by {models[0].name}.")
        return models[0]

    names = [model.name for model in models]
    saved_name = saved_preferences()["vision_model"]
    choice = st.selectbox(
        "Vision model for auto-fill",
        names,
        index=names.index(saved_name) if saved_name in names else 0,
        help="Runs on this PC through Ollama. Smaller models answer faster.",
    )
    remember("vision_model", choice)
    return models[names.index(choice)]


def autofill_from_photo(photo, model: ollama_client.Model, version: int) -> None:
    """Run the vision model once per uploaded photo and put its answer into the form fields.

    Must be called before the form is drawn: Streamlit only accepts new field values
    for widgets that have not been created yet in the current run.
    """
    if st.session_state.get("tagged_photo") != photo.file_id:
        waiting = f"Reading the photo with {model.name}. The first photo can take a minute while the model loads."
        with st.spinner(waiting):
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


def add_item_form(start_open: bool) -> None:
    # A new version number gives the form fresh, empty widgets after a successful add,
    # while a failed add keeps what the user typed.
    version = st.session_state.setdefault("add_form_version", 0)
    st.session_state.setdefault(f"add_warmth_{version}", 3)
    # Decided once per session, so the section does not snap shut after the first item.
    expanded = st.session_state.setdefault("add_form_open", start_open)

    with st.expander("Add an item", expanded=expanded):
        model = pick_vision_model()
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
            submitted = st.form_submit_button("Add to wardrobe", type="primary")

        if submitted:
            try:
                wardrobe.add_item(
                    name, category, warmth, water_resistant, photo.getvalue() if photo else None, suitability
                )
            except wardrobe.WardrobeError as error:
                st.error(str(error))
            else:
                st.session_state.add_form_version = version + 1
                st.session_state.pop("tagged_photo", None)
                st.session_state.flash = f'Added "{name.strip()}" to your wardrobe.'
                st.rerun()


def show_item(item: wardrobe.Item) -> None:
    picture = wardrobe.image_file(item)
    if picture:
        st.image(str(picture), width="stretch")
    st.markdown(f"**{item.name}**")
    details = f"{item.category}, {item.warmth_label.lower()} ({item.warmth_rating}/5)"
    st.caption(details + (", water resistant" if item.water_resistant else ""))
    if item.weather_suitability:
        st.caption(f"Suits: {item.weather_suitability}")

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

    try:
        items = wardrobe.list_items()
    except wardrobe.WardrobeError as error:
        st.error(str(error))
        return

    add_item_form(start_open=not items)

    if not items:
        st.info("Your wardrobe is empty. Add your first item above.")
        return

    st.subheader(f"{len(items)} item{'s' if len(items) != 1 else ''}")
    columns = st.columns(GRID_COLUMNS)
    for index, item in enumerate(items):
        with columns[index % GRID_COLUMNS].container(border=True):
            show_item(item)


def main() -> None:
    st.set_page_config(page_title="Weather Wardrobe", layout="centered")
    st.title("Weather Wardrobe")
    st.caption("The whole day's weather, split into the parts of the day you dress for.")

    forecast, clothes = st.tabs(["Forecast", "Wardrobe"])
    with forecast:
        forecast_tab()
    with clothes:
        wardrobe_tab()


main()
