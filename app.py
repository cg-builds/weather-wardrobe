"""Weather Wardrobe: Streamlit UI.

Run with:  streamlit run app.py
"""

import streamlit as st

import weather

METRIC_LABEL = "Metric (°C, km/h)"
IMPERIAL_LABEL = "Imperial (°F, mph)"


@st.cache_data(ttl=3600, show_spinner=False)
def find_locations(place: str) -> list[weather.Location]:
    return weather.geocode(place)


@st.cache_data(ttl=900, show_spinner=False)
def load_forecast(latitude: float, longitude: float) -> dict:
    return weather.fetch_forecast(latitude, longitude)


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


def main() -> None:
    st.set_page_config(page_title="Weather Wardrobe", layout="centered")
    st.title("Weather Wardrobe")
    st.caption("The whole day's weather, split into the parts of the day you dress for.")

    with st.sidebar:
        place = st.text_input("City", placeholder="For example: Chicago", max_chars=weather.MAX_PLACE_LENGTH)
        units = weather.Units(imperial=st.radio("Units", [METRIC_LABEL, IMPERIAL_LABEL]) == IMPERIAL_LABEL)
        day_choice = st.radio("Day", ["Today", "Tomorrow"], horizontal=True)

    if not place.strip():
        st.info("Enter a city in the sidebar to see the forecast.")
        return

    try:
        with st.spinner("Fetching the forecast..."):
            matches = find_locations(place.strip())
            if not matches:
                st.warning(f'No place found called "{place.strip()}". Check the spelling or try a bigger city nearby.')
                return
            location = matches[0]
            if len(matches) > 1:
                location = st.sidebar.selectbox("Which one?", matches, format_func=lambda match: match.label)

            payload = load_forecast(location.latitude, location.longitude)
            days = weather.available_days(payload)
            day = days[1] if day_choice == "Tomorrow" and len(days) > 1 else days[0]
            forecast = weather.parse_day(payload, day)
    except weather.WeatherError as error:
        st.error(str(error))
        return

    show_forecast(location, forecast, units)


main()
