"""Weather data from Open-Meteo (free, no API key, no account).

Everything is stored in metric units. The Units class converts for display,
so thresholds and maths only ever deal with one unit system.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime

import requests

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 10
MAX_PLACE_LENGTH = 100
MAX_FORECAST_DAYS = 16  # the furthest ahead Open-Meteo forecasts, today included

HOURLY_FIELDS = (
    "temperature_2m",
    "apparent_temperature",
    "precipitation_probability",
    "precipitation",
    "wind_speed_10m",
    "wind_gusts_10m",
    "weather_code",
)

# Parts of the day people actually dress for (local time, end hour excluded).
PERIODS = {"Morning": (6, 12), "Afternoon": (12, 17), "Evening": (17, 23)}

# Alert thresholds, all metric.
SWING_ALERT_C = 8.0
RAIN_ALERT_PERCENT = 50
RAIN_ALERT_MM = 1.0
WIND_ALERT_KMH = 30.0
GUST_ALERT_KMH = 50.0

# How far "feels like" may be shifted for someone who runs cold (negative) or warm (positive).
MAX_FEEL_OFFSET_C = 5

# WMO weather interpretation codes used by Open-Meteo.
WMO_CODES = {
    0: "Clear sky",
    1: "Mostly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Freezing fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    56: "Freezing drizzle",
    57: "Heavy freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Rain showers",
    82: "Violent rain showers",
    85: "Snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherError(Exception):
    """A problem the user can be told about (bad city, network down, bad data)."""


@dataclass(frozen=True)
class Units:
    """Formats metric values in the unit system the user picked."""

    imperial: bool = False

    def temp_value(self, celsius: float) -> float:
        return celsius * 9 / 5 + 32 if self.imperial else celsius

    def temp(self, celsius: float) -> str:
        return f"{self.temp_value(celsius):.0f}°{'F' if self.imperial else 'C'}"

    def temp_delta(self, celsius: float) -> str:
        delta = celsius * 9 / 5 if self.imperial else celsius
        return f"{delta:.0f}°{'F' if self.imperial else 'C'}"

    def speed(self, kmh: float) -> str:
        return f"{kmh * 0.621371:.0f} mph" if self.imperial else f"{kmh:.0f} km/h"

    def rain(self, mm: float) -> str:
        return f"{mm / 25.4:.2f} in" if self.imperial else f"{mm:.1f} mm"


@dataclass(frozen=True)
class Location:
    name: str
    region: str
    country: str
    latitude: float
    longitude: float

    @property
    def label(self) -> str:
        return ", ".join(part for part in (self.name, self.region, self.country) if part)


@dataclass(frozen=True)
class Period:
    name: str
    start_hour: int
    end_hour: int
    temp_min: float
    temp_max: float
    feels_like: float
    wind_max: float
    gust_max: float
    rain_chance: int
    rain_mm: float
    code: int

    @property
    def condition(self) -> str:
        return WMO_CODES.get(self.code, "Unknown")

    @property
    def hours(self) -> str:
        return f"{self.start_hour:02d}:00 to {self.end_hour:02d}:00"


@dataclass(frozen=True)
class HourPoint:
    hour: int
    temp: float
    feels_like: float


@dataclass(frozen=True)
class DayForecast:
    day: date
    periods: tuple[Period, ...]
    hourly: tuple[HourPoint, ...]
    feel_offset: float = 0.0  # already added to every feels like value, see personalise()

    @property
    def temp_min(self) -> float:
        return min(p.temp_min for p in self.periods)

    @property
    def temp_max(self) -> float:
        return max(p.temp_max for p in self.periods)

    @property
    def swing(self) -> float:
        return self.temp_max - self.temp_min


def _get_json(url: str, params: dict) -> dict:
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except requests.Timeout as exc:
        raise WeatherError("The weather service took too long to answer. Try again.") from exc
    except requests.ConnectionError as exc:
        raise WeatherError("Could not reach the weather service. Check your internet connection.") from exc
    except (requests.RequestException, ValueError) as exc:
        raise WeatherError(f"The weather service returned an error: {exc}") from exc
    if not isinstance(data, dict):
        raise WeatherError("The weather service returned data in an unexpected shape.")
    return data


def geocode(place: str, limit: int = 5) -> list[Location]:
    """Look a place name up and return the best matches (empty list if none)."""
    place = place.strip()
    if not place:
        raise WeatherError("Type a city name first.")
    if len(place) > MAX_PLACE_LENGTH:
        raise WeatherError(f"City names are limited to {MAX_PLACE_LENGTH} characters.")

    data = _get_json(GEOCODE_URL, {"name": place, "count": limit, "language": "en", "format": "json"})
    locations = []
    for row in data.get("results") or []:
        try:
            locations.append(
                Location(
                    name=str(row["name"]),
                    region=str(row.get("admin1") or ""),
                    country=str(row.get("country") or ""),
                    latitude=float(row["latitude"]),
                    longitude=float(row["longitude"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue  # skip a malformed match, keep the good ones
    return locations


def fetch_forecast(latitude: float, longitude: float, days: int = MAX_FORECAST_DAYS) -> dict:
    """Fetch the raw hourly forecast in the location's own time zone, for today and the
    days after it (days in total, up to MAX_FORECAST_DAYS)."""
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise WeatherError("Those coordinates are not on Earth.")
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= MAX_FORECAST_DAYS:
        raise WeatherError(f"The forecast covers 1 to {MAX_FORECAST_DAYS} days.")
    return _get_json(
        FORECAST_URL,
        {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(HOURLY_FIELDS),
            "timezone": "auto",
            "forecast_days": days,
        },
    )


def _hourly_rows(payload: dict) -> list[dict]:
    """Turn Open-Meteo's column arrays into one dict per hour."""
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not hourly.get("time"):
        raise WeatherError("The forecast came back without hourly data.")
    rows = []
    for index, stamp in enumerate(hourly["time"]):
        try:
            row = {"time": datetime.fromisoformat(stamp)}
        except (TypeError, ValueError) as exc:
            raise WeatherError("The forecast contained a timestamp that could not be read.") from exc
        for field in HOURLY_FIELDS:
            values = hourly.get(field) or []
            row[field] = values[index] if index < len(values) else None
        rows.append(row)
    return rows


def available_days(payload: dict) -> list[date]:
    """The dates covered by a forecast, earliest first (today at the location)."""
    return sorted({row["time"].date() for row in _hourly_rows(payload)})


def _values(rows: list[dict], field: str) -> list[float]:
    return [row[field] for row in rows if row[field] is not None]


def _summarise(name: str, start: int, end: int, rows: list[dict]) -> Period | None:
    temps = _values(rows, "temperature_2m")
    if not temps:
        return None
    feels = _values(rows, "apparent_temperature") or temps
    return Period(
        name=name,
        start_hour=start,
        end_hour=end,
        temp_min=min(temps),
        temp_max=max(temps),
        feels_like=sum(feels) / len(feels),
        wind_max=max(_values(rows, "wind_speed_10m"), default=0.0),
        gust_max=max(_values(rows, "wind_gusts_10m"), default=0.0),
        rain_chance=int(max(_values(rows, "precipitation_probability"), default=0)),
        rain_mm=sum(_values(rows, "precipitation")),
        # WMO codes rise with severity, so the highest one is what to dress for.
        code=int(max(_values(rows, "weather_code"), default=0)),
    )


def parse_day(payload: dict, day: date) -> DayForecast:
    """Summarise one day of a raw forecast into morning, afternoon and evening."""
    rows = [row for row in _hourly_rows(payload) if row["time"].date() == day]
    periods = []
    for name, (start, end) in PERIODS.items():
        period = _summarise(name, start, end, [r for r in rows if start <= r["time"].hour < end])
        if period:
            periods.append(period)
    if not periods:
        raise WeatherError(f"No forecast data is available for {day:%A %d %B}.")

    hourly = tuple(
        HourPoint(
            hour=row["time"].hour,
            temp=row["temperature_2m"],
            feels_like=row["apparent_temperature"]
            if row["apparent_temperature"] is not None
            else row["temperature_2m"],
        )
        for row in rows
        if row["temperature_2m"] is not None
    )
    return DayForecast(day=day, periods=tuple(periods), hourly=hourly)


def personalise(forecast: DayForecast, offset_c: float) -> DayForecast:
    """The forecast as it feels to one person: offset_c is added to every feels like value.

    Negative means the person runs cold. Real temperatures, rain and wind are unchanged,
    so the alerts stay the same. Raises WeatherError if the offset is out of range.
    """
    if isinstance(offset_c, bool) or not isinstance(offset_c, (int, float)) or abs(offset_c) > MAX_FEEL_OFFSET_C:
        raise WeatherError(f"The feels like adjustment must be between -{MAX_FEEL_OFFSET_C} and {MAX_FEEL_OFFSET_C}°C.")
    shift = offset_c - forecast.feel_offset  # personalising twice never adds up
    return replace(
        forecast,
        periods=tuple(replace(period, feels_like=period.feels_like + shift) for period in forecast.periods),
        hourly=tuple(replace(point, feels_like=point.feels_like + shift) for point in forecast.hourly),
        feel_offset=float(offset_c),
    )


def build_alerts(forecast: DayForecast, units: Units) -> list[str]:
    """Plain language warnings about changes during the day."""
    alerts = []
    if forecast.swing >= SWING_ALERT_C:
        coldest = min(forecast.periods, key=lambda p: p.temp_min)
        warmest = max(forecast.periods, key=lambda p: p.temp_max)
        alerts.append(
            f"Big temperature swing of {units.temp_delta(forecast.swing)}: "
            f"{units.temp(coldest.temp_min)} in the {coldest.name.lower()}, "
            f"{units.temp(warmest.temp_max)} in the {warmest.name.lower()}. Dress in layers."
        )
    for period in forecast.periods:
        if period.rain_chance >= RAIN_ALERT_PERCENT or period.rain_mm >= RAIN_ALERT_MM:
            alerts.append(
                f"Rain likely in the {period.name.lower()}: {period.rain_chance}% chance, "
                f"about {units.rain(period.rain_mm)}."
            )
        if period.wind_max >= WIND_ALERT_KMH or period.gust_max >= GUST_ALERT_KMH:
            alerts.append(
                f"Windy in the {period.name.lower()}: {units.speed(period.wind_max)} "
                f"with gusts up to {units.speed(period.gust_max)}."
            )
    return alerts
