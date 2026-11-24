"""Unit tests for weather.py. No network: HTTP calls are mocked."""

import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import weather  # noqa: E402

DAY = date(2026, 11, 11)


def make_payload(temp_for_hour, *, rain_hours=(), windy_hours=(), drop_hours=()):
    """Build a 24 hour Open-Meteo style payload for DAY."""
    hours = range(24)
    return {
        "hourly": {
            "time": [f"{DAY.isoformat()}T{h:02d}:00" for h in hours],
            "temperature_2m": [None if h in drop_hours else temp_for_hour(h) for h in hours],
            "apparent_temperature": [None if h in drop_hours else temp_for_hour(h) - 2 for h in hours],
            "precipitation_probability": [80 if h in rain_hours else 5 for h in hours],
            "precipitation": [1.5 if h in rain_hours else 0.0 for h in hours],
            "wind_speed_10m": [35.0 if h in windy_hours else 8.0 for h in hours],
            "wind_gusts_10m": [60.0 if h in windy_hours else 15.0 for h in hours],
            "weather_code": [63 if h in rain_hours else 2 for h in hours],
        }
    }


def swing_temps(hour):
    """Cold morning (4 to 9), warm afternoon (20), mild evening (12)."""
    if hour < 12:
        return 4.0 + max(0, hour - 6)
    return 20.0 if hour < 17 else 12.0


class ParseDayTests(unittest.TestCase):
    def test_three_periods_with_correct_ranges(self):
        forecast = weather.parse_day(make_payload(swing_temps), DAY)
        self.assertEqual([p.name for p in forecast.periods], ["Morning", "Afternoon", "Evening"])
        morning, noon, evening = forecast.periods
        self.assertEqual((morning.temp_min, morning.temp_max), (4.0, 9.0))
        self.assertEqual((noon.temp_min, noon.temp_max), (20.0, 20.0))
        self.assertEqual(evening.temp_max, 12.0)
        self.assertEqual(noon.feels_like, 18.0)
        self.assertEqual(morning.hours, "06:00 to 12:00")
        self.assertEqual((forecast.temp_min, forecast.temp_max, forecast.swing), (4.0, 20.0, 16.0))
        self.assertEqual(len(forecast.hourly), 24)

    def test_rain_and_wind_land_in_the_right_period(self):
        payload = make_payload(lambda h: 15.0, rain_hours=(18, 19), windy_hours=(13,))
        morning, noon, evening = weather.parse_day(payload, DAY).periods
        self.assertEqual((morning.rain_chance, morning.rain_mm), (5, 0.0))
        self.assertEqual((evening.rain_chance, evening.rain_mm), (80, 3.0))
        self.assertEqual(evening.condition, "Rain")
        self.assertEqual((noon.wind_max, noon.gust_max), (35.0, 60.0))
        self.assertEqual(morning.condition, "Partly cloudy")

    def test_missing_hours_are_skipped_not_fatal(self):
        payload = make_payload(lambda h: 10.0, drop_hours=range(6, 12))
        forecast = weather.parse_day(payload, DAY)
        self.assertEqual([p.name for p in forecast.periods], ["Afternoon", "Evening"])
        self.assertEqual(len(forecast.hourly), 18)

    def test_day_not_in_payload_raises(self):
        with self.assertRaises(weather.WeatherError):
            weather.parse_day(make_payload(lambda h: 10.0), date(2030, 1, 1))

    def test_payload_without_hourly_raises(self):
        with self.assertRaises(weather.WeatherError):
            weather.parse_day({"error": True}, DAY)

    def test_available_days(self):
        self.assertEqual(weather.available_days(make_payload(lambda h: 10.0)), [DAY])


class AlertTests(unittest.TestCase):
    def test_swing_rain_and_wind_alerts(self):
        payload = make_payload(swing_temps, rain_hours=(18,), windy_hours=(13,))
        alerts = weather.build_alerts(weather.parse_day(payload, DAY), weather.Units())
        self.assertEqual(len(alerts), 3)
        self.assertIn("swing of 16°C", alerts[0])
        self.assertIn("4°C in the morning", alerts[0])
        self.assertIn("20°C in the afternoon", alerts[0])
        self.assertTrue(any("Windy in the afternoon" in a and "35 km/h" in a for a in alerts))
        self.assertTrue(any("Rain likely in the evening" in a and "80%" in a for a in alerts))

    def test_calm_day_has_no_alerts(self):
        forecast = weather.parse_day(make_payload(lambda h: 15.0), DAY)
        self.assertEqual(weather.build_alerts(forecast, weather.Units()), [])

    def test_imperial_formatting(self):
        units = weather.Units(imperial=True)
        self.assertEqual(units.temp(0), "32°F")
        self.assertEqual(units.temp_delta(10), "18°F")
        self.assertEqual(units.speed(100), "62 mph")
        self.assertEqual(units.rain(25.4), "1.00 in")


class NetworkTests(unittest.TestCase):
    def fake_response(self, data):
        response = mock.Mock()
        response.json.return_value = data
        response.raise_for_status.return_value = None
        return response

    def test_geocode_parses_matches_and_skips_bad_rows(self):
        data = {
            "results": [
                {"name": "Paris", "admin1": "Ile-de-France", "country": "France", "latitude": 48.85, "longitude": 2.35},
                {"name": "Broken"},
                {"name": "Paris", "admin1": "Texas", "country": "United States", "latitude": 33.66, "longitude": -95.55},
            ]
        }
        with mock.patch("weather.requests.get", return_value=self.fake_response(data)) as get:
            matches = weather.geocode("  Paris ")
        self.assertEqual([m.label for m in matches], ["Paris, Ile-de-France, France", "Paris, Texas, United States"])
        self.assertEqual(get.call_args.kwargs["params"]["name"], "Paris")
        self.assertEqual(get.call_args.kwargs["timeout"], weather.TIMEOUT_SECONDS)

    def test_geocode_no_results_returns_empty(self):
        with mock.patch("weather.requests.get", return_value=self.fake_response({"generationtime_ms": 1})):
            self.assertEqual(weather.geocode("Zzzzqqq"), [])

    def test_geocode_rejects_empty_and_oversized_input_without_calling_out(self):
        with mock.patch("weather.requests.get") as get:
            for bad in ("", "   ", "x" * 101):
                with self.assertRaises(weather.WeatherError):
                    weather.geocode(bad)
        get.assert_not_called()

    def test_network_failures_become_weather_errors(self):
        for failure in (requests.ConnectionError("down"), requests.Timeout("slow"), requests.HTTPError("500")):
            with mock.patch("weather.requests.get", side_effect=failure):
                with self.assertRaises(weather.WeatherError):
                    weather.fetch_forecast(48.85, 2.35)

    def test_fetch_forecast_asks_for_sixteen_days_by_default(self):
        with mock.patch("weather.requests.get", return_value=self.fake_response({"hourly": {}})) as get:
            weather.fetch_forecast(48.85, 2.35)
        self.assertEqual(get.call_args.kwargs["params"]["forecast_days"], 16)

    def test_fetch_forecast_rejects_a_day_count_open_meteo_does_not_offer(self):
        with mock.patch("weather.requests.get") as get:
            for bad in (0, 17, 2.0, True, "16"):
                with self.subTest(days=bad):
                    with self.assertRaises(weather.WeatherError):
                        weather.fetch_forecast(48.85, 2.35, bad)
        get.assert_not_called()

    def test_fetch_forecast_rejects_bad_coordinates(self):
        with mock.patch("weather.requests.get") as get:
            with self.assertRaises(weather.WeatherError):
                weather.fetch_forecast(123.0, 2.35)
        get.assert_not_called()


class PersonaliseTests(unittest.TestCase):
    def setUp(self):
        self.forecast = weather.parse_day(make_payload(swing_temps, rain_hours=range(17, 23)), DAY)

    def test_feels_like_is_shifted_and_nothing_else(self):
        cold = weather.personalise(self.forecast, -3)
        self.assertEqual(cold.feel_offset, -3.0)
        for before, after in zip(self.forecast.periods, cold.periods):
            self.assertAlmostEqual(after.feels_like, before.feels_like - 3)
            self.assertEqual((after.temp_min, after.temp_max, after.rain_chance), (before.temp_min, before.temp_max, before.rain_chance))
        for before, after in zip(self.forecast.hourly, cold.hourly):
            self.assertAlmostEqual(after.feels_like, before.feels_like - 3)
            self.assertEqual(after.temp, before.temp)

    def test_alerts_stay_the_same(self):
        units = weather.Units()
        self.assertEqual(weather.build_alerts(weather.personalise(self.forecast, 4), units), weather.build_alerts(self.forecast, units))

    def test_personalising_again_replaces_the_shift_instead_of_adding_to_it(self):
        twice = weather.personalise(weather.personalise(self.forecast, -2), 1)
        self.assertEqual(twice.feel_offset, 1.0)
        self.assertAlmostEqual(twice.periods[0].feels_like, self.forecast.periods[0].feels_like + 1)
        back = weather.personalise(twice, 0)
        self.assertEqual(back.feel_offset, 0.0)
        for before, after in zip(self.forecast.periods, back.periods):
            self.assertAlmostEqual(after.feels_like, before.feels_like)

    def test_offset_out_of_range_is_rejected(self):
        for bad in (6, -5.5, True, "2", None):
            with self.subTest(bad=bad):
                with self.assertRaises(weather.WeatherError):
                    weather.personalise(self.forecast, bad)


if __name__ == "__main__":
    unittest.main()
