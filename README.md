# Weather Wardrobe

A PC app that reads the whole day's weather and tells you what to wear.
All AI runs locally through Ollama, so your wardrobe photos never leave your computer.

Status: Milestone 2 of 5 (weather forecast, plus a wardrobe you fill in by hand).
The AI features come next.

## What you need

- Windows 10 or 11
- Python 3.10 or newer (https://www.python.org/downloads/)
- Ollama (https://ollama.com), needed from Milestone 3 onwards

No API key or account is needed. Weather comes from Open-Meteo, which is free.

## Setup (once)

Open a terminal in this folder and run:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```
.venv\Scripts\python -m streamlit run app.py
```

Your browser opens at http://localhost:8501. The first time, Streamlit may ask for an
email address in the terminal: just press Enter to skip it.

## Check

```
tools\check.cmd
```

Compiles the sources and runs the unit tests (no internet needed).

## Your data

Your wardrobe is stored in the `data` folder next to the app:

- `data\wardrobe.db` is a SQLite database with your clothing items and saved city.
- `data\images` holds the photos you add (JPG or PNG, up to 10 MB each).

To back up or move your wardrobe, copy the `data` folder. To start over, delete it.

## Privacy

- The only thing sent over the internet is the city name you type and its coordinates,
  to Open-Meteo, to get the forecast.
- Your wardrobe and photos stay in the `data` folder on your PC.
- Streamlit usage statistics are turned off in `.streamlit\config.toml`.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The Streamlit screen |
| `weather.py` | Fetches the forecast and summarises morning, afternoon and evening |
| `wardrobe.py` | Stores clothing items, photos and saved settings in the `data` folder |
| `tests\` | Unit tests for the weather and wardrobe logic |
| `tools\check.cmd` | One command to verify the project |
