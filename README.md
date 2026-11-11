# Weather Wardrobe

A PC app that reads the whole day's weather and tells you what to wear.
All AI runs locally through Ollama, so your wardrobe photos never leave your computer.

Status: Milestone 3 of 5 (weather forecast, plus a wardrobe that fills itself in from photos).
Outfit recommendations come next.

## What you need

- Windows 10 or 11
- Python 3.10 or newer (https://www.python.org/downloads/)
- Ollama (https://ollama.com) with one vision model, for filling in items from photos

No API key or account is needed. Weather comes from Open-Meteo, which is free.

### Getting a vision model

After installing Ollama, run this once in a terminal (about 8 GB download):

```
ollama pull llama3.2-vision
```

Any Ollama model with vision support works. If you have several, pick one in the
Wardrobe tab. Without Ollama the app still works: you fill in item details by hand.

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
- Photos are read by Ollama running on your own PC (address 127.0.0.1). They are never uploaded.
- Streamlit usage statistics are turned off in `.streamlit\config.toml`.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The Streamlit screen |
| `weather.py` | Fetches the forecast and summarises morning, afternoon and evening |
| `wardrobe.py` | Stores clothing items, photos and saved settings in the `data` folder |
| `ollama_client.py` | Talks to the local Ollama server |
| `tagger.py` | Asks a vision model to describe a clothing photo and checks its answer |
| `tests\` | Unit tests (no internet or Ollama needed) |
| `tools\check.cmd` | One command to verify the project |
