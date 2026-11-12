# Weather Wardrobe

A PC app that reads the whole day's weather and tells you what to wear.
All AI runs locally through Ollama, so your wardrobe photos never leave your computer.

- See the day split into morning, afternoon and evening, with warnings about big
  temperature swings, rain and wind.
- Build a wardrobe from photos. A local vision model fills in the details for you.
- Get a layered outfit from your own clothes, with a plan for each part of the day.
- No clothes added yet, or nothing suitable? You still get general advice
  ("Any light waterproof jacket").

## What you need

- Windows 10 or 11
- Python 3.10 or newer (https://www.python.org/downloads/). Tick "Add python.exe to PATH"
  in the installer.
- Ollama (https://ollama.com) with at least one model

No API key or account is needed. Weather comes from Open-Meteo, which is free.

### Getting a model

After installing Ollama, run this once in a terminal (about 8 GB download):

```
ollama pull llama3.2-vision
```

That one model can both read clothing photos and recommend outfits. Any Ollama model
works for recommendations, and any model with vision support works for photos. If you
have several, pick which to use in the app.

## Start the app

Double-click `run.cmd`.

The first start sets up what the app needs (a minute or two, needs internet). After that
your browser opens at http://localhost:8501. Keep the black window open while you use the
app, and close it to stop the app.

## How to use it

1. Type your city in the sidebar to see the day's weather.
2. In the Wardrobe tab, add your clothes. Upload a photo and the details fill themselves
   in. Check them, then click "Add to wardrobe".
3. Back on the Forecast tab, click "Recommend an outfit".

The app remembers your city, your settings and the day's recommendation.

## If something is not working

| What you see | What to do |
| --- | --- |
| "Ollama is not running" | Start the Ollama app, then click "Check again". |
| "Ollama has no ... model installed" | Run the `ollama pull` command shown, then click "Check again". |
| "Could not reach the weather service" | Check your internet connection, then click "Try again". |
| The first photo or outfit is slow | Normal. Ollama is loading the model. Later ones are faster. |
| Odd outfit advice | Pick a larger model in the app. Small models make more mistakes. |
| `run.cmd` says it could not set up Python | Install Python 3.10 or newer and run it again. |

Without Ollama the forecast and wardrobe still work. You fill in item details by hand,
and outfit recommendations are unavailable until Ollama is running.

## Your data

Your wardrobe is stored in the `data` folder next to the app:

- `data\wardrobe.db` is a SQLite database with your clothing items and saved settings.
- `data\images` holds the photos you add (JPG or PNG, up to 10 MB each).

To back up or move your wardrobe, copy the `data` folder. To start over, delete it.

## Privacy

- The only thing sent over the internet is the city name you type and its coordinates,
  to Open-Meteo, to get the forecast.
- Your wardrobe and photos stay in the `data` folder on your PC.
- Photos are read by Ollama running on your own PC (address 127.0.0.1). They are never uploaded.
- Recommendations are also made by Ollama on your PC, from the forecast and your wardrobe list.
- Streamlit usage statistics are turned off in `.streamlit\config.toml`.

## For developers

Run the checks (compiles the sources and runs all tests, no internet or Ollama needed):

```
tools\check.cmd
```

Start the app without the launcher:

```
.venv\Scripts\python -m streamlit run app.py
```

| File | Purpose |
| --- | --- |
| `run.cmd` | One-click launcher that also does the first-time setup |
| `app.py` | The Streamlit screen |
| `weather.py` | Fetches the forecast and summarises morning, afternoon and evening |
| `wardrobe.py` | Stores clothing items, photos and saved settings in the `data` folder |
| `ollama_client.py` | Talks to the local Ollama server |
| `tagger.py` | Asks a vision model to describe a clothing photo and checks its answer |
| `recommender.py` | Asks a text model for a layered outfit and checks it against the wardrobe |
| `tests\` | Unit tests, plus app-level tests that run the real screen with fake services |
| `tools\check.cmd` | One command to verify the project |
