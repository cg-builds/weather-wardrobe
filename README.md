# Weather Wardrobe

**See it and try the demo:** [cg-builds.com/tools/weather-wardrobe](https://cg-builds.com/tools/weather-wardrobe/)

A PC app that reads the whole day's weather and tells you what to wear.
All AI runs locally through Ollama, so your wardrobe photos never leave your computer.

- See the day split into morning, afternoon and evening, with warnings about big
  temperature swings, rain and wind.
- Build a wardrobe from photos. A local vision model fills in the details for you.
- Get a layered outfit from your own clothes, with a plan for each part of the day.
- Outfits are matched on looks too. Each item has a colour, a pattern and a formality,
  and fixed style rules swap out pieces that clash for ones that do the same job.
- Say what the day is for (work, casual, gym or going out) and pieces too casual or
  too dressy for it are swapped out.
- Tell it if you run cold or warm. Outfits are picked for how the weather feels to you,
  and a quick "too cold / just right / too warm" after wearing one tunes it over time.
- Fix any detail of an item later with its Edit button.
- Flip "In the wash" on dirty clothes and they are left out until you click "Laundry done".
- The app logs what you wore, shows how often and how recently you wore each item,
  and avoids picking the same top or bottom again straight away.
- Going away? Pick a city and dates up to 16 days ahead, and the Trip tab builds one
  packing list from your wardrobe that covers every day, wearing pieces again sensibly.
- No clothes added yet, or nothing suitable? You still get general advice
  ("Any light waterproof jacket").

## Demo

<a href="docs/media/weather-wardrobe-reel.mp4"><img src="docs/media/weather-wardrobe-reel-cover.png" width="270" alt="Weather Wardrobe 30-second reel"></a>

**30-second reel:** [docs/media/weather-wardrobe-reel.mp4](docs/media/weather-wardrobe-reel.mp4) (1080x1920, captions, no sound). The cursor, zoom and captions are added over the screenshots in `docs/img`.

[![Weather Wardrobe explainer: a forecast with a big temperature swing, a photo read by the vision model, a layered outfit and a trip packing list](docs/media/weather-wardrobe-explainer-60s-preview.webp)](docs/media/weather-wardrobe-explainer-60s.mp4)

**One-minute explainer:** [docs/media/weather-wardrobe-explainer-60s.mp4](docs/media/weather-wardrobe-explainer-60s.mp4) (1920x1080, no sound, with captions). The waits for the model are shortened, and the video says so where it happens.

Recorded with sample clothing photos from Unsplash, live Open-Meteo forecasts for Denver and Seattle, and real answers from `mistral-small3.2:24b` running in Ollama.

| | |
| --- | --- |
| ![Forecast for the day with an hour by hour strip and a warning about a 30°F swing](docs/img/forecast.png) | ![Layered outfit with a plan for the morning, afternoon and evening](docs/img/outfit.png) |
| ![Add an item: the vision model filled in the name, category, warmth and style from a photo](docs/img/add-item.png) | ![Wardrobe with photos, style details and wear history](docs/img/wardrobe.png) |
| ![Morning, afternoon and evening, each with feels like temperature, wind and rain](docs/img/day.png) | ![Trip packing list for Seattle, with how many days each piece is worn](docs/img/trip.png) |

## What you need

- Windows 10 or 11
- Python 3.10 or newer (https://www.python.org/downloads/). Tick "Add python.exe to PATH"
  in the installer.
- Ollama (https://ollama.com) with at least one model

No API key or account is needed. Weather comes from Open-Meteo, which is free.

### Getting a model

You do not need a terminal. When no model is installed, the app shows a "Download" button
where the feature would be, with a progress bar while it downloads:

- "Download llama3.2-vision" (about 8 GB) in the Wardrobe tab. This one model can both read
  clothing photos and recommend outfits, so it is the only download you need.
- "Download llama3.2" (about 2 GB) on the Forecast tab, if you only want outfit advice.

Keep the page open until the download finishes. If it stops (or you click something else),
click the button again and it carries on where it left off.

Any Ollama model works for recommendations, and any model with vision support works for
photos. If you have several, pick which to use in the app. If you prefer the terminal,
`ollama pull llama3.2-vision` does the same as the button.

## Start the app

Double-click `run.cmd`.

The first start sets up what the app needs (a minute or two, needs internet). After that
your browser opens at http://localhost:8501. Keep the black window open while you use the
app, and close it to stop the app.

## How to use it

1. Type your city in the sidebar to see the day's weather.
2. In the Wardrobe tab, add your clothes. Upload a photo and the details fill themselves
   in. Check them, then click "Add to wardrobe".
3. Back on the Forecast tab, pick what today is for, then click "Recommend an outfit".
4. After wearing it, say whether it felt too cold, just right or too warm. Any answer logs
   the outfit's pieces as worn today. Too cold or too warm also moves the "How the weather
   feels to you" slider in the sidebar by one degree. You can set that slider yourself too.
   This question only appears for today's outfit, not tomorrow's.
5. In the Wardrobe tab, switch on "In the wash" for dirty clothes. Click "Laundry done"
   when they are clean again.

6. Going on a trip? Open the Trip tab, type where you are going and pick the first and last
   day. Tick pieces off as they go in the bag.

The app remembers your city, your trip city, your settings, how you feel the weather and
the day's recommendation.

## How the trip packing list works

The Trip tab uses fixed rules in `packing.py`, not the AI model, so it is instant and works
without Ollama. Each day is dressed for how it feels to you (the sidebar setting counts):

- A top, a bottom (or a dress if you have no tops or no bottoms) and shoes every day.
- A mid layer when the coldest part of the day feels below 15°C, a coat below 10°C or in
  rain or wind, and a warm hat or gloves below 3°C. Rain picks a waterproof jacket, or an
  umbrella if your coat is not waterproof.
- Pieces are worn again the way people do when travelling: shoes, coats and accessories all
  trip, bottoms up to 3 days, mid layers up to 4, tops twice with a day off in between.
  Something already in the bag is reused before another piece is packed.
- If the trip is longer than your clothes cover, the list says so and suggests a wash.
- The occasion and the colour rules from `style.py` still apply.
- Clothes in the wash are included, with a reminder to wash them before you go.

The temperatures and the re-wear limits are tables at the top of `packing.py`.

## What the occasions mean

| Occasion | Formality it asks for |
| --- | --- |
| Anything | No preference, only the look and the weather count |
| Casual | Casual to smart casual |
| Work | Smart casual to business |
| Gym | Sporty to casual |
| Going out | Smart casual to business |

Outerwear and accessories are not judged on the occasion, so a sporty rain shell over
work clothes is fine. The ranges are in the `OCCASIONS` table at the top of `style.py`.

## How outfits are matched on looks

The model picks clothes for the weather. Fixed rules in `style.py` then check how the
pieces look together and swap a piece only for one that does the same job: same
category, same rain protection, warmth within one step.

- Neutrals (black, white, grey, navy, beige, brown, denim) go with anything.
- At most two other colours in one outfit.
- Two strong colours must be neighbours or opposites on the colour wheel. Blue, olive
  and burgundy are easygoing and never clash.
- Only one patterned piece.
- Formality within one step. Outerwear is exempt, and accessories are not judged at all.

A swapped piece says which item it replaced. If nothing in the wardrobe can fix a
problem, the outfit is kept and a style note points it out. These are rules of thumb,
not laws of taste, and the tables at the top of `style.py` are easy to adjust.

Items added before this feature have no style details yet. In the Wardrobe tab, click
"Fill in style details from photos" to have the vision model read the saved photos, or
use the Edit button on an item to set them by hand. Until then, a colour word in the
item's name ("Navy rain jacket") is used as its colour.

## If something is not working

| What you see | What to do |
| --- | --- |
| "Ollama is not running" | Start the Ollama app, then click "Check again". |
| "... needs a ... model, and none is installed yet" | Click the "Download" button next to it and wait for the bar to finish. |
| "The download ... stopped" | Check your internet connection, then click "Download" again. It carries on where it left off. |
| "Could not reach the weather service" | Check your internet connection, then click "Try again". |
| The first photo or outfit is slow | Normal. Ollama is loading the model. Later ones are faster. |
| Odd outfit advice | Pick a larger model in the app. Small models make more mistakes. |
| `run.cmd` says it could not set up Python | Install Python 3.10 or newer and run it again. |

Without Ollama the forecast and wardrobe still work. You fill in item details by hand,
and outfit recommendations are unavailable until Ollama is running.

## Your data

Your wardrobe is stored in the `data` folder next to the app:

- `data\wardrobe.db` is a SQLite database with your clothing items, what you wore on
  which day, and saved settings.
- `data\images` holds the photos you add (JPG or PNG, up to 10 MB each).

To back up or move your wardrobe, copy the `data` folder. To start over, delete it.

## Privacy

- The only things sent over the internet are the city names you type (home and trip) and
  their coordinates, to Open-Meteo, to get the forecast.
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
| `tagger.py` | Asks a vision model to describe a clothing photo, including its style, and checks its answer |
| `recommender.py` | Asks a text model for a layered outfit and checks it against the wardrobe |
| `style.py` | Fixed rules for colour, pattern and formality, and the swaps that fix a clash |
| `packing.py` | Fixed rules that turn a trip's forecast and the wardrobe into one packing list |
| `tests\` | Unit tests, plus app-level tests that run the real screen with fake services |
| `tools\check.cmd` | One command to verify the project |
