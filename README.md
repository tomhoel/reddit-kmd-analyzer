# Reddit KMD Analyzer

A tool for analysing hate speech, toxicity, and sentiment in Norwegian Reddit communities (`/r/norge`, `/r/norway`) using Google Gemini as the LLM backend.

Built for **KMD (Kommunal- og moderniseringsdepartementet)** research purposes — tracking how public figures and political topics are discussed online.

---

## Features

- 🔍 **Keyword search** across harvested Reddit data
- 🤖 **Gemini-powered analysis** — hate speech detection, sentiment, entity extraction
- 📦 **Batch processing** — 20 comments per API call for efficiency
- 💾 **Analysis cache** — results stored in SQLite, never re-analysed
- 📚 **Historical backfill** via PullPush (Pushshift) — years of data
- 📡 **Live harvest** via Reddit JSON API — no auth required
- 🔒 **GDPR-safe** — author names are hashed with a salt

---

## Setup

### 1. Clone the repo

```zsh
git clone https://github.com/YOUR_USERNAME/reddit-kmd-analyzer.git
cd reddit-kmd-analyzer
```

### 2. Create a virtual environment

```zsh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Add your API key

Get a free Gemini API key at [aistudio.google.com](https://aistudio.google.com/app/apikey), then:

```zsh
cp .env.example .env
# Edit .env and paste your key
```

`.env` contents:
```
GEMINI_API_KEY=your_key_here
```

### 4. Load environment

```zsh
export $(grep -v '^#' .env | xargs)
```

---

## Usage

### `harvest` — Collect recent posts & comments (last 30 days)

```zsh
# Harvest both subreddits (default)
python main.py harvest

# Custom time window
python main.py harvest --days 30

# Single subreddit
python main.py harvest --subreddits norge
```

---

### `backfill` — Fetch historical data via Pushshift

Always run this before searching a topic you haven't fetched before.

```zsh
# Last 2 years, keyword filter
python main.py backfill --subreddits norge,norway --years 2 --keyword "jonas gahr støre"

# Last 5 years
python main.py backfill --subreddits norge,norway --years 5 --keyword "erna solberg"

# Last 1 year, single subreddit
python main.py backfill --subreddits norge --years 1 --keyword "mette marit"

# Topic-based
python main.py backfill --subreddits norge,norway --years 2 --keyword "innvandring"
```

---

### `search` — Analyse a topic with Gemini

Runs on data already in the DB. Backfill first for historical topics.

```zsh
# Basic search (all time, all subreddits)
python main.py search "jonas gahr støre"

# Filter by subreddit
python main.py search "erna solberg" --subreddit norge
python main.py search "erna solberg" --subreddit norway

# Filter by time window
python main.py search "mette marit" --days 365      # last 12 months
python main.py search "oslo" --days 7               # last week

# Combine filters
python main.py search "innvandring" --subreddit norge --days 180

# Export full results to JSON
python main.py search "erna solberg" --subreddit norge --output results/erna_norge.json
```

---

### `stats` — Database summary

```zsh
python main.py stats
```

---

### `monitor` — Continuous harvest + alert loop

```zsh
python main.py monitor
python main.py monitor --interval 3600   # check every hour
```

---

## Typical workflow for a new topic

```zsh
# 1. Activate environment
source venv/bin/activate && export $(grep -v '^#' .env | xargs)

# 2. Backfill historical data
python main.py backfill --subreddits norge,norway --years 3 --keyword "sylvi listhaug"

# 3. Search + analyse (both subreddits in parallel)
python main.py search "sylvi listhaug" --subreddit norge &
python main.py search "sylvi listhaug" --subreddit norway &
wait

# 4. Re-run is instant (results are cached)
python main.py search "sylvi listhaug" --days 365
```

---

## Configuration (`config.yaml`)

| Setting | Default | Notes |
|---|---|---|
| `llm.provider` | `gemini` | LLM backend |
| `gemini.model` | `gemini-2.0-flash` | Fast & cheap |
| `gemini.batch_size` | `20` | Comments per API call |
| `gemini.max_tokens` | `4096` | Increase if JSON truncates |
| `scraping.subreddits` | `[norge, norway]` | Default harvest targets |
| `storage.db_path` | `data/reddit_kmd.db` | SQLite database |

---

## Project structure

```
reddit_kmd_analyzer/
├── main.py                  # CLI entry point
├── config.yaml              # All configuration
├── requirements.txt
├── .env.example             # API key template
├── analyzer/
│   ├── gemini_client.py     # Gemini LLM client
│   ├── hate_detector.py     # Hate speech detection
│   ├── sentiment.py         # Sentiment analysis
│   ├── scorer.py            # Risk scoring
│   └── llm_client.py        # LLM factory
├── scraper/
│   ├── reddit_client.py     # Live Reddit scraper
│   ├── pushshift_client.py  # Historical data (PullPush)
│   └── storage.py           # SQLite storage
├── search/
│   └── topic_search.py      # Search + analysis pipeline
├── models/
│   └── schemas.py           # Data models
└── utils/
    ├── rate_limiter.py      # Polite scraping
    └── headers.py           # User-agent rotation
```

---

## Risk score interpretation

| Score | Level | Meaning |
|---|---|---|
| 0–25 | 🟢 LOW | Normal political discourse |
| 25–50 | 🟡 MEDIUM | Elevated toxicity, worth monitoring |
| 50–75 | 🟠 HIGH | Significant hate speech detected |
| 75–100 | 🔴 CRITICAL | Severe toxicity, immediate review needed |

---

## License

MIT — free to use, modify, and distribute. If you use this for research, a citation is appreciated.
