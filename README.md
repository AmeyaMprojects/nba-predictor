# NBA predictor

Daily NBA game predictions with a public, append-only track record. Every call is written to a log and committed to this repository before tip-off, so anyone can check what the model said and when.

**Live record:** https://ameyamprojects.github.io/nba-predictor/

It is not a tip sheet and it does not claim to beat the betting market. The aim is to see how close free data can get to the closing line, and to show the work.

## How a call is made

The model adds up a handful of terms, all in points, into a predicted margin for the home team, then turns that margin into a win chance with a normal curve.

- **Team rating:** the gap in current strength between the two teams, updated after every game.
- **Roster:** the gap between the two teams' players, each rated from box scores and weighted by recent minutes (model v2).
- **Injuries:** the value of players on the official NBA injury report, weighted by how often players with that status sit (model v2).
- **Home court:** the recent value of playing at home.
- **Rest, travel and altitude:** small adjustments for back-to-backs, distance flown and playing in Denver or Utah.

The [method page](https://ameyamprojects.github.io/nba-predictor/method/) has the backtest: a walk-forward replay where each game is predicted from only what was known before it, then compared with the closing line.

## Checking a call yourself

Clone with full history, then see which commit added each prediction line:

```bash
git clone https://github.com/AmeyaMprojects/nba-predictor.git
cd nba-predictor
git blame --date=iso predictions/2026-27.jsonl
git log --format='%h %ci %s' -- predictions/
```

Compare each commit time with the game's tip-off time on the same line.

## Layout

| Path | What is in it |
|------|---------------|
| `predictions/` | The sealed prediction logs (`*.jsonl`) and the grades for finished games |
| `state/` | Archived inputs the pipeline reads: schedule, odds, injuries, box scores, news |
| `src/predictor/` | The Python package: data spine, model, backtest harness, cloud runner, CLI |
| `site/` | The public site (Astro), built from `predictions/` |
| `tests/` | Python tests |
| `scripts/` | macOS `launchd` jobs for running the pipeline on a local machine |
| `.github/workflows/` | `live.yml` runs the pipeline on a schedule; `site.yml` builds and deploys the site |
| `docs/superpowers/` | Design specs and implementation plans |

## Running it locally

Needs Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run predictor setup      # create the data directories and database
uv run predictor status     # report data freshness in plain English
uv run pytest               # run the tests
```

The CLI has one command per pipeline step. Run `uv run predictor --help` for the full list, including `predict-today`, `capture-results`, `ingest-schedule`, `ingest-odds` and `backtest`.

To work on the site (Node 22 or newer):

```bash
cd site
npm ci
npm run dev
```
