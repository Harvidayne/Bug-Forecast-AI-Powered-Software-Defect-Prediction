# Bug Forecast

An experimental ML system that ranks changed files in a GitHub pull request by
their estimated bug risk.

## Architecture

Git history → PyDriller/SZZ-style mining → SQLite → SQL features → Gradient
Boosting / CodeBERT → Streamlit.

## 1. Windows setup (Python 3.10)

Open Command Prompt in this folder:

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Clone a repository with full history

Run from the folder where you want the clone:

```bat
git clone https://github.com/reduxjs/redux.git
```

Then return to the Bug Forecast project folder and mine the local clone:

```bat
python mine.py path\to\redux
```

Use the actual path on your computer. The clone folder name (`redux`) becomes
the repository key used by the database and the demo. The Git clone must have
full history; do not use a shallow clone.

Repeat with more repositories, for example:

```bat
git clone https://github.com/remix-run/react-router.git
python mine.py path\to\react-router
git clone https://github.com/TanStack/query.git
python mine.py path\to\query
```

For the current MVP, clone folder names should be unique. If two projects have
the same folder name, rename one before mining.

## 3. Train the baseline

```bat
python train.py
```

This creates `model.joblib`. If there are too few examples or only one label
class, collect more history and inspect the labels before training.

## 4. Run the dashboard

```bat
streamlit run app.py
```

Paste a public GitHub pull request URL. The repository must have been mined
locally and its clone folder name must match the GitHub repository name.

An optional GitHub personal access token can help with API rate limits. Never
paste a token into source code or commit it to Git.

## 5. Optional CodeBERT comparison

```bat
python finetune.py
```

This downloads `microsoft/codebert-base` and fine-tunes a classifier over commit
diffs. A GPU is recommended; CPU training can be very slow.

## Important limitations

- Fix commits are identified by commit-message keywords. Some fixes will be
  missed and some non-bug changes will be mislabeled.
- Blame-based SZZ labels can be noisy, especially with refactors, moved code,
  formatting-only changes, and multi-file fixes.
- The 14-day window is a research choice, not proof of causality.
- The model score is not calibrated to a real-world probability.
- The demo uses file-level risk scores. It reports the highest file score as
  the headline, not a mathematically aggregated PR probability.
- The PR author email may not be public or may differ from the commit author.
  Author-history features can therefore be zero or approximate.
- The current six features are intentionally simple; the code-diff model is
  evaluated separately and is not yet used by the dashboard.

Before making research claims, manually inspect at least 50 labels, use
chronological and repository-held-out evaluation, compare against random and
simple baselines, and report uncertainty and calibration metrics.
