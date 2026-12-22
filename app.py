"""Streamlit pull-request forecast using the file-level baseline."""
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

from train import FEATURES

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "bugs.db"
MODEL_PATH = ROOT / "model.joblib"
CODE = (".js", ".jsx", ".ts", ".tsx")
API = "https://api.github.com"


def github_get(url, token=None, params=None):
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(url, headers=headers, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def github_pages(url, token=None):
    results = []
    for page in range(1, 31):
        batch = github_get(url, token, {"per_page": 100, "page": page})
        if not batch:
            break
        results.extend(batch)
        if len(batch) < 100:
            break
    return results


def main():
    st.set_page_config(page_title="Bug Forecast", page_icon="🌦️", layout="wide")
    st.title("🌦️ Bug Forecast")
    st.caption("An experimental risk-ranking tool for JavaScript and TypeScript pull requests.")

    pr_url = st.text_input(
        "GitHub pull request URL",
        placeholder="https://github.com/owner/repository/pull/123",
    )
    token = st.text_input("Optional GitHub token (private input)", type="password")

    if not st.button("Forecast", type="primary"):
        st.info("Paste a pull request URL and select Forecast.")
        return

    match = re.fullmatch(
        r"https://github\.com/([^/]+)/([^/]+)/pull/(\d+)/?",
        pr_url.strip(),
    )
    if not match:
        st.error("Please enter a valid GitHub pull request URL.")
        return
    if not DB_PATH.exists() or not MODEL_PATH.exists():
        st.error("Missing bugs.db or model.joblib. Complete mining and training first.")
        return

    owner, repo_name, number = match.groups()
    repo_key = repo_name  # mine.py keys data by local clone folder name
    repo_full = f"{owner}/{repo_name}"

    try:
        pr = github_get(f"{API}/repos/{repo_full}/pulls/{number}", token)
        pr_files = github_pages(
            f"{API}/repos/{repo_full}/pulls/{number}/files", token
        )
        code_files = [
            item for item in pr_files
            if item.get("filename", "").lower().endswith(CODE)
        ]
        if not code_files:
            st.warning("This pull request has no JavaScript/TypeScript files.")
            return

        # GitHub's PR commits endpoint gives commit author emails when public.
        # Select the most frequent available email among commits as an estimate.
        pr_commits = github_pages(
            f"{API}/repos/{repo_full}/pulls/{number}/commits", token
        )
        emails = [
            c.get("commit", {}).get("author", {}).get("email")
            for c in pr_commits
            if c.get("commit", {}).get("author", {}).get("email")
        ]
        author_email = max(set(emails), key=emails.count) if emails else ""

        created_at = datetime.fromisoformat(
            pr["created_at"].replace("Z", "+00:00")
        )
        before_ts = int(created_at.timestamp())

        with sqlite3.connect(DB_PATH) as db:
            if not db.execute(
                "SELECT 1 FROM commits WHERE repo=? LIMIT 1", (repo_key,)
            ).fetchone():
                st.error(
                    f"No local history found for '{repo_key}'. "
                    "Clone the repository into a folder with that exact name and mine it."
                )
                return

            rows = []
            for item in code_files:
                path = item["filename"]
                fixes, edits = db.execute(
                    """
                    SELECT
                      (SELECT COUNT(*)
                       FROM changes ch JOIN commits c USING(repo,hash)
                       WHERE ch.repo=? AND ch.path=? AND c.ts < ? AND c.is_fix=1),
                      (SELECT COUNT(*)
                       FROM changes ch JOIN commits c USING(repo,hash)
                       WHERE ch.repo=? AND ch.path=? AND c.author=? AND c.ts < ?)
                    """,
                    (repo_key, path, before_ts,
                     repo_key, path, author_email, before_ts),
                ).fetchone()

                rows.append({
                    "file": path,
                    "added": int(item.get("additions", 0)),
                    "deleted": int(item.get("deletions", 0)),
                    "files": len(code_files),
                    "max_past_fixes": fixes,
                    "sum_past_fixes": fixes,
                    "min_author_edits": edits,
                })

        model = joblib.load(MODEL_PATH)
        frame = pd.DataFrame(rows)
        frame["risk_score"] = model.predict_proba(frame[FEATURES])[:, 1]
        ordered = frame.sort_values("risk_score", ascending=False)
        # File-level model: show the highest file risk as the PR headline.
        headline = float(ordered.iloc[0]["risk_score"])

        st.metric("Highest file risk score", f"{headline:.0%}")
        st.caption(
            "This is an uncalibrated model score, not a verified probability "
            "that the pull request contains a bug."
        )
        st.write(f"**Highest-risk file:** `{ordered.iloc[0]['file']}`")
        display = ordered[["file", "risk_score", "added", "deleted",
                           "max_past_fixes"]].copy()
        display["risk_score"] = display["risk_score"].map(lambda value: f"{value:.1%}")
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption(
            f"PR #{number} · {len(code_files)} code files · "
            f"+{sum(r['added'] for r in rows)}/−{sum(r['deleted'] for r in rows)} lines"
        )
    except requests.HTTPError as exc:
        st.error(f"GitHub API error: {exc}")
    except requests.RequestException as exc:
        st.error(f"Could not contact GitHub: {exc}")
    except Exception as exc:
        st.exception(exc)


if __name__ == "__main__":
    main()
