"""Mine a local, full-history Git clone into bugs.db.

Usage:
    python mine.py path/to/local/clone

This uses a heuristic SZZ-style label: bug-fix commits are identified by
commit-message keywords, then PyDriller blame is used to find earlier commits
that last modified the fixed lines. These labels are noisy proxies.
"""
import re
import sqlite3
import sys
from pathlib import Path

from pydriller import Git, Repository

CODE = (".js", ".jsx", ".ts", ".tsx")
FIX = re.compile(r"\b(fix(es|ed)?|bug|revert(s|ed)?|hotfix|regression)\b", re.I)

DB_PATH = Path(__file__).with_name("bugs.db")
SCHEMA = """
CREATE TABLE IF NOT EXISTS commits (
    repo TEXT NOT NULL,
    hash TEXT NOT NULL,
    ts INTEGER NOT NULL,
    author TEXT,
    is_fix INTEGER NOT NULL,
    diff TEXT,
    PRIMARY KEY (repo, hash)
);
CREATE TABLE IF NOT EXISTS changes (
    repo TEXT NOT NULL,
    hash TEXT NOT NULL,
    path TEXT NOT NULL,
    added INTEGER NOT NULL,
    deleted INTEGER NOT NULL,
    PRIMARY KEY (repo, hash, path)
);
CREATE TABLE IF NOT EXISTS bugs (
    repo TEXT NOT NULL,
    hash TEXT NOT NULL,
    fix_ts INTEGER NOT NULL,
    fix_hash TEXT NOT NULL,
    path TEXT,
    UNIQUE (repo, hash, fix_hash, path)
);
CREATE INDEX IF NOT EXISTS idx_commits_repo_ts ON commits(repo, ts);
CREATE INDEX IF NOT EXISTS idx_changes_repo_path ON changes(repo, path);
CREATE INDEX IF NOT EXISTS idx_bugs_repo_hash ON bugs(repo, hash);
"""


def is_code_file(modified_file):
    path = modified_file.new_path or modified_file.old_path
    return bool(path) and path.lower().endswith(CODE)


def mine(path):
    repo_path = Path(path).resolve()
    if not (repo_path / ".git").exists():
        raise SystemExit(f"{repo_path} is not a Git clone (missing .git directory).")

    # Local clone folder name is the database repository key.
    repo_name = repo_path.name
    db = sqlite3.connect(DB_PATH)
    db.executescript(SCHEMA)

    # Re-mining a repository replaces its previous rows, avoiding duplicates.
    for table in ("bugs", "changes", "commits"):
        db.execute(f"DELETE FROM {table} WHERE repo=?", (repo_name,))
    db.commit()

    git = Git(str(repo_path))
    processed = 0

    try:
        for commit in Repository(str(repo_path), only_no_merge=True).traverse_commits():
            relevant = [f for f in commit.modified_files if is_code_file(f)]
            if not relevant:
                continue

            ts = int(commit.committer_date.timestamp())
            first_line = (commit.msg or "").splitlines()[0] if commit.msg else ""
            is_fix = int(bool(FIX.search(first_line)))
            author = commit.author.email or commit.author.name or "unknown"
            diff_text = "\n".join((f.diff or "") for f in relevant)[:12000]

            db.execute(
                """INSERT OR REPLACE INTO commits
                   (repo, hash, ts, author, is_fix, diff)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (repo_name, commit.hash, ts, author, is_fix, diff_text),
            )

            for modified in relevant:
                filename = (modified.new_path or modified.old_path).replace("\\", "/")
                db.execute(
                    """INSERT OR REPLACE INTO changes
                       (repo, hash, path, added, deleted)
                       VALUES (?, ?, ?, ?, ?)""",
                    (repo_name, commit.hash, filename,
                     int(modified.added_lines or 0), int(modified.deleted_lines or 0)),
                )

                # Trace lines changed by a likely fix back to the commit that
                # last modified those lines. This is an SZZ-style heuristic.
                if is_fix:
                    try:
                        blame_map = git.get_commits_last_modified_lines(commit, modified)
                        introducing_hashes = {
                            h for hashes in blame_map.values() for h in hashes if h
                        }
                        db.executemany(
                            """INSERT OR IGNORE INTO bugs
                               (repo, hash, fix_ts, fix_hash, path)
                               VALUES (?, ?, ?, ?, ?)""",
                            [(repo_name, h, ts, commit.hash, filename)
                             for h in introducing_hashes if h != commit.hash],
                        )
                    except Exception as exc:
                        # Keep mining other commits; record the failure for audit.
                        print(f"Warning: blame failed for {commit.hash[:8]} {filename}: {exc}")

            processed += 1
            if processed % 100 == 0:
                db.commit()
                print(f"{repo_name}: processed {processed} relevant commits")

        db.commit()
    finally:
        db.close()

    print(f"Finished mining {repo_name}: {processed} relevant commits.")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python mine.py path/to/local/git/clone")
    mine(sys.argv[1])
