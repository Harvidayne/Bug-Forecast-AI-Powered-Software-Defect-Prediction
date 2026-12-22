-- One row per changed file in a commit.
-- All history-derived features exclude the current commit and later commits.
WITH history AS (
  SELECT
    c.repo, c.hash, c.ts, c.author, c.diff,
    f.path, f.added, f.deleted,
    COUNT(*) OVER (PARTITION BY c.repo, c.hash) AS files,
    COALESCE((
      SELECT COUNT(*)
      FROM changes pf
      JOIN commits pc ON pc.repo=pf.repo AND pc.hash=pf.hash
      WHERE pf.repo=f.repo AND pf.path=f.path
        AND pc.ts < c.ts
        AND pc.is_fix=1
    ), 0) AS past_fixes,
    COALESCE((
      SELECT COUNT(*)
      FROM changes af
      JOIN commits ac ON ac.repo=af.repo AND ac.hash=af.hash
      WHERE af.repo=f.repo AND af.path=f.path
        AND ac.author=c.author
        AND ac.ts < c.ts
    ), 0) AS author_edits
  FROM changes f
  JOIN commits c ON c.repo=f.repo AND c.hash=f.hash
),
labels AS (
  SELECT
    h.repo, h.hash, h.path,
    CASE WHEN EXISTS (
      SELECT 1
      FROM bugs b
      WHERE b.repo=h.repo
        AND b.hash=h.hash
        AND b.path=h.path
        AND b.fix_ts > h.ts
        AND b.fix_ts <= h.ts + 1209600
    ) THEN 1 ELSE 0 END AS buggy
  FROM history h
),
repo_cutoff AS (
  SELECT repo, MAX(ts) - 1209600 AS mature_until
  FROM commits
  GROUP BY repo
)
SELECT
  h.repo, h.hash, h.ts, h.author, h.path,
  h.added, h.deleted, h.files,
  h.past_fixes AS max_past_fixes,
  h.past_fixes AS sum_past_fixes,
  h.author_edits AS min_author_edits,
  h.diff,
  l.buggy
FROM history h
JOIN labels l USING (repo, hash, path)
JOIN repo_cutoff rc ON rc.repo=h.repo
WHERE h.ts <= rc.mature_until;
