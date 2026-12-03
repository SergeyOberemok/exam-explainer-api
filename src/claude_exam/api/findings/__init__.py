"""What the study vault's improvement passes found, stored in the database.

The vault (`../claude-exam-questions`) is where questions are improved: normalization and
adjustment passes that make the question flow more informative for the learner. A pass
leaves decision-shaped question titles, normalized tags and the problem groups (hubs with a
summary, their questions, related pages and a synthesis). `scripts/push_findings.py` pushes
them here after the pass (`FindingsService.push`, the one write path), and
`scripts/export_raw.py` carries them back into the vault's `raw/`, so a vault rebuilt from
the database starts from the last pass. The question bank (`examination`) is not touched.
"""
