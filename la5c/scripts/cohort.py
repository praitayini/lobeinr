"""Subject table for the full cohort: full_cohort_subjects.tsv (id, diagnosis, age, sex, scanner, set, in_pilot).
A superset of pilot_subjects.json with the same diagnoses, so pilot scoring is unchanged when read from here."""
import csv
import os
from pathlib import Path

TSV = Path(os.environ["L"]) / "full_cohort_subjects.tsv"


def subjects(set_=None):
    with open(TSV) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["age"] = float(r["age"])
    return [r for r in rows if set_ is None or r["set"] == set_]
