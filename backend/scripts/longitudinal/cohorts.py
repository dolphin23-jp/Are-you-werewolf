"""Recompute research indicators without publishing raw statements or identities."""

import csv
import unicodedata


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def norm(s):
    return unicodedata.normalize("NFKC", s).upper()
