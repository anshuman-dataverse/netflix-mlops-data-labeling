"""
test_utils.py — Unit tests for src/utils.py
Author: Anshuman Singh
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

# Allow imports from project root
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils import (
    clean_colnames,
    count_multi,
    load_netflix_data,
    parse_duration,
    save_csv,
    split_multi,
    top_n_counter,
)


# ──────────────────────────────────────────────
# load_netflix_data
# ──────────────────────────────────────────────

class TestLoadNetflixData:
    def test_load_valid_csv(self, tmp_path):
        csv_path = tmp_path / "test.csv"
        pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(csv_path, index=False)
        df = load_netflix_data(csv_path)
        assert df is not None
        assert df.shape == (2, 2)

    def test_load_missing_file(self):
        df = load_netflix_data("/nonexistent/path.csv")
        assert df is None


# ──────────────────────────────────────────────
# save_csv
# ──────────────────────────────────────────────

class TestSaveCsv:
    def test_save_creates_file(self, tmp_path):
        df = pd.DataFrame({"x": [10, 20]})
        out = tmp_path / "sub" / "out.csv"
        save_csv(df, out)
        assert out.exists()
        loaded = pd.read_csv(out)
        assert len(loaded) == 2


# ──────────────────────────────────────────────
# clean_colnames
# ──────────────────────────────────────────────

class TestCleanColnames:
    def test_lowercase_and_underscores(self):
        df = pd.DataFrame({" First Name ": [1], "Last Name": [2], "AGE": [3]})
        result = clean_colnames(df)
        assert list(result.columns) == ["first_name", "last_name", "age"]


# ──────────────────────────────────────────────
# parse_duration
# ──────────────────────────────────────────────

class TestParseDuration:
    def test_minutes(self):
        num, unit = parse_duration("90 min")
        assert num == 90
        assert unit == "min"

    def test_seasons(self):
        num, unit = parse_duration("3 Seasons")
        assert num == 3
        assert unit == "season"

    def test_nan_input(self):
        num, unit = parse_duration(np.nan)
        assert np.isnan(num)
        assert unit is None

    def test_bad_input(self):
        num, unit = parse_duration("unknown")
        assert np.isnan(num)
        assert unit is None


# ──────────────────────────────────────────────
# split_multi / count_multi / top_n_counter
# ──────────────────────────────────────────────

class TestMultiValueHelpers:
    def test_split_multi_basic(self):
        assert split_multi("Action, Comedy, Drama") == ["Action", "Comedy", "Drama"]

    def test_split_multi_nan(self):
        assert split_multi(np.nan) == []

    def test_split_multi_empty(self):
        assert split_multi("") == []

    def test_count_multi(self):
        s = pd.Series(["A, B", "B, C", "A"])
        counts = count_multi(s)
        assert counts["A"] == 2
        assert counts["B"] == 2
        assert counts["C"] == 1

    def test_top_n_counter(self):
        s = pd.Series(["X, Y", "Y, Z", "Y"])
        result = top_n_counter(s, n=2)
        assert result.iloc[0]["item"] == "Y"
        assert result.iloc[0]["count"] == 3
