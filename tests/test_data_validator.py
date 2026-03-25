"""
test_data_validator.py — Unit tests for src/data_validator.py
Author: Anshuman Singh
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_validator import DataValidator, ValidationReport


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture
def sample_df():
    n = 100
    return pd.DataFrame({
        "title": [f"Movie {i}" for i in range(n)],
        "rating": np.random.choice(["PG", "R", "PG-13", "G", "TV-MA"], n),
        "listed_in": np.random.choice(["Action", "Comedy", "Drama", "Horror", "Kids"], n),
        "is_family_friendly": np.random.choice([0, 1], n),
    })


@pytest.fixture
def empty_df():
    return pd.DataFrame()


# ──────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────

class TestDataValidator:
    def test_valid_data_passes(self, sample_df):
        validator = DataValidator(
            required_columns=["title", "rating"],
            min_rows=10,
        )
        report = validator.validate(sample_df)
        assert report.all_passed

    def test_empty_dataframe_fails(self, empty_df):
        validator = DataValidator(min_rows=10)
        report = validator.validate(empty_df)
        assert not report.all_passed

    def test_missing_columns_detected(self, sample_df):
        validator = DataValidator(required_columns=["title", "nonexistent_column"])
        report = validator.validate(sample_df)
        col_check = [r for r in report.results if r.check_name == "Required Columns"][0]
        assert not col_check.passed

    def test_duplicates_detected(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
        validator = DataValidator(min_rows=1)
        report = validator.validate(df)
        dup_check = [r for r in report.results if r.check_name == "Duplicate Rows"][0]
        assert not dup_check.passed

    def test_null_threshold(self):
        df = pd.DataFrame({
            "a": [1, 2, 3, None, None, None, None, None, None, None],
            "b": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        })
        validator = DataValidator(max_null_pct=0.5, min_rows=1)
        report = validator.validate(df)
        null_check = [r for r in report.results if r.check_name == "Null Percentages"][0]
        assert not null_check.passed

    def test_label_distribution(self, sample_df):
        validator = DataValidator(
            min_rows=10,
            expected_label_col="is_family_friendly",
        )
        report = validator.validate(sample_df)
        label_check = [r for r in report.results if r.check_name == "Label Distribution"][0]
        assert label_check.passed

    def test_report_summary_string(self, sample_df):
        validator = DataValidator(min_rows=10)
        report = validator.validate(sample_df)
        summary = report.summary
        assert "ALL PASSED" in summary or "FAILURES" in summary
