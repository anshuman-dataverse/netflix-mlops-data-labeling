"""
data_validator.py — Data quality validation for MLOps pipelines
Author: Anshuman Singh
Purpose: Validate data schemas, distributions, and quality before model training
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Container for a single validation check result."""

    check_name: str
    passed: bool
    message: str
    details: Optional[Dict] = None


@dataclass
class ValidationReport:
    """Aggregated validation report."""

    results: List[ValidationResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        status = "✅ ALL PASSED" if self.all_passed else "❌ FAILURES DETECTED"
        lines = [f"\n{'='*60}", f"  Data Validation Report — {status}", f"  {passed}/{total} checks passed", f"{'='*60}"]
        for r in self.results:
            icon = "✅" if r.passed else "❌"
            lines.append(f"  {icon} {r.check_name}: {r.message}")
        lines.append(f"{'='*60}\n")
        return "\n".join(lines)

    def add(self, result: ValidationResult) -> None:
        self.results.append(result)
        log_fn = logger.info if result.passed else logger.warning
        log_fn("[%s] %s — %s", "PASS" if result.passed else "FAIL", result.check_name, result.message)


class DataValidator:
    """
    Validates a pandas DataFrame against expected schema and quality rules.

    Usage
    -----
    >>> validator = DataValidator(required_columns=["title", "rating", "listed_in"])
    >>> report = validator.validate(df)
    >>> print(report.summary)
    """

    def __init__(
        self,
        required_columns: Optional[List[str]] = None,
        max_null_pct: float = 0.5,
        min_rows: int = 100,
        expected_label_col: Optional[str] = None,
        expected_labels: Optional[Set] = None,
    ):
        self.required_columns = required_columns or []
        self.max_null_pct = max_null_pct
        self.min_rows = min_rows
        self.expected_label_col = expected_label_col
        self.expected_labels = expected_labels

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Run all validation checks and return a report."""
        report = ValidationReport()
        report.add(self._check_not_empty(df))
        report.add(self._check_min_rows(df))
        report.add(self._check_required_columns(df))
        report.add(self._check_duplicates(df))
        report.add(self._check_null_percentages(df))
        if self.expected_label_col and self.expected_label_col in df.columns:
            report.add(self._check_label_distribution(df))
        return report

    # ---- Individual Checks ----

    def _check_not_empty(self, df: pd.DataFrame) -> ValidationResult:
        passed = len(df) > 0
        return ValidationResult("Non-Empty DataFrame", passed, f"{len(df)} rows found" if passed else "DataFrame is empty!")

    def _check_min_rows(self, df: pd.DataFrame) -> ValidationResult:
        passed = len(df) >= self.min_rows
        return ValidationResult(
            "Minimum Row Count",
            passed,
            f"{len(df)} rows (minimum: {self.min_rows})",
        )

    def _check_required_columns(self, df: pd.DataFrame) -> ValidationResult:
        missing = [c for c in self.required_columns if c not in df.columns]
        passed = len(missing) == 0
        msg = "All required columns present" if passed else f"Missing columns: {missing}"
        return ValidationResult("Required Columns", passed, msg, {"missing": missing})

    def _check_duplicates(self, df: pd.DataFrame) -> ValidationResult:
        n_dups = df.duplicated().sum()
        passed = n_dups == 0
        msg = "No duplicate rows" if passed else f"{n_dups} duplicate rows found ({n_dups/len(df)*100:.1f}%)"
        return ValidationResult("Duplicate Rows", passed, msg, {"n_duplicates": int(n_dups)})

    def _check_null_percentages(self, df: pd.DataFrame) -> ValidationResult:
        null_pcts = df.isnull().mean()
        high_null = null_pcts[null_pcts > self.max_null_pct]
        passed = len(high_null) == 0
        if passed:
            msg = f"All columns below {self.max_null_pct*100:.0f}% null threshold"
        else:
            offenders = {col: f"{pct*100:.1f}%" for col, pct in high_null.items()}
            msg = f"{len(high_null)} column(s) exceed null threshold: {offenders}"
        return ValidationResult("Null Percentages", passed, msg)

    def _check_label_distribution(self, df: pd.DataFrame) -> ValidationResult:
        dist = df[self.expected_label_col].value_counts(normalize=True)
        min_class_pct = dist.min()
        passed = min_class_pct >= 0.05  # at least 5% representation
        msg = f"Label distribution: {dict(df[self.expected_label_col].value_counts())}"
        if not passed:
            msg += f" — WARNING: minority class only {min_class_pct*100:.1f}%"
        return ValidationResult("Label Distribution", passed, msg, {"distribution": dist.to_dict()})
