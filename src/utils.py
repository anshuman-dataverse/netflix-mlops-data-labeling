"""
utils.py — Enhanced helper functions for the Netflix Data Labeling Lab
Author: Anshuman Singh
Purpose: Shared utility functions used across all Netflix lab notebooks
"""

import os
import logging
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ==========================================================
# 📂 File Operations
# ==========================================================

def load_netflix_data(filepath: Union[str, Path]) -> Optional[pd.DataFrame]:
    """
    Safely load the Netflix dataset from a CSV file.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame or None
        Loaded DataFrame, or None if loading fails.
    """
    filepath = Path(filepath)
    try:
        df = pd.read_csv(filepath, low_memory=False)
        logger.info("✅ Loaded %s — %d rows × %d columns", filepath.name, *df.shape)
        print(f"✅ Successfully loaded: {filepath.name}")
        print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        logger.error("❌ File not found: %s", filepath)
        print(f"❌ File not found: {filepath}")
        return None
    except Exception as e:
        logger.error("❌ Error loading %s: %s", filepath, e)
        print(f"❌ Error loading {filepath}: {e}")
        return None


def save_csv(df: pd.DataFrame, filepath: Union[str, Path]) -> None:
    """Save a DataFrame safely to CSV, creating parent directories as needed."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    logger.info("💾 Saved %d rows → %s", len(df), filepath)
    print(f"💾 Saved {len(df):,} rows to: {filepath}")


def ensure_dirs(*dirs: str) -> None:
    """Ensure that directories exist, creating them if needed."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("📁 Verified directories: %s", ", ".join(dirs))
    print("📁 Verified directories:", ", ".join(dirs))


# ==========================================================
# 🧹 Data Cleaning
# ==========================================================

def clean_colnames(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase with underscores."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    logger.debug("Cleaned column names: %s", list(df.columns))
    return df


def parse_duration(value: str) -> Tuple[Union[int, float], Optional[str]]:
    """
    Parse Netflix 'duration' column like '90 min' or '3 Seasons'.

    Parameters
    ----------
    value : str
        Raw duration string.

    Returns
    -------
    tuple
        ``(numeric_value, unit)`` — e.g. ``(90, 'min')`` or ``(3, 'season')``.
        Returns ``(np.nan, None)`` for unparseable values.
    """
    if pd.isna(value):
        return np.nan, None
    try:
        parts = str(value).split()
        num = int(parts[0])
        unit = parts[1].lower() if len(parts) > 1 else None
        if unit and unit.endswith("s"):
            unit = unit[:-1]
        if unit == "minute":
            unit = "min"
        return num, unit
    except Exception:
        return np.nan, None


# ==========================================================
# 🔢 Feature Engineering Helpers
# ==========================================================

def split_multi(cell: str, sep: str = ",") -> List[str]:
    """Split a comma-separated string into a list of stripped elements."""
    if pd.isna(cell) or cell == "":
        return []
    return [x.strip() for x in str(cell).split(sep) if x.strip()]


def count_multi(series: pd.Series, sep: str = ",") -> Counter:
    """Count frequency of items in a multi-value column."""
    c: Counter = Counter()
    for cell in series.fillna(""):
        c.update(split_multi(cell, sep))
    return c


def top_n_counter(series: pd.Series, n: int = 20, sep: str = ",") -> pd.DataFrame:
    """Return top-n most frequent items from a multi-value column as a DataFrame."""
    c = count_multi(series, sep)
    df = pd.DataFrame(c.most_common(n), columns=["item", "count"])
    return df


def add_genre_flags(df: pd.DataFrame, top_genres: List[str]) -> pd.DataFrame:
    """
    Add binary genre indicator columns for the given top genres.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing a ``listed_in`` column.
    top_genres : list of str
        Genre names to create indicator columns for.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with new ``genre_*`` columns.
    """
    df = df.copy()
    li = df["listed_in"].fillna("")
    for g in top_genres:
        col = f"genre_{g.lower().replace(' ', '_').replace('&', 'and')}"
        df[col] = li.str.contains(rf"\b{g}\b", case=False, na=False).astype(int)
    logger.debug("Added %d genre flag columns", len(top_genres))
    return df


# ==========================================================
# 📊 Visualization Helpers
# ==========================================================

def save_fig(filepath: Union[str, Path], tight: bool = True, dpi: int = 150) -> None:
    """Save current matplotlib figure with consistent formatting."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        plt.tight_layout()
    plt.savefig(filepath, dpi=dpi, bbox_inches="tight")
    logger.info("🖼️  Saved figure → %s", filepath)
    print(f"🖼️  Saved figure to: {filepath}")


def plot_class_distribution(
    series: pd.Series,
    title: str = "Class Distribution",
    labels: Optional[dict] = None,
    palette: Optional[list] = None,
) -> None:
    """
    Plot a bar chart showing class distribution.

    Parameters
    ----------
    series : pd.Series
        Series containing class labels.
    title : str
        Chart title.
    labels : dict, optional
        Mapping from raw values to display labels.
    palette : list, optional
        List of colours for each bar.
    """
    import seaborn as sns

    counts = series.value_counts().sort_index()
    if labels:
        counts.index = [labels.get(v, v) for v in counts.index]
    if palette is None:
        palette = ["#2ecc71", "#e74c3c", "#95a5a6"]

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index.astype(str), y=counts.values, palette=palette[: len(counts)], ax=ax)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts) * 0.01, f"{v:,}", ha="center", fontsize=10)
    plt.tight_layout()
