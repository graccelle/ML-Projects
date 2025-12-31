"""
predict_mls_outcome.py
~~~~~~~~~~~~~~~~~~~~~~

This script demonstrates how to build a simple machine learning model
to predict the outcome of Major League Soccer (MLS) matches using
historical game data.  The goal of the project is to showcase how to
ingest sports data, perform basic feature engineering, train a model,
and evaluate its performance.  This kind of end‑to‑end workflow is
similar to the work you'd perform as a data scientist on Teamworks’
Intelligence team, where the focus is on converting raw sports data
into actionable insights.

The data used here comes from an open‑source MLS dataset.  Each
season is stored in its own CSV file, and the key columns include
the match date, the two teams involved (``Team 1`` and ``Team 2``)
and the full‑time score (``FT``).  We parse the score to derive
numeric target variables, generate a categorical outcome (home win,
draw or away win), encode the categorical fields and train a
RandomForest classifier to predict the match result.

Usage:

    python predict_mls_outcome.py

This will load all MLS seasons available in the dataset directory,
perform preprocessing, train the model, evaluate its accuracy, and
print a classification report.  You can modify the script to try
different models or feature engineering techniques.

"""

import os
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score


def load_mls_data(base_path: Path) -> pd.DataFrame:
    """Load MLS match data from all CSV files in the given directory.

    The base_path should contain subdirectories for each season
    (e.g. ``1996``, ``1997``, ...).  Each subdirectory is expected to
    contain a single CSV file named ``1-mls.csv``.  The function
    concatenates all of these files into a single DataFrame.

    Args:
        base_path: Root of the MLS data directory.

    Returns:
        A DataFrame containing all match records across seasons.
    """
    frames: List[pd.DataFrame] = []
    for season_dir in sorted(base_path.iterdir()):
        if not season_dir.is_dir():
            continue
        csv_path = season_dir / "1-mls.csv"
        if not csv_path.exists():
            # Skip seasons without a data file
            continue
        df = pd.read_csv(csv_path)
        df["season"] = season_dir.name
        frames.append(df)
    if not frames:
        raise ValueError(f"No MLS data files found in {base_path}")
    return pd.concat(frames, ignore_index=True)


def parse_score(score: str) -> Tuple[int, int]:
    """Parse a full‑time score string into home and away goals.

    The MLS dataset stores the full‑time result in the ``FT`` column
    using the format ``'2-1'`` for a home win, ``'1-3'`` for an away
    win, or occasionally values like ``'?'`` when the data is
    missing.  This function splits the score on the hyphen and
    converts the two numbers into integers.

    Args:
        score: A full‑time score string.

    Returns:
        A tuple of (home_goals, away_goals).  If the score cannot be
        parsed, returns (np.nan, np.nan).
    """
    if not isinstance(score, str) or not re.match(r"^\d+-\d+$", score.strip()):
        return (np.nan, np.nan)
    home_str, away_str = score.strip().split("-")
    return (int(home_str), int(away_str))


def preprocess_mls_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the raw MLS dataframe for modeling.

    Steps include:
      * Parsing the full‑time score into numeric goal columns.
      * Dropping rows with missing or malformed scores.
      * Creating a categorical outcome variable ('HomeWin', 'Draw', 'AwayWin').

    Args:
        raw_df: DataFrame containing raw MLS matches.

    Returns:
        DataFrame with additional numeric columns and a target label.
    """
    # Parse the full‑time score
    scores = raw_df["FT"].apply(parse_score)
    raw_df["home_goals"] = [score[0] for score in scores]
    raw_df["away_goals"] = [score[1] for score in scores]

    # Drop rows where goals are NaN (unparsable scores)
    df = raw_df.dropna(subset=["home_goals", "away_goals"]).copy()

    # Create outcome label
    def get_outcome(row):
        if row["home_goals"] > row["away_goals"]:
            return "HomeWin"
        elif row["home_goals"] < row["away_goals"]:
            return "AwayWin"
        else:
            return "Draw"

    df["outcome"] = df.apply(get_outcome, axis=1)
    return df


def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Construct the feature matrix X and target vector y for modeling.

    This function encodes the team names and conference information using
    LabelEncoder to convert categorical variables into integers.  For
    simplicity we only use team names and conference information as
    features.  In a production environment you might engineer more
    sophisticated features (e.g. rolling averages, Elo ratings, etc.).

    Args:
        df: Preprocessed MLS DataFrame containing ``Team 1``, ``Team 2``,
            ``Conf 1`` and ``Conf 2`` and ``outcome`` columns.

    Returns:
        X: DataFrame of encoded feature columns.
        y: Series of target labels.
    """
    feature_df = df[["Team 1", "Team 2", "Conf 1", "Conf 2"]].copy()
    encoders = {}
    for col in feature_df.columns:
        le = LabelEncoder()
        feature_df[col] = le.fit_transform(feature_df[col].astype(str))
        encoders[col] = le
    X = feature_df
    y = df["outcome"]
    return X, y


def train_and_evaluate(X: pd.DataFrame, y: pd.Series) -> None:
    """Train a RandomForest classifier and print evaluation metrics.

    The data is split into training and test sets (80/20).  After
    training, the function prints the overall accuracy and a detailed
    classification report.

    Args:
        X: Feature matrix.
        y: Target labels.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.3f}\n")
    print("Classification report:\n")
    print(classification_report(y_test, y_pred))


def main() -> None:
    # Define the path to the MLS dataset
    data_dir = Path(__file__).resolve().parent / ".." / "MLS" / "major-league-soccer-master"
    raw_df = load_mls_data(data_dir)
    pre_df = preprocess_mls_data(raw_df)

    # Basic exploratory analysis
    print(f"Loaded {len(raw_df)} matches across {pre_df['season'].nunique()} seasons.")
    print(f"After cleaning, {len(pre_df)} matches remain for modeling.")
    print("Outcome distribution:\n", pre_df["outcome"].value_counts())

    # Build feature matrix and train
    X, y = build_feature_matrix(pre_df)
    train_and_evaluate(X, y)


if __name__ == "__main__":
    main()