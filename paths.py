"""
Project path utilities.

Usage in any pipeline or analysis script:
    from paths import ROOT, DATA, SUBMISSIONS
    df = pd.read_csv(DATA / "train.csv")
    sub.to_csv(SUBMISSIONS / "v17" / "submission_v17_multiseed.csv")
"""
import os
from pathlib import Path

# Project root is the parent of the directory this file lives in
ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data"
NOTEBOOKS = ROOT / "notebooks"
PIPELINES = ROOT / "pipelines"
ANALYSIS = ROOT / "analysis"
SUBMISSIONS = ROOT / "submissions"
MODELS = ROOT / "models"
FIGURES = ROOT / "figures"
REPORT = ROOT / "report"
DOCS = ROOT / "docs"
