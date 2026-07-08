"""
Configuration for the Kramers-escape physics pipeline.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
DATA_DIR = PROJECT_ROOT / "dataset"
META_FILE = DATA_DIR / "metadata.txt"
PIPELINE_RESULTS = PROJECT_ROOT / "pipeline" / "paper_pipeline" / "results"
INTERMEDIATE_DIR = PIPELINE_RESULTS / "intermediate"

RESULTS_DIR = THIS_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

for d in (RESULTS_DIR, TABLES_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

FPS = 50
DT = 1.0 / FPS
TANK_INNER_MM = 250.0
TANK_OUTER_MM = 350.0

# Group sizes with full trajectories
GROUP_SIZES = [2, 4, 5, 8, 10]

# Stable-period parameters: exclude windows around detected turns
STABLE_GUARD_S = 10.0  # seconds away from a turn to be "stable"
OMEGA_SMOOTH_S = 2.0   # smoothing window for angular velocity
