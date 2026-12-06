"""Project settings: file paths, snapshot dates, and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# CMS Provider Data Catalog files (nursing-homes theme).
# Dec 2025 files come from the archived 2026-01-14 snapshot.
# Oct 2026 files come from the current release.
CITATION_FILES = ["NH_HealthCitations_Dec2025.csv", "NH_HealthCitations_Oct2026.csv"]
SURVEY_DATE_FILES = ["NH_SurveyDates_Dec2025.csv", "NH_SurveyDates_Oct2026.csv"]
PENALTY_FILES = ["NH_Penalties_Dec2025.csv", "NH_Penalties_Oct2026.csv"]
PROVIDER_FILE = "NH_ProviderInfo_Dec2025.csv"
OWNERSHIP_FILE = "NH_Ownership_Dec2025.csv"
QM_MDS_FILE = "NH_QualityMsr_MDS_Dec2025.csv"
QM_CLAIMS_FILE = "NH_QualityMsr_Claims_Dec2025.csv"

# Snapshot cutoffs. Features use only data dated before the cutoff.
# Labels use citations from the 12 months starting at the cutoff.
# The Oct 2026 release is complete only through mid-2026 (reporting lag),
# so we use July 1 cutoffs to keep both label windows complete.
TRAIN_CUTOFF = "2024-07-01"   # labels: 2024-07-01 to 2025-06-30
TEST_CUTOFF = "2025-07-01"    # labels: 2025-07-01 to 2026-06-30

IJ_CODES = {"J", "K", "L"}
HARM_CODES = {"G", "H", "I"}
SQC_SEVERITIES = {"F", "H", "I", "J", "K", "L"}
# Approximate SQC: categories that map to 42 CFR 483.12, 483.24/25, 483.45.
SQC_CATEGORIES = {
    "Freedom from Abuse, Neglect, and Exploitation Deficiencies",
    "Quality of Life and Care Deficiencies",
    "Pharmacy Service Deficiencies",
}
# CMS health inspection points by scope/severity (non-SQC grid).
SEVERITY_POINTS = {"A": 0, "B": 0, "C": 0, "D": 4, "E": 8, "F": 16, "G": 20,
                   "H": 35, "I": 45, "J": 50, "K": 100, "L": 150}
SQC_POINTS = {"F": 20, "H": 40, "I": 50, "J": 75, "K": 125, "L": 175}

RANDOM_STATE = 670
