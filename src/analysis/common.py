import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
START = "2023-12-25"   # first Monday before the 2024-01-01 extended window
END = "2026-11-04"
# Spec window is 1 Jan 2025 - 31 Aug 2026; extended back to 2024 because the spec allows it when the weekly sample is small.
PRIMARY = ("2024-01-01", "2026-10-25")
SPEC = ("2025-01-01", "2026-08-31")

MARKET_KW = re.compile(
    r"\b(saham|ihsg|bursa|emiten|bei|idx|dividen|investor|investasi|trading|trader|laba|rugi|bandar|"
    r"right issue|ipo|obligasi|reksadana|reksa dana|analisa fundamental|teknikal|fundamental|market|"
    r"suku bunga|inflasi|rupiah|bank indonesia|the fed|ara|arb|candle|support|resisten|lot)\b", re.I)


def week_start(s: pd.Series) -> pd.Series:
    """Monday of each date's Mon-Sun week."""
    s = pd.to_datetime(s).dt.normalize()
    return s - pd.to_timedelta(s.dt.weekday, unit="D")
