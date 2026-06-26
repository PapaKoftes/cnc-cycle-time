"""Load duration labels from a telemetry CSV and join them to DXF features."""
from __future__ import annotations

import csv
import glob
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import features as _features

# Column auto-detection: candidate header names (lowercased, stripped).
_ID_CANDIDATES = ["program", "filename", "file", "name", "job", "jobname",
                  "id", "dxf", "part"]
_DURATION_CANDIDATES = ["actual time (mins)", "actual_time", "actual", "duration",
                        "minutes", "mins", "cycle_time", "time"]
_SECONDS_CANDIDATES = ["seconds", "secs", "duration_s", "duration_sec"]
_START_CANDIDATES = ["starttime", "start_time", "start", "begin"]
_END_CANDIDATES = ["endtime", "end_time", "end", "finish"]
_DATE_CANDIDATES = ["enddate", "date", "startdate", "day"]

_DROP_EXT = (".dxf", ".iso", ".nc", ".cnc", ".tap", ".bpp", ".cix", ".hop")


def normalize_job(name: str) -> str:
    """Canonical job key: basename, lowercased, known extension stripped."""
    base = os.path.basename((name or "").strip())
    low = base.lower()
    for ext in _DROP_EXT:
        if low.endswith(ext):
            low = low[: -len(ext)]
            break
    return low


def _pick(headers: list[str], candidates: list[str]) -> Optional[str]:
    lower = {h.lower().strip(): h for h in headers}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def _parse_clock(value: str) -> Optional[float]:
    """Parse 'HH:MM:SS' or 'HH:MM' into minutes-since-midnight."""
    value = (value or "").strip()
    if not value:
        return None
    parts = value.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        h, m, s = nums
    elif len(nums) == 2:
        h, m, s = nums[0], nums[1], 0.0
    else:
        return None
    return h * 60 + m + s / 60.0


def load_durations(
    csv_path: str,
    *,
    id_col: Optional[str] = None,
    duration_col: Optional[str] = None,
    start_col: Optional[str] = None,
    end_col: Optional[str] = None,
    date_col: Optional[str] = None,
    duration_unit: str = "auto",   # "min" | "sec" | "auto"
) -> dict[str, float]:
    """Return ``{normalized_job_name: duration_minutes}`` from a telemetry CSV.

    Columns are auto-detected unless named explicitly. Duration is taken from a
    duration column when present, otherwise computed from start/end clock times
    (midnight crossing is handled).
    """
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(fh, dialect=dialect)
        headers = reader.fieldnames or []

        id_h = id_col or _pick(headers, _ID_CANDIDATES)
        dur_h = duration_col or _pick(headers, _DURATION_CANDIDATES)
        sec_h = _pick(headers, _SECONDS_CANDIDATES)
        start_h = start_col or _pick(headers, _START_CANDIDATES)
        end_h = end_col or _pick(headers, _END_CANDIDATES)
        if id_h is None:
            raise ValueError(
                f"could not find a job-id column in {headers}; pass --id-col")

        out: dict[str, list] = {}
        for row in reader:
            key = normalize_job(row.get(id_h, ""))
            if not key:
                continue
            minutes: Optional[float] = None

            if dur_h and row.get(dur_h, "").strip():
                try:
                    val = float(row[dur_h])
                    unit = duration_unit
                    if unit == "auto":
                        unit = "min" if "min" in dur_h.lower() else "min"
                    minutes = val / 60.0 if unit == "sec" else val
                except ValueError:
                    minutes = None
            elif sec_h and row.get(sec_h, "").strip():
                try:
                    minutes = float(row[sec_h]) / 60.0
                except ValueError:
                    minutes = None
            elif start_h and end_h:
                s = _parse_clock(row.get(start_h, ""))
                e = _parse_clock(row.get(end_h, ""))
                if s is not None and e is not None:
                    minutes = e - s
                    if minutes < 0:           # crossed midnight
                        minutes += 24 * 60

            if minutes is None or minutes <= 0:
                continue
            out.setdefault(key, []).append(minutes)

    # average duplicate runs of the same job
    return {k: float(np.mean(v)) for k, v in out.items()}


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    names: list[str]
    n_dxf: int
    matched: int
    unmatched_dxf: list[str] = field(default_factory=list)
    unmatched_labels: list[str] = field(default_factory=list)


def features_to_row(feats: dict, feature_names: list[str]) -> list[float]:
    return [float(feats.get(name, 0.0)) for name in feature_names]


def build_dataset(
    dxf_dir: str,
    durations_csv: str,
    *,
    groups: Optional[dict[str, list[str]]] = None,
    recursive: bool = True,
    **csv_kwargs,
) -> Dataset:
    """Extract features for every DXF in ``dxf_dir`` and join with durations."""
    durations = load_durations(durations_csv, **csv_kwargs)
    pattern = "**/*.dxf" if recursive else "*.dxf"
    paths = sorted(glob.glob(os.path.join(dxf_dir, pattern), recursive=recursive))
    fnames = _features.feature_names(groups)

    rows, ys, names, unmatched = [], [], [], []
    matched_keys = set()
    for p in paths:
        key = normalize_job(os.path.basename(p))
        if key not in durations:
            unmatched.append(os.path.basename(p))
            continue
        feats = _features.extract_features(p, groups)
        rows.append(features_to_row(feats, fnames))
        ys.append(durations[key])
        names.append(os.path.basename(p))
        matched_keys.add(key)

    unmatched_labels = [k for k in durations if k not in matched_keys]
    X = np.array(rows, dtype=float) if rows else np.empty((0, len(fnames)))
    y = np.array(ys, dtype=float)
    return Dataset(
        X=X, y=y, feature_names=fnames, names=names,
        n_dxf=len(paths), matched=len(names),
        unmatched_dxf=unmatched, unmatched_labels=unmatched_labels,
    )
