"""Command-line interface: ``cnc-cycle-time <command> ...``."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

import numpy as np

from . import dataset as _dataset
from . import features as _features
from .model import CycleTimeModel, baseline_minutes, _metrics, NOMINAL_FEED


def _load_groups(path: Optional[str]) -> Optional[dict]:
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _csv_kwargs(args) -> dict:
    return {
        k: getattr(args, k) for k in
        ("id_col", "duration_col", "start_col", "end_col", "date_col")
        if getattr(args, k, None)
    }


def _report_match(data) -> None:
    print(f"DXFs found: {data.n_dxf} | matched to a duration: {data.matched}")
    if data.unmatched_dxf:
        print(f"  {len(data.unmatched_dxf)} DXF(s) had no matching duration "
              f"(e.g. {', '.join(data.unmatched_dxf[:3])})")
    if data.unmatched_labels:
        print(f"  {len(data.unmatched_labels)} duration row(s) had no DXF")


def _cmd_train(args) -> int:
    groups = _load_groups(args.groups)
    data = _dataset.build_dataset(args.dxf_dir, args.durations,
                                  groups=groups, **_csv_kwargs(args))
    _report_match(data)
    if data.matched < 5:
        print("ERROR: fewer than 5 matched samples — cannot train.")
        return 1

    model = CycleTimeModel()
    metrics = model.train(data.X, data.y, data.feature_names, groups=groups)
    base = baseline_minutes(data.X, data.feature_names)
    base_mae = _metrics(data.y, base)["MAE"]

    model.save(args.out)
    print(f"\nalgorithm: {metrics['algorithm']}  "
          f"({'cross-validated' if metrics['cross_validated'] else 'train-set'})")
    print(f"MAE  {metrics['MAE']:.2f} min   "
          f"MAPE {metrics['MAPE']:.1f}%   R² {metrics['R2']:.3f}")
    print(f"physics baseline MAE: {base_mae:.2f} min "
          f"(cut_length / {int(NOMINAL_FEED)} mm/min)")
    importance = model.feature_importance()
    if importance:
        print("\ntop features:")
        for name, imp in list(importance.items())[:6]:
            print(f"  {name:<16} {imp:.3f}")
    print(f"\nsaved -> {args.out}")
    return 0


def _cmd_predict(args) -> int:
    model = CycleTimeModel.load(args.model)
    preds = model.predict_files(args.dxf)
    for path, minutes in zip(args.dxf, preds):
        print(f"{minutes:8.2f} min   {path}")
    return 0


def _cmd_evaluate(args) -> int:
    model = CycleTimeModel.load(args.model)
    data = _dataset.build_dataset(args.dxf_dir, args.durations,
                                  groups=model.groups, **_csv_kwargs(args))
    _report_match(data)
    if data.matched == 0:
        print("ERROR: no matched samples to evaluate.")
        return 1
    preds = model.predict(data.X)
    m = _metrics(data.y, preds)
    print(f"\nMAE {m['MAE']:.2f} min   MAPE {m['MAPE']:.1f}%   "
          f"RMSE {m['RMSE']:.2f}   R² {m['R2']:.3f}")
    return 0


def _cmd_features(args) -> int:
    groups = _load_groups(args.groups)
    for path in args.dxf:
        feats = _features.extract_features(path, groups)
        print(f"# {path}")
        for k in _features.feature_names(groups):
            print(f"  {k:<16} {feats.get(k, 0.0):.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cnc-cycle-time",
        description="Learn CNC cycle time from DXFs + a telemetry duration CSV.")
    sub = p.add_subparsers(dest="command", required=True)

    def add_csv_opts(sp):
        sp.add_argument("--id-col"); sp.add_argument("--duration-col")
        sp.add_argument("--start-col"); sp.add_argument("--end-col")
        sp.add_argument("--date-col")
        sp.add_argument("--groups", help="JSON file: {group: [layer_prefix,...]}")

    tp = sub.add_parser("train", help="train a model")
    tp.add_argument("dxf_dir"); tp.add_argument("durations")
    tp.add_argument("--out", default="cycletime_model.joblib")
    add_csv_opts(tp)
    tp.set_defaults(func=_cmd_train)

    pp = sub.add_parser("predict", help="predict minutes for DXF files")
    pp.add_argument("model"); pp.add_argument("dxf", nargs="+")
    pp.set_defaults(func=_cmd_predict)

    ep = sub.add_parser("evaluate", help="score a model against known durations")
    ep.add_argument("model"); ep.add_argument("dxf_dir"); ep.add_argument("durations")
    add_csv_opts(ep)
    ep.set_defaults(func=_cmd_evaluate)

    fp = sub.add_parser("features", help="dump the feature vector of DXF files")
    fp.add_argument("dxf", nargs="+")
    fp.add_argument("--groups")
    fp.set_defaults(func=_cmd_features)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
