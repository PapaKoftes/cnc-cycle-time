# cnc-cycle-time

Train a **machining cycle-time predictor** straight from your own data: point it at a
folder of **DXF** files and a **CSV of how long each job actually took** (e.g. an export
from the machine's telemetry / RTDB), and it builds a model that estimates the cutting
time of new DXFs — no manual feeds/speeds tuning required.

It learns the relationship between drawing geometry and real cut time from *your* machine,
so the estimate reflects how that machine actually runs.

## How it works

1. **Feature extraction** — each DXF is reduced to a vector of geometry features that drive
   cycle time: total cut length, enclosed area, pierce/contour count, estimated rapid
   (air-move) travel, entity-type counts, layer count, bounding box, etc. All generic — no
   shop-specific layer names required. (You *can* supply an operation-group mapping to add
   per-operation features for extra accuracy.)
2. **Label join** — your duration CSV is matched to the DXFs by job name. Two shapes are
   auto-detected:
   - a **duration** column (`actual time (mins)`, `duration`, `seconds`, ...), or
   - **start/end timestamps** (`StartTime`/`EndTime`, with an optional date column), from
     which the duration is computed (midnight-crossing handled).
3. **Training** — fits a Random Forest (and a gradient-boosting alternative), picks the
   better by cross-validated MAE, and reports accuracy. The fitted model + feature spec are
   saved to one file.
4. **Predict** — feed it new DXFs, get minutes.

## Install

```bash
python -m pip install -e .
```
Python 3.10+, `ezdxf`, `scikit-learn`, `numpy`.

## Quick start

```bash
# 1. train from a folder of DXFs + a telemetry CSV
cnc-cycle-time train ./dxfs telemetry.csv --out model.joblib

# 2. predict new jobs
cnc-cycle-time predict model.joblib new_part.dxf another.dxf

# 3. check accuracy on a held-out set
cnc-cycle-time evaluate model.joblib ./test_dxfs telemetry.csv
```

The telemetry CSV columns are auto-detected, or name them explicitly:

```bash
# RTDB-style export with start/end times and the program name as the job id
cnc-cycle-time train ./dxfs rtdb.csv --out model.joblib \
    --id-col Program --start-col StartTime --end-col EndTime --date-col EndDate

# simple export with a duration column already in minutes
cnc-cycle-time train ./dxfs jobs.csv --out model.joblib \
    --id-col filename --duration-col "actual time (mins)"
```

## Library

```python
from cycletime import dataset, model

data = dataset.build_dataset("./dxfs", "telemetry.csv")
print(f"matched {len(data.y)} of {data.n_dxf} DXFs")

m = model.CycleTimeModel()
metrics = m.train(data.X, data.y, data.feature_names)
print(metrics)                       # {'MAE': ..., 'MAPE': ..., 'R2': ..., ...}
m.save("model.joblib")

minutes = model.CycleTimeModel.load("model.joblib").predict_files(["new.dxf"])
```

## Accuracy notes

- Tree models need data: ~50 samples for a usable model, 200+ for production accuracy.
  With fewer, the tool still trains but warns and reduces cross-validation folds.
- A geometry-only physics baseline (`cut_length / nominal_feed`) is reported alongside the
  learned model so you can see how much the model actually adds.
- Accuracy depends on consistent runs: exclude interrupted jobs and manual feed overrides
  from the training CSV, and train one model per machine.

## License

MIT licensed.
