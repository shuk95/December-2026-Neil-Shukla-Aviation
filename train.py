"""Run a chronological backtest. Fit models on the past and freeze before scoring."""

import argparse
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor

from ingest import demo, ingest

X = ["h", "speed", "climb", "prior_speed", "prior_climb", "acceleration", "dt"]
LAGS = ["lag1", "lag2", "lag3", "lag4"]
TASKS = {
    "altitude": ("h6", "h", "m", 60),
    "speed": ("speed6", "speed", "m/s", 60),
    "climb": ("climb3", "climb", "m/s", 30),
}


def compare(name, tr, te, cols, y, b, unit, horizon, models, out, report):
    if len(tr) < 30 or te.empty:
        report["skipped"].append(name)
        return
    m = RandomForestRegressor(
        n_estimators=48, max_depth=12, min_samples_leaf=6, n_jobs=2, random_state=31
    )
    m.fit(tr[cols], tr[y])
    models[name] = m
    result = te[["t", "aircraft"]].copy() if "t" in te else te[["start_s"]].copy()
    result["actual"] = te[y]
    result["persistence"] = te[b]
    result["forest"] = m.predict(te[cols])
    if name == "altitude":
        result["constant_climb"] = te.h + te.climb * 60
    errors = {
        c: float((result[c] - result.actual).abs().mean())
        for c in ["persistence", "forest", "constant_climb"]
        if c in result
    }
    winner = min(errors, key=errors.get)
    result = result.sort_values(result.columns[0])
    result.to_csv(out / (name + ".csv"), index=False)
    report["tasks"][name] = {
        "mae": errors,
        "lowest_mae": winner,
        "train": len(tr),
        "test": len(te),
        "unit": unit,
        "horizon_s": horizon,
        "importance": dict(zip(cols, m.feature_importances_.tolist())),
        "sample": result.iloc[
            np.linspace(0, len(result) - 1, min(len(result), 100), dtype=int)
        ].to_dict("records"),
    }


def windows(table):
    z = table.set_index("start_s")
    for i, key in enumerate(LAGS, 1):
        z[key] = z.observed.reindex(z.index - i * 900).to_numpy()
    return z.dropna().reset_index()


def sample(db, condition, cap):
    return db.execute(f"""select * from f where {condition}
        order by hash(aircraft,t) limit {int(cap)}""").df()


def run(src, out, cap=50000, memory="1GB"):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    if src is None:
        demo(out / "demo.csv")
    info, traffic = ingest(src or out / "demo.csv", out, memory)
    split = info["split_s"]
    models = {}
    report = {
        "demo": src is None,
        "stats": info,
        "cap": cap,
        "tasks": {},
        "skipped": [],
        "review": [],
    }
    with duckdb.connect(config={"memory_limit": memory, "threads": 2}) as db:
        db.read_parquet(str(out / "features.parquet")).create_view("f")
        for name, (target, base, unit, horizon) in TASKS.items():
            suffix = horizon // 10
            tr = sample(db, f"ok{horizon} and t{suffix}<{split}", cap)
            te = sample(db, f"ok{horizon} and t>={split}", cap)
            compare(name, tr, te, X, target, base, unit, horizon, models, out, report)
        past = sample(db, f"t<{split}", cap)
        if len(past) >= 50:
            det = IsolationForest(n_estimators=80, random_state=31).fit(past[X])
            models["anomaly"] = det
            top = pd.DataFrame()
            stream = db.execute(
                f"select aircraft,t,lat,lon,{','.join(X)} from f where t>={split}"
            )
            while True:
                rows = stream.fetch_df_chunk(16)
                if rows.empty:
                    break
                rows["score"] = -det.score_samples(rows[X])
                top = pd.concat([top, rows]).nlargest(100, "score")
            if len(top):
                top.to_csv(out / "review.csv", index=False)
                report["review"] = top.to_dict("records")
        if not report["review"]:
            report["skipped"].append("anomaly")
    z = windows(traffic)
    compare(
        "traffic",
        z[z.start_s + 900 <= split],
        z[z.start_s >= split],
        LAGS,
        "observed",
        "lag1",
        "aircraft",
        900,
        models,
        out,
        report,
    )
    joblib.dump(models, out / "models.joblib", compress=3)
    (out / "report.json").write_text(
        json.dumps(report, allow_nan=False), encoding="utf8"
    )
    print(info)
    for name, v in report["tasks"].items():
        print(name, v["mae"], v["unit"])
    if report["skipped"]:
        print("Insufficient history:", report["skipped"])
    print("View results: python serve.py", out)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path)
    p.add_argument("--out", required=True, type=Path, help="New directory")
    p.add_argument("--cap", type=int, default=50000)
    p.add_argument("--memory", default="1GB", help="DuckDB memory budget")
    args = p.parse_args()
    if args.cap < 50:
        p.error("Use --cap >= 50")
    run(args.input, args.out, args.cap, args.memory)
