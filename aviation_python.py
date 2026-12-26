"""Standalone aviation analytics. Install numpy pandas matplotlib scikit-learn duckdb joblib.
Run python aviation_python.py --demo --out runs/python-demo
Replace --demo with --input observations.csv for a continuous recording.
Columns: aircraft, timeAtServer (seconds), latitude, longitude, baroAltitude (meters).
Offline exploration only. Unusual observations are not verified incidents.
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def demo(path):
    rng = np.random.default_rng(31)
    frames = []
    for i in range(600):
        t = np.arange(0, 1800, 10)
        start = int(rng.integers(0, 25740)) * 10
        h = (
            6000
            + rng.normal(0, 800)
            + rng.uniform(-3, 3) * t
            + 150 * np.sin(t / 300)
            + rng.normal(0, 5, len(t))
        )
        if i % 9 == 0:
            h[80] += 1200
        frames.append(
            pd.DataFrame(
                {
                    "aircraft": f"DEMO-{i:03}",
                    "timeAtServer": t + start,
                    "latitude": 45 + rng.uniform(-1, 1) + t * 0.0006,
                    "longitude": -6 + t * rng.uniform(0.001, 0.003),
                    "baroAltitude": h,
                }
            )
        )
    pd.concat(frames).to_csv(path, index=False)


def ingest(source, out, memory):
    source = Path(source).resolve(strict=True)
    if any(x in str(source) for x in "*?["):
        raise ValueError("Use one file without glob characters")
    with duckdb.connect(
        str(out / "work.duckdb"),
        config={
            "memory_limit": memory,
            "threads": 2,
            "preserve_insertion_order": False,
        },
    ) as db:
        q = db.execute
        if source.suffix.lower() == ".parquet":
            db.read_parquet(str(source)).create_view("raw")
        else:
            db.read_csv(str(source), header=True, all_varchar=True).create_view("raw")
        q("""create table obs as
        select trim(cast(aircraft as varchar)) aircraft, try_cast(timeAtServer as double) t,
        try_cast(latitude as double) lat, try_cast(longitude as double) lon,
        try_cast(baroAltitude as double) h from raw""")
        n = q("select count(*) from obs").fetchone()[0]
        q("""delete from obs where not coalesce(aircraft<>'' and isfinite(t) and
        lat between -90 and 90 and lon between -180 and 180 and isfinite(h),false)""")
        valid, start, end = q("select count(*),min(t),max(t) from obs").fetchone()
        if not valid or start >= end:
            raise ValueError("Need valid records at different times")
        split = start + 0.8 * (end - start)
        # Exclude partial first and last windows. Missing windows remain unknown.
        traffic = (
            q("""select floor(t/900)*900 as start_s,count(distinct aircraft) as observed
          from obs group by 1 order by 1""")
            .df()
            .iloc[1:-1]
            .copy()
        )
        # First report per bin is available immediately. Resolve timestamp ties by value.
        q("""create table binned as select *,floor(t/10)::bigint as b from obs
          qualify row_number() over(partition by aircraft,floor(t/10) order by t,h,lat,lon)=1""")
        q("drop table obs")
        q("""create table moves as with prev as (
           select *,t-lag(t) over w as dt,lag(lat) over w as y,lag(lon) over w as x,
           lag(h) over w as old_h from binned window w as(partition by aircraft order by b))
           select aircraft,t,b,h,lat,lon,dt,(h-old_h)/dt as climb,
           12742000*asin(sqrt(least(1.0,
           sin(radians(lat-y)/2)**2+cos(radians(y))*cos(radians(lat))*sin(radians(lon-x)/2)**2))) / dt as speed
           from prev where dt between 1 and 20""")
        q("drop table binned")
        # Require all intermediate moves and check the actual elapsed time.
        q("""create table features as with f as (
          select *,lag(climb) over w as prior_climb,lag(speed) over w as prior_speed,
          lag(t) over w as prior_t,lead(b,6) over w as b6,
          lead(t,6) over w as t6,lead(h,6) over w as h6,lead(speed,6) over w as speed6,
          lead(t,3) over w as t3,lead(b,3) over w as b3,lead(climb,3) over w as climb3
          from moves window w as(partition by aircraft order by b))
          select *, (speed-prior_speed)/dt as acceleration,
          (b6=b+6 and t6-t between 55 and 65) as ok60,
          (b3=b+3 and t3-t between 25 and 35) as ok30
          from f where abs(prior_t-(t-dt))<0.00001""")
        db.table("features").write_parquet(
            str(out / "features.parquet"), compression="zstd"
        )
        count = q("select count(*) from features").fetchone()[0]
    (out / "work.duckdb").unlink()
    return {
        "rows": n,
        "discarded": n - valid,
        "features": count,
        "split_s": split,
    }, traffic


import argparse
import json

import joblib
from sklearn.ensemble import IsolationForest, RandomForestRegressor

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
    print("Saved run:", out.resolve())
    return report


import matplotlib.pyplot as plt


def chart(report, task):
    info = report["tasks"][task]
    sample = pd.DataFrame(info["sample"])
    fig, ax = plt.subplots(
        1,
        2,
        figsize=(11, 4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.8, 1]},
    )
    label = "Synthetic demo" if report["demo"] else "Imported observations"
    fig.suptitle(
        f"{label}   /   {task.title()}   /   {info['horizon_s']} s ahead",
        fontweight="bold",
    )
    a, b = ax
    for key, color, marker in [("actual", "#006c6b", "o"), ("forest", "#ba4c17", "x")]:
        a.scatter(
            range(len(sample)),
            sample[key],
            color=color,
            marker=marker,
            s=24,
            label=key.title(),
        )
    a.set(xlabel="Held-out observations in time order (sample)", ylabel=info["unit"])
    a.legend(loc="best", ncols=2)
    labels = list(info["mae"])
    values = list(info["mae"].values())
    bars = b.barh(
        [s.replace("_", " ") for s in labels],
        values,
        color=["#006c6b" if k == "forest" else "#9bb1c2" for k in labels],
    )
    b.bar_label(bars, fmt="%.3g", padding=4)
    b.set_xlim(0, 1.45 * max(values) if max(values) else 1)
    b.set_xlabel("Mean absolute error · " + info["unit"])
    for axis in ax:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
    return fig


def summary(report):
    return pd.DataFrame(
        [
            {
                "target": k,
                "unit": v["unit"],
                "test rows": v["test"],
                **v["mae"],
                "lowest error": v["lowest_mae"],
            }
            for k, v in report["tasks"].items()
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train on one aviation recording and save charts."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cap", type=int, default=50000)
    parser.add_argument("--memory", default="1GB")
    parser.add_argument(
        "--show", action="store_true", help="Open interactive Matplotlib windows"
    )
    args = parser.parse_args()
    if args.cap < 50:
        parser.error("Use a cap of at least 50")
    report = run(args.input, args.out, args.cap, args.memory)
    summary(report).to_csv(args.out / "metrics.csv", index=False)
    for task in report["tasks"]:
        fig = chart(report, task)
        fig.savefig(args.out / (task + ".png"), dpi=140)
        if not args.show:
            plt.close(fig)
    if args.show:
        plt.show()
