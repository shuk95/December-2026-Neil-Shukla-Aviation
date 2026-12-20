"""Disk-backed feature preparation. Never join different tracks across a gap."""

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
