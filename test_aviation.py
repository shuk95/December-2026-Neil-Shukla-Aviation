import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ingest import ingest
from serve import create_app
from train import run, windows


def test_geometry_and_gaps(tmp_path):
    p = tmp_path / "test.csv"
    p.write_text(
        "aircraft,timeAtServer,latitude,longitude,baroAltitude\n"
        + "".join(
            f"001,{t},0,{lon},{t}\n"
            for t, lon in [
                (0, 179.8),
                (10, 179.9),
                (20, -179.9),
                (20, -179.9),
                (60, 0),
                (70, 1),
                (80, 2),
            ]
        )
        + "001,90,92,0,1\n002,30,0,0,0\n"
    )
    stats, _ = ingest(p, tmp_path, "512MB")
    assert stats["discarded"] == 1
    df = duckdb.read_parquet(str(tmp_path / "features.parquet")).order("t").df()
    assert list(df.t) == [20, 80]
    assert df.iloc[0].speed == pytest.approx(2223.9, abs=0.2)
    assert df.iloc[0].aircraft == "001"
    assert not df.ok60.fillna(False).any()


def test_no_missing_interval_imputation():
    w = windows(
        pd.DataFrame(
            {
                "start_s": [0, 900, 1800, 2700, 3600, 5400],
                "observed": [1, 2, 3, 4, 5, 6],
            }
        )
    )
    assert list(w.start_s) == [3600]
    assert w.lag1.item() == 4 and w.lag4.item() == 1


def test_demo_and_api(tmp_path):
    folder = tmp_path / "demo"
    report = run(None, folder, 500)
    assert not report["skipped"]
    assert len(report["review"]) == 100
    for task, metrics in report["tasks"].items():
        pred = pd.read_csv(folder / (task + ".csv"))
        assert pred.iloc[:, 0].min() >= report["stats"]["split_s"]
        assert (pred.actual - pred.forest).abs().mean() == pytest.approx(
            metrics["mae"]["forest"]
        )
    api = TestClient(create_app(folder))
    assert api.get("/").status_code == 200
    assert api.get("/report").json()["demo"]
    assert (
        api.post("/predict/traffic", json={"recent": [3, 2, 4, 5]}).json()[
            "persistence"
        ]
        == 5
    )
    assert (
        api.post("/predict/traffic", json={"recent": [1, -1, 2, 3]}).status_code == 422
    )
    inputs = {
        "altitude_m": 6100,
        "speed_mps": 180,
        "prior_speed_mps": 179,
        "climb_mps": 1,
        "prior_climb_mps": 1,
        "interval_s": 10,
    }
    assert "altitude_m_60s" in api.post("/predict/motion", json=inputs).json()["forest"]
    inputs["interval_s"] = 0
    assert api.post("/predict/motion", json=inputs).status_code == 422


def test_short_parquet(tmp_path):
    src = tmp_path / "short.parquet"
    duckdb.sql(
        "select 'abc' aircraft, i*10 timeAtServer, 40 latitude, 10 longitude, 4000 baroAltitude from range(10) t(i)"
    ).write_parquet(str(src))
    r = run(src, tmp_path / "out")
    assert not r["demo"] and not r["tasks"]
    assert (
        TestClient(create_app(tmp_path / "out"))
        .post("/predict/traffic", json={"recent": [1, 2, 3, 4]})
        .status_code
        == 409
    )
