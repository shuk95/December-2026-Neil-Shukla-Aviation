# December 2026 • Aviation analytics

Detect unusual aircraft observations, estimate near-term flight performance and forecast traffic observed by a receiver network. This offline research project includes a reproducible simulation, chronological evaluation, a local dashboard and an inference API.

**Start here.** Run the demo to check your environment. For real evaluation, replace the generated observations with one continuous recording. Unusual motion can reflect reporting errors or normal maneuvers. The scores do not establish safety events, and these forecasts are unsuitable for flight decisions.

## Windows 11 • PowerShell

From the project directory with Python 3.12 installed, run these commands. Activation is optional.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --demo --out runs/demo
.\.venv\Scripts\python.exe serve.py runs/demo
```

Open [the dashboard](http://127.0.0.1:8000) or [interactive API documentation](http://127.0.0.1:8000/docs). Select any metric to compare predictions against observations. Hover over points to see values. Filter the review table by aircraft ID. Stop the server with Ctrl+C. For another run choose a **new** output directory. To reopen an existing run use only the serve command.

## macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --demo --out runs/demo
python serve.py runs/demo
```

## Import your own data

In the Python environment with the dependencies installed, run:

```bash
python train.py --input observations.csv --out runs/flight01 --memory 1GB --cap 50000
python serve.py runs/flight01
```

On Windows use the same virtual environment executable as the demo. CSV with header and single-file Parquet are supported. Additional columns are ignored. Quote CSV fields that contain commas. The required schema matches the following example.

```csv
aircraft,timeAtServer,latitude,longitude,baroAltitude
001,0,53.68094,-1.39652,8839.2
001,10,53.691,-1.376,8849.2
```

Use stable string IDs, one time origin in seconds, decimal degrees and barometric altitude in meters. Convert other units first. Never concatenate recordings whose clocks or IDs restart. Plan for repeated observations about every ten seconds or faster and at least a full day for the traffic demo. The two illustrative rows above cannot train a model.

## What is evaluated?

| Output | Target or ranking | Comparator |
| --- | --- | --- |
| Altitude | Barometric altitude 60 seconds ahead | Current altitude and constant climb |
| Ground speed | Great-circle displacement per second 60 seconds ahead | Current ground speed |
| Climb rate | Altitude change per second 30 seconds ahead | Current climb rate |
| Traffic | Distinct valid IDs in the next 15-minute window | Last complete count |
| Observation review | Highest 100 Isolation Forest scores in the holdout | Analyst review required |

1. DuckDB rejects invalid coordinates, missing IDs and nonfinite values. The first valid observation per aircraft per 10-second bin supplies motion features. Values at identical times are resolved by altitude, latitude and longitude. Instantaneous rates use actual elapsed seconds. Intervals outside 1–20 seconds break continuity.
2. Motion targets require consecutive sampled bins and actual horizons within five seconds of the requested horizon. Separate random forests use current altitude, ground speed, climb, prior rates, acceleration and time interval. Aircraft ID and future columns never enter the model. The Parquet table includes future labels for auditing.
3. The first 80% of elapsed time supplies training observations. Training targets must precede the cutoff. Later features use observations available by prediction time. This measures later performance on the same network, including potentially familiar aircraft. Test unseen aircraft and geographic regions separately before claiming generalization.
4. Traffic uses four completed counts, oldest through newest, and omits partial boundary windows and missing intervals. Coverage changes affect counts. A window with no observations cannot be distinguished from an outage. The forecast is an expected count and can be fractional.
5. MAE is mean absolute error. Lower is better. The API returns forest estimates even if a baseline wins. Use a separate validation period to select models before scoring an untouched test period. Forest importance indicates split contributions and can be misleading for correlated variables.

### Data and resource limits

DuckDB stages work in the new output directory. Allow free disk for temporary files, intermediate tables and compressed Parquet. The memory setting is a DuckDB budget, not a total process limit. Motion training and evaluation each use at most the specified cap per task, selected by deterministic hash. Ranking scans the full later period in chunks. Start with a small extract before a multi-GB run. Tasks with fewer than 30 training pairs or no test pairs are skipped. Scoring anomalies needs 50 training rows and later observations.

Each run stores features.parquet, models.joblib, report.json and CSVs for available tasks. The report contains up to 100 plotted pairs per task. The demo also writes demo.csv. Keep run directories private. Only load trusted model files that you generated locally. The unauthenticated server exposes observation details and should remain on localhost.

## Try the API

Use **Try it out** under **POST /predict/motion** at /docs. Provide successive rates from the same track and the current interval.

```json
{"altitude_m":6100,"speed_mps":180,"prior_speed_mps":179,"climb_mps":1,"prior_climb_mps":1,"interval_s":10}
```

For **POST /predict/traffic** use four consecutive counts in chronological order.

```json
{"recent":[7,9,8,11]}
```

GET /health lists available models. GET /report supplies evaluation metrics and review records. The demo flag distinguishes simulation from imported data.

## Reproduce checks

```bash
python -m pip install pytest httpx
python -m pytest -q
```

Tests cover anti-meridian distances, gaps, duplicates, CSV and Parquet, chronological evaluation, API input validation and insufficient data.

## Docker demo

```bash
docker build -t aviation-demo .
docker run --rm -p 127.0.0.1:8000:8000 aviation-demo
```

The demo simulates 600 tracks with simple motion and occasional altitude spikes. Its errors say nothing about real-world accuracy. For the next evaluation, annotate unusual events, measure precision at a fixed review budget, compare several time periods, and examine errors by flight phase and coverage.
