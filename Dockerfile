FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m analyst && chown analyst /app
COPY ingest.py train.py serve.py dashboard.html ./
USER analyst
RUN python train.py --demo --out runs/demo
EXPOSE 8000
CMD ["python", "serve.py", "runs/demo", "--host", "0.0.0.0"]
