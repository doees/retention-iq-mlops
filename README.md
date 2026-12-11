# RetentionIQ — Causal Uplift Decision & Production MLOps Platform

Platform Data Science & MLOps *end-to-end* untuk menentukan **siapa pelanggan yang keputusannya benar-benar berubah karena intervensi promo (*Causal Uplift / CATE*)**, memvalidasinya lewat **A/B Testing + SRM Check**, menjelaskan faktor pendorong per pelanggan lewat **TreeSHAP**, serta mengawasi kesehatan model di produksi menggunakan **MLflow, FastAPI, Docker, GitHub Actions CI/CD, dan PSI/KS-Test Data Drift Monitoring**.

---

## Arsitektur Sistem

```mermaid
flowchart LR
    D["Hillstrom RCT Dataset (64,000 rows)"] --> T["src/train_uplift.py (S / T / X-Learner XGBoost)"]
    T --> MLF["MLflow Tracking & Registry (sqlite:///mlflow.db)"]
    T --> ART["artifacts/retention_iq_bundle.joblib + reference_baseline.csv"]
    ART --> API["FastAPI Microservice (:8001)"]
    AB["src/ab_testing.py (SRM + Power + Z-Test)"] --> API
    DR["src/drift_monitor.py (PSI + KS-Test)"] --> API
    API --> UI["Streamlit Dashboard (:8501)"]
```

---

## Hasil Benchmark Model (Evaluasi Nyata pada 16.000 Data Uji)
Dataset: `hillstrom-minethatdata-rct` (64.000 baris RCT: 48.000 *train* / 16.000 *test*, *outcome* = `visit`, *promo cost* = `$1.00`, *AOV* = `$65`, *margin* = `45%`):

| Learner | Qini Coefficient | AUUC | Uplift @ Top 30% | ROI Targeted (Top 35%) | ROI Target All (100%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **X-Learner (XGBoost + Propensity)** *(Champion)* | **0.0806** | **0.5806** | **8.02%** | **128.0%** | 77.9% |
| S-Learner (XGBoost) | 0.0790 | 0.5790 | 8.02% | 126.7% | 77.9% |
| T-Learner (XGBoost) | 0.0559 | 0.5559 | 7.31% | 104.4% | 77.9% |

Dengan menargetkan **Top 35% segmen Persuadables**, pengeluaran promo turun **65%** (`$5,600` vs `$16,000`) sementara ROI meningkat dari **77.9% menjadi 128.0%** (`+50.1` poin persentase).

---

## Fitur Utama
1. **Causal Uplift Engine (`src/uplift_model.py`):** Komparasi `S-Learner`, `T-Learner`, dan `X-Learner` di atas XGBoost, Qini Curve, segmentasi 4 kuadran (*Persuadable, Sure Thing, Lost Cause, Sleeping Dog*), dan **TreeSHAP** per individu.
2. **Experimentation & A/B Testing Lab (`src/ab_testing.py`):** Kalkulator ukuran sampel, deteksi otomatis **Sample Ratio Mismatch (SRM)** via Chi-square, *p-value*, interval kepercayaan, *achieved power*, dan keputusan **SHIP / ITERATE / STOP**.
3. **Production Drift Monitor (`src/drift_monitor.py`):** Pemantauan *covariate shift* menggunakan **Population Stability Index (PSI)** dan **Kolmogorov-Smirnov (KS-Test)** dengan simulator injeksi drift.
4. **MLflow + FastAPI + Docker + CI/CD:** Pencatatan eksperimen di SQLite MLflow, serving REST API tervalidasi Pydantic, kontainerisasi multi-service (`api`, `dashboard`, `mlflow`), dan *quality gate* otomatis via GitHub Actions (`ruff` + `pytest`).

---

## Cara Menjalankan

### 1. Menggunakan Docker Compose
```powershell
docker compose up --build
```
* FastAPI Docs: `http://localhost:8001/docs`
* Streamlit Dashboard: `http://localhost:8501`
* MLflow Tracking UI: `http://localhost:5000`

### 2. Menjalankan di Lokal (Windows / Google Drive Safe)
Jalankan [Start-RetentionIQ.bat](Start-RetentionIQ.bat), atau manual menggunakan *virtual environment* di SSD lokal:
```powershell
python -m venv "$env:LOCALAPPDATA\retention-iq-venv"
& "$env:LOCALAPPDATA\retention-iq-venv\Scripts\python.exe" -m pip install -r requirements.txt
& "$env:LOCALAPPDATA\retention-iq-venv\Scripts\python.exe" -m src.train_uplift
& "$env:LOCALAPPDATA\retention-iq-venv\Scripts\python.exe" -m uvicorn api.main:app --host 127.0.0.1 --port 8001
& "$env:LOCALAPPDATA\retention-iq-venv\Scripts\python.exe" -m streamlit run dashboard/app.py --server.port 8501
```

### 3. Pengujian Kualitas
```powershell
ruff check src api dashboard tests
pytest -v
```

---

## Endpoint FastAPI (`/docs`)
* `GET /health` — Status layanan & metrik model juara
* `GET /metrics/evaluation` — Ringkasan metrik, Qini curve, dan simulasi ROI
* `POST /predict-uplift` — Skor uplift individu, kuadran, *expected net value*, & TreeSHAP drivers
* `POST /predict-batch` — Skor batch pelanggan + ringkasan ROI
* `POST /ab-test/analyze` & `POST /ab-test/sample-size` — Analisis A/B test & SRM check
* `POST /monitor/drift` — Evaluasi PSI & KS-Test terhadap baseline produksi
