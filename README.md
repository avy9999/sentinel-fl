# SentinelFL

SentinelFL is a privacy-preserving, federated intrusion-detection research prototype. It compares plaintext FedAvg with CKKS-encrypted aggregation through an interactive 3D city visualization.

## Features

- CICIDS2017, NSL-KDD and N-BaIoT data loaders
- Synthetic fallback dataset for immediate demonstration
- PyTorch MLP intrusion-detection model
- IID and non-IID organization partitions
- Plaintext FedAvg prototype
- TenSEAL CKKS encrypted weighted aggregation
- Detection, timing and approximation metrics
- FastAPI status/results API and WebSocket workflow events
- React Three Fiber 3D organization and data-center visualization

## Requirements

- Windows with Python 3.10
- Node.js 20 or newer

## Setup

```powershell
py -3.10 -m pip install -r requirements.txt
cd frontend
npm install
cd ..
```

## Run the demo

Terminal 1:

```powershell
py -3.10 -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
cd frontend
npm run dev
```

Open the Vite URL shown in the terminal. Use the console to start plaintext or CKKS experiments and change IID/non-IID partitions.

## Run experiments directly

```powershell
py -3.10 -m backend.experiments.run_experiment --rounds 3
py -3.10 -m backend.experiments.run_experiment --encrypted --rounds 3
py -3.10 -m backend.experiments.run_experiment --encrypted --partition noniid --rounds 3
py -3.10 -m backend.experiments.run_experiment --encrypted --partition noniid --rounds 3 --source C:\data\NSL-KDD --dataset nsl-kdd
```

## Real benchmark datasets

Place the downloaded data outside Git-tracked directories or under `backend/data/raw/`.

CICIDS2017, using a directory of CSV files or one combined CSV:

```powershell
py -3.10 -m backend.data.prepare_data --source C:\data\CICIDS2017 --dataset cicids2017 --partition iid
```

NSL-KDD, using the provided train/test text or CSV files:

```powershell
py -3.10 -m backend.data.prepare_data --source C:\data\NSL-KDD --dataset nsl-kdd --partition noniid
```

N-BaIoT, using the 115-feature per-device CSV files:

```powershell
py -3.10 -m backend.data.prepare_data --source C:\data\N-BaIoT --dataset n-baiot --partition iid
```

The loaders:

- clean infinite and missing feature values
- fit scaling only on training data
- generate client partitions
- preserve label mappings in `backend/data/processed/metadata.json`
- support both IID and statistically heterogeneous non-IID partitions

Dataset acquisition is not automated because source mirrors, versions and licenses must be verified.

## Security boundary

This prototype demonstrates confidential encrypted aggregation under a public/secret key separation. In CKKS mode, clients encrypt pre-weighted updates with `N/2`-slot chunks and the aggregation server operates strictly on a public-only TenSEAL context (`server_context`, stripped of the secret key). It does not provide poisoning resistance, threshold/DKG key distribution, or complete privacy against every final-model inference attack.
