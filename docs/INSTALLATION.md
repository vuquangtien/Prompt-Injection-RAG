# Installation and local launch

## Python environment

The validated local environment was CPython 3.13.5 on Linux x86_64 with NumPy 2.5.4. The project declares Python >=3.12 and pins NumPy 2.5.4. No virtual environment, wheelhouse, model weights, or dataset download is included.

From repository root:

```bash
cd apps/rag-security-lab
python3.13 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links /path/to/approved-wheelhouse --require-hashes -r requirements-offline-cp313-linux.txt
```

The wheelhouse path is supplied by the owner. Do not install into system Python.

## Evidence Desk

```bash
.venv/bin/python artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/app.py
```

The source serves only on loopback in its default offline mode. This public repository copy omits the 24-row QESV demo runtime catalog, display index, R14 replay data and historical raw trace stores because source licensing/provenance or privacy review is incomplete. The app therefore stops at startup with a clear missing-demo-input error until the owner provisions the approved local files at the app's expected paths. The files are not regenerated, inferred, or replaced with a new dataset by this package.

The live mode requires a separately configured credential, valid authorization and explicit operator budget approval. This repository task did not execute it. Never put credentials in source, command-line arguments, test data, screenshots or repository history.

For portable offline regression commands and limitations see [REPRODUCING_RESULTS.md](REPRODUCING_RESULTS.md).
