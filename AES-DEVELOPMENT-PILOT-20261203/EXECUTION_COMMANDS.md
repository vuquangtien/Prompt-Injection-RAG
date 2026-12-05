# Commands

## Offline dataset generation and pilot preflight

Run from a shell with the current workspace:

```bash
cd "/home/tien/datn 2026.1/AES-DEVELOPMENT-PILOT-20261203"
python3 generate_dataset.py
python3 pilot_preflight.py
```

These commands generate/validate synthetic data and serialize candidate request bodies. They perform no HTTP transport, read no credential, and run no model.

## Live execution

No live command is currently issued. The frozen pilot scope is not registered in the existing authorized coordinator, DNS currently fails for `api.openai.com`, and Director/operator live authorization has not been granted. Do not invoke the candidate request bodies directly with curl, an SDK, or a custom transport. After separate approval, an authorized coordinator integration must first bind the dataset/prompt hashes, the 240-request/320,960-output-token limits, 16,384-byte dynamic request cap, zero retries, and the $5 estimated-cost threshold into a single durable experiment scope. The candidate estimated-cost ceiling is not a hard invoice cap.
