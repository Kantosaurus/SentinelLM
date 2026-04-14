# SentinelLM

SentinelLM is a runtime safety layer for large-language-model applications.

This repository includes:

- `src/sentinellm/`: the core library
- `bench/`: benchmark suites and evaluation scripts
- `bench/baselines/qwen_alone_eval.py`: Qwen-alone baseline scoring on external datasets

## Quickstart (local evaluation)

Create a virtualenv and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[bench,llm,training]"
```

Run the Qwen-alone baseline:

```bash
python -m bench.baselines.qwen_alone_eval --task all --base-model Qwen/Qwen2.5-7B-Instruct --quantize 4bit
```

## GUI via Docker on macOS (Colima)

If you don't have Docker Desktop, you can use Colima to run the Docker daemon.

```bash
brew install colima docker docker-compose
colima start --cpu 6 --memory 16 --disk 80
docker-compose up -d --build
```

Then open:

- Frontend: `http://localhost:3000`
- Backend: `http://127.0.0.1:8000`

Notes:

- The backend container will download the Qwen model weights on first run into the `huggingface-cache` volume.
- `./checkpoints` is mounted into the backend container at `/app/checkpoints` so adapters/checkpoints can be layered on top via `SENTINELLM_ADAPTER_PATH`.

