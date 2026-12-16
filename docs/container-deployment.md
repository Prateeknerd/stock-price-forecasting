# Container setup and reproduction

The Compose definition builds two local services: a CPU FastAPI backend and a Streamlit dashboard. The dashboard calls `http://api:8000` over the Compose network; host ports bind to `127.0.0.1` by default. Both containers use non-root UID 10001, read-only root filesystems and temporary `/tmp` storage. The backend mounts private `data/` and Git metadata read-only. There is no database server, registry push, cloud deployment, automatic model training or artifact download.

**Verification status:** the Compose configuration passed local static validation. Docker Desktop initially failed to start because its Docker VMM configuration listed two nonexistent shared directories. With the owner's approval those two entries were removed, and the Linux engine subsequently started. The published Phase 14 workflow failed before starting any jobs because a job-level variable used an unavailable GitHub Actions context; the local workflow correction awaits publication and hosted verification. Image builds, container startup, image-size, container-memory and container-latency measurements remain unverified. Run the runtime checks below after CI passes.

## Prerequisites and startup

Use Docker Desktop or a Docker Engine with Compose, and a full Git checkout containing Phase 9 commit `bdccb2a9400bb93c5a4210917b235be4d6ff431f`. The original verifier retrieves frozen dependency files from that Git object. A source archive without Git history is insufficient. Place the existing private `data/` tree in the repository root or set `FORECAST_DATA_DIR` to its absolute path; it is mounted read-only and is not copied into either image. Ensure the host grants container UID 10001 read access without making private files publicly accessible.

```powershell
docker compose config --quiet
docker compose build
docker compose up -d --wait
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
```

Open `http://127.0.0.1:8501` locally. The backend is at `http://127.0.0.1:8000`; optional `FORECAST_API_PORT` and `FORECAST_DASHBOARD_PORT` change host ports while retaining loopback binding. To stop the services, run `docker compose down`. Do not add `-v` or delete the mounted private data. A full checkout's `.git` directory is mounted read-only; use a normal clone rather than a Git worktree whose `.git` is a pointer file unless the target and Docker mount behavior are verified.

The API health response separates server availability from `model_readiness`. With missing private artifacts it should remain available but report `unavailable`; the dashboard displays an unavailable state. The Compose health check intentionally tests server availability rather than treating missing models as a container crash. The dashboard accepts the exact internal hostname `api` only when the Compose-specific `FORECAST_CONTAINER_NETWORK=1` is set. Outside Compose it only accepts loopback HTTP origins; redirects and proxy use are disabled.

## Private artifact mounts and CPU verification

The backend needs the frozen `data/snapshots/<snapshot>/bars.parquet`, reconciled `data/derived/` training artifact, `data/baselines/features.json`, all referenced 2022–2024 validation forecast files, `data/final/` manifest, evaluation markers, metrics, forecasts and 48 model files, plus `data/uncertainty/` freeze and calibration and `data/explainability/` artifacts. Completed `data/pipeline/` runs and snapshots are additionally required for pipeline-origin forecasts. Preserve the private directory layout and hashes. The dashboard never mounts this tree or loads models.

`.dockerignore` excludes Git history, `.env` files, datasets, models, databases and generated reports from the build context. The runtime Git mount provides commit objects to the verifier without baking them into the image. Review local Git metadata and filesystem permissions before mounting it; it is private and read-only. No credentials are needed for inference or passed by Compose. The local ingestion pipeline requires its own separately configured Alpaca credentials and is not run by the containers.

The Linux lockfile selects `torch==2.9.1+cpu`. The frozen Windows manifest records `2.9.1+cu128`. The container-only adapter in `deployment/verify_cpu.py` mirrors the existing Phase 9 checks and permits exactly that CPU-wheel substitution while requiring all other frozen package versions, source hashes, model hashes, snapshot hashes, markers and evaluation files to match. It also pins the known completed forecast and metrics hashes. Phase 10's original calibration verifier still checks its frozen files and hashes. CPU inference is used; compatibility and numerical reproduction with the actual models must be verified in a running container before use. The original verifier and research lockfiles are unchanged.

Both Dockerfiles pin the Python base image by digest and install Python packages from their existing uv lockfiles. The API image installs Debian's `git` and `libgomp1` from the configured distribution repositories, so system-package revisions can still change on a later rebuild. Pinning and auditing operating-system packages would be a separate deployment-hardening task.

## Runtime verification on a working engine

After startup, verify `docker compose ps` reports both services healthy, `GET /health` reports model readiness, and test the history, indicators, comparisons, historical forecast, intervals, backtest and explanation endpoints using [API examples](api-backend.md). Open all seven dashboard views, including a forecast interval and SHAP explanation. Stop the API temporarily, check the dashboard's unavailable message, restart it, then confirm health and navigation recover. Compare saved forecasts and artifact hashes against the frozen manifest. Measure image sizes with `docker image ls`, startup times with a timer, and memory with `docker stats --no-stream`; record machine, image versions, artifact set and sample size. Local smoke timings are not production throughput or comparable to GPU training.

For reference only, a single local Windows run outside Docker with the frozen artifacts and CPU inference measured API startup to a health response at 5.45 s, an idle Streamlit health response at 1.29 s, a ten-row history request at 425 ms, and a historical-mean forecast at 720 ms cold and 559 ms cached. Model loading was 0.35 ms and the cached mean inference itself was 0.002 ms. Approximate process-tree RSS after these requests was 708 MiB for the API and 92 MiB for the idle dashboard; summing process RSS can double-count shared pages. A separate local Streamlit AppTest measured 4.26 s for the initial market view and 0.59 s for model comparison; it does not measure browser rendering. These are single-run localhost observations, not container measurements, workload benchmarks or production throughput claims.

## Reproducing private artifacts

No model weights or provider-derived dataset are distributed in the repository. An authorized developer needs access to the original private artifact tree, or must independently acquire licensed Alpaca SIP data using their own environment credentials. Provider revisions and hardware/library differences may prevent recreating the original hashes; a newly produced snapshot is not the frozen original. See [ingestion](ingestion.md) for entitlement probes and snapshot creation, [feature engineering](features.md) for the SPY corporate-action reconciliation and 39 features, and [research protocol](research-protocol.md) for chronological folds and maturity boundaries.

For a separate independent reproduction—not this preserved run—use a fresh isolated checkout and the phase-specific guides: [baselines](baselines.md), [boosting](boosting.md), [LSTM](lstm.md), [Optuna](optimization.md), and [final evaluation](final-evaluation.md). Training and optimization are computationally expensive and can create many private artifacts. The final evaluation guide describes the one-time training, freeze and test sequence and its markers. The [uncertainty and explainability guide](uncertainty-explainability.md) describes pre-test calibration, one-time supplementary evaluation and SHAP generation. Do not rerun these training or test steps against the preserved artifacts or select settings from the already-observed 2025 outcomes. Verify hashes and rights before transferring any resulting data or model files.

## CI and security scope

The checked-in workflow runs on main pushes, pull requests to main and manual dispatch. It pins GitHub Actions, restores a uv cache, checks both lockfiles and environments, runs Ruff and synthetic Pytest, validates Compose, builds both images, and tests basic service availability with an empty private-data directory. No Alpaca credentials or market data are required. Artifact-dependent integration and inference checks are separate and cannot be claimed from that CI run. CI does not push images or deploy. This is a localhost research setup, not a production security assessment; neither service has public-facing authentication or a rate limiter. See [dashboard guidance](dashboard.md) for screenshot and redistribution limitations.
