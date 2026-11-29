# Episode Reviewer

AI first pass of a content strategist's notes for AI-generated vertical microdramas.
Upload an episode → get timecoded notes (`timecode · category · one sentence · critical|minor`) next to the
video; click a note to jump there.

**How it looks at video** (details in [docs/writeup.md](docs/writeup.md)): instead of sending the whole video to
a vision model, the episode is first *structured* (shots, speech, face tracks → characters), then cheap
deterministic detectors *measure* candidate problems at exact frames, a local vision model answers *narrow
questions* about small prepared images (face pairs, hand crops, the two frames around a cut), and a verifier
asks neutral yes/no questions before anything becomes a note.

Runs fully local on one 6 GB consumer GPU (GTX 1660 Super): **$0 per review**.

## Run it (one command)

Requirements: an NVIDIA GPU (≥ 6 GB) with its driver, Docker (or Podman) with Compose, and
[nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml   # once: exposes the GPU to containers (CDI)
docker compose up -d --build                                 # then open http://127.0.0.1:8000
```

The first start builds the image and downloads the vision model (3.3 GB): ~40 min on a 12-core machine with a 15 MB/s connection, almost all of it the image build. Later starts take seconds.
`docker compose ps` shows progress (`ollama-pull` exits once the model is there; `app` starts after it);
`docker compose down` stops everything (uploads and the model stay in volumes).

Troubleshooting:
- `unresolvable CDI devices nvidia.com/gpu=all`: the `nvidia-ctk cdi generate` step is missing, or Docker has CDI
  disabled (add `{"features": {"cdi": true}}` to `/etc/docker/daemon.json` and restart Docker).
- Fedora/RHEL (SELinux): `sudo setsebool -P container_use_devices on`, otherwise the containers fall back to CPU
  with an NVML "Insufficient Permissions" error.
- A 6 GB card holds one model at a time: stop other GPU users (e.g. a host Ollama: `ollama stop <model>`).

## Development

Requirements: NVIDIA GPU + driver, [uv](https://docs.astral.sh/uv/), Node 20+, ffmpeg, [Ollama](https://ollama.com).

```bash
ollama pull qwen3-vl:4b-instruct
cd backend && uv sync && cd ..
make dev                       # builds the UI, serves UI + API on http://127.0.0.1:8000
```

CLI (no server):

```bash
cd backend
uv run reviewer review path/to/episode.mp4 -o review.json   # full review
uv run reviewer candidates path/to/episode.mp4               # detector output before verification
uv run reviewer stages path/to/episode.mp4 --until s3        # run/inspect stages (cached)
uv run reviewer baseline path/to/episode.mp4                 # B0: whole video → VLM, for comparison
```

No GPU / no Ollama? Use Gemini's free tier for the vision questions:
`REVIEWER_VLM_BACKEND=gemini REVIEWER_GEMINI_API_KEY=... uv run --extra gemini reviewer review x.mp4`
(the CV stages fall back to CPU, slower).

## Containers

`app` (FastAPI backend + pipeline, serving the static Next.js UI; all CV models baked in), `ollama` (the vision
model, pinned to the version the evaluation was measured on), a one-off `ollama-pull`, and `gateway` (socat that
publishes 127.0.0.1:8000, because the app sits on an internal-only network that Docker will not publish).
No database: a job is a folder of files in the `jobs` volume.

```bash
make up          # = podman compose up -d --build (starts the user podman socket that compose needs)
make demo-up     # + Cloudflare Tunnel (behind Cloudflare Access); auto-closes after 8 h
make demo-down   # link dead immediately
```

The app container is read-only, runs as UID 10001 with all capabilities dropped, sits on an internal network
with no internet access, and has all model weights baked in at build time. Uploads are size-capped, probed with
ffprobe, re-encoded, and deleted after analysis; jobs are deleted after 24 h. See [compose.yaml](compose.yaml) and [deploy/](deploy/).

## Evaluation

```bash
cd backend
uv run reviewer eval inject clip.mp4 --seed 1 -o ../data/injected     # synthetic defects + exact GT
uv run reviewer eval run --gt ../data/gt --tag "what changed"          # review + match + report
uv run reviewer eval run --gt ../data/gt --tag b0 --baseline           # same for the B0 baseline
uv run --group dev pytest -q
```

Ground truth is one JSON per episode (`{"episode", "video", "notes": [{"t", "category", "subtype",
"description", "severity"}]}`). Matching: |Δt| ≤ 2 s (story ±5 s), same subtype or an LLM judge says the
notes describe the same problem, then one-to-one assignment (Hungarian on |Δt|). Each run writes
`eval/runs/<time>_<sha>_<tag>/report.md` + a triage file of unmatched predictions and appends a row to
`eval/leaderboard.csv`.

## Layout

```
backend/reviewer/
  stages/      s0 normalize · s1 shots · s2 speech · s3 faces→characters · s4 hands/mouths · s5 appearance
               · s6 frame/audio signals · s7 OCR · s8 VLM cut checks       (each cached per video + version)
  detectors/   character · continuity · visual · audio · story   → candidates with evidence + exact time
  verify.py    merge → neutral two-question VLM check → score → severity rules → cap
  vlm/         one client (ollama | gemini), disk cache per call, prompts/*.md
  eval/        injector, matcher, runner
  api/         FastAPI app + single job worker
frontend/      Next.js static export (served by FastAPI)
compose.yaml   app + ollama (+ one-off model pull, optional tunnel)
deploy/        Containerfile
```

All thresholds live in `backend/reviewer/config.py` (override with `REVIEWER_<NAME>` env vars).
