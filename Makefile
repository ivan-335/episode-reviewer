COMPOSE := podman compose
B := cd backend &&

.PHONY: dev test lint eval socket up down pull demo-up demo-down status

dev:            ## build UI, run API with reload on http://127.0.0.1:8000 (uses local Ollama)
	cd frontend && npm run build
	$(B) uv run uvicorn reviewer.api.app:app --reload --port 8000

test:
	$(B) uv run --group dev pytest -q

lint:
	$(B) uv run --group dev ruff check . && uv run --group dev ruff format --check .

eval:           ## make eval GT=data/gt TAG=what-changed
	$(B) uv run reviewer eval run --gt ../$(or $(GT),data/gt) --tag $(or $(TAG),run)

socket:         # `podman compose` delegates to docker-compose, which talks to the podman socket
	@systemctl --user start podman.socket

up: socket      ## containers on 127.0.0.1:8000, no tunnel (ollama-pull fetches the model on first start)
	$(COMPOSE) up -d --build

pull: socket    ## waits for the ollama server (up to 60 s), then pulls the model
	@for i in $$(seq 60); do $(COMPOSE) exec ollama ollama list >/dev/null 2>&1 && break; sleep 1; done
	$(COMPOSE) exec ollama ollama pull qwen3-vl:4b-instruct

down: socket
	$(COMPOSE) --profile tunnel down

demo-up: up     ## + Cloudflare Tunnel; auto-closes after 8 h
	$(COMPOSE) --profile tunnel up -d cloudflared
	systemd-run --user --on-active=8h --unit=reviewer-demo-down $(MAKE) -C $(CURDIR) demo-down || true

demo-down: socket ## link dead immediately
	$(COMPOSE) --profile tunnel stop cloudflared

status: socket
	@curl -s 127.0.0.1:8000/api/health && echo
	@$(COMPOSE) ps
