.PHONY: help setup setup-data sample-data run ask notebook test check verify dev clean

NAME := text-to-sql-agentic-rag-chatbot

help: ## Show the targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup: ## Install packages and create .env from env.example
	uv sync
	@test -f .env || (cp env.example .env && echo "Created .env. Paste your ANTHROPIC_API_KEY into it.")

setup-data: ## Download the Kaggle data (about 120 MB) and build ecommerce.db
	uv run python download_data.py
	uv run python db_init.py

sample-data: ## Build sample.db, a tiny database with the same tables
	uv run python sample_data.py

run: ## Start the chat app at http://localhost:8000
	uv run chainlit run app.py --port 8000

ask: ## Ask one question in the terminal: make ask Q="How many orders were delivered?"
	uv run python text2sql_agent.py "$(Q)"

notebook: ## Open the notebook in JupyterLab
	uv run jupyter lab multi-agent-chatbot.ipynb

test: ## Run the offline tests (no key needed)
	uv run python -m unittest discover -s tests

check: ## Run the offline gate
	uv run python scripts/check.py

verify: ## Run the notebook and scripts on real models (costs a little)
	uv run python scripts/verify.py

dev: ## Run the chat app in Docker at http://localhost:8000
	docker compose up --build

clean: ## Remove the virtual environment, caches and the Docker container
	-docker compose down --rmi local
	rm -rf .venv .chainlit .files
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
