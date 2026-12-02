# Text-to-SQL agentic RAG chatbot

Teaching material. A learner must be able to clone it and run it.

## Commands
```bash
make setup         # install packages, create .env
make sample-data   # build sample.db, no Kaggle needed
make setup-data    # download the Kaggle data, build ecommerce.db
make test          # offline tests with a fake model
make check         # the offline gate, must print "check: 0 problems"
make run           # chat app on port 8000
make verify        # paid run on real models, for a maintainer
```

## Layout
- `text2sql_agent.py`: the LangGraph agent and the command line.
- `app.py`: the Chainlit chat with Approve and Reject buttons.
- `multi-agent-chatbot.ipynb`: the lesson, step by step.
- `checked_queries.json`: checked question and SQL pairs, found by keywords.
- `llm.py`, `scripts/check.py`, `scripts/verify.py`, `.github/workflows/check.yml`: copied from the workshop kit. Do not edit them here.

## Rules
- Every model call goes through `llm.py`. Only `llm.py` names a model.
- No SQL runs before a person approves it. The database opens read only.
- Never run code that a model wrote.
- Plain English, grade 6, no em dashes.
- Notebook outputs in git come only from `make verify`.
- Pin what you can, and test the first-run path from a clean clone.
