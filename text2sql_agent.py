"""A LangGraph agent that turns a question into SQL, waits for your approval, runs it read only, and answers."""

import llm

import argparse
import json
import os
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Literal, TypedDict

import pandas as pd
import plotly.express as px
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

DB_PATH = os.getenv("DB_PATH") or "ecommerce.db"
CHECKED_QUERIES = json.loads((Path(__file__).parent / "checked_queries.json").read_text())
MAX_ATTEMPTS = 3

SCHEMA_INFO = """
Database Schema for E-commerce System:

1. customers
   - customer_id (TEXT): Unique customer identifier
   - customer_unique_id (TEXT): Unique customer identifier across datasets
   - customer_zip_code_prefix (INTEGER): Customer zip code
   - customer_city (TEXT): Customer city
   - customer_state (TEXT): Customer state

2. orders
   - order_id (TEXT): Unique order identifier
   - customer_id (TEXT): Foreign key to customers
   - order_status (TEXT): Order status (delivered, shipped, etc.)
   - order_purchase_timestamp (TEXT): When the order was placed
   - order_approved_at (TEXT): When payment was approved
   - order_delivered_carrier_date (TEXT): When order was handed to carrier
   - order_delivered_customer_date (TEXT): When customer received the order
   - order_estimated_delivery_date (TEXT): Estimated delivery date

3. order_items
   - order_id (TEXT): Foreign key to orders
   - order_item_id (INTEGER): Item sequence number within order
   - product_id (TEXT): Foreign key to products
   - seller_id (TEXT): Foreign key to sellers
   - shipping_limit_date (TEXT): Shipping deadline
   - price (REAL): Item price
   - freight_value (REAL): Shipping cost

4. order_payments
   - order_id (TEXT): Foreign key to orders
   - payment_sequential (INTEGER): Payment sequence number
   - payment_type (TEXT): Payment method (credit_card, boleto, etc.)
   - payment_installments (INTEGER): Number of installments
   - payment_value (REAL): Payment amount

5. order_reviews
   - review_id (TEXT): Unique review identifier
   - order_id (TEXT): Foreign key to orders
   - review_score (INTEGER): Review score (1-5)
   - review_comment_title (TEXT): Review title
   - review_comment_message (TEXT): Review message
   - review_creation_date (TEXT): When review was created
   - review_answer_timestamp (TEXT): When review was answered

6. products
   - product_id (TEXT): Unique product identifier
   - product_category_name (TEXT): Product category (in Portuguese)
   - product_name_lenght (REAL): Product name length
   - product_description_lenght (REAL): Product description length
   - product_photos_qty (REAL): Number of product photos
   - product_weight_g (REAL): Product weight in grams
   - product_length_cm (REAL): Product length in cm
   - product_height_cm (REAL): Product height in cm
   - product_width_cm (REAL): Product width in cm

7. sellers
   - seller_id (TEXT): Unique seller identifier
   - seller_zip_code_prefix (INTEGER): Seller zip code
   - seller_city (TEXT): Seller city
   - seller_state (TEXT): Seller state

8. geolocation
   - geolocation_zip_code_prefix (INTEGER): Zip code prefix
   - geolocation_lat (REAL): Latitude
   - geolocation_lng (REAL): Longitude
   - geolocation_city (TEXT): City name
   - geolocation_state (TEXT): State code

9. product_category_name_translation
   - product_category_name (TEXT): Category name in Portuguese
   - product_category_name_english (TEXT): Category name in English
"""

class AgentState(TypedDict, total=False):
    question: str
    is_in_scope: bool
    guardrails_reason: str
    examples: list[dict]
    sql_query: str
    sql_reason: str
    approved: bool
    query_result: str
    error: str
    iteration: int
    final_answer: str
    needs_graph: bool
    graph_type: str
    x_column: str
    y_column: str
    graph_reason: str
    graph_json: str


class ScopeCheck(BaseModel):
    is_in_scope: bool
    is_greeting: bool
    reason: str


class SqlDraft(BaseModel):
    sql_notes: str
    sql_query: str


class ChartPlan(BaseModel):
    needs_graph: bool
    graph_type: Literal["bar", "line", "pie", "scatter", "none"]
    x_column: str
    y_column: str
    reason: str


AGENT_CONFIGS = {
    "guardrails_agent": {
        "role": "Security and Scope Manager",
        "system_prompt": "You are a strict guardrails system that filters questions to ensure they are relevant to e-commerce data analysis or identifies greetings.",
    },
    "sql_agent": {
        "role": "SQL Expert",
        "system_prompt": "You are a senior SQL developer specializing in e-commerce databases. You write valid SQLite queries that only read data.",
    },
    "analysis_agent": {
        "role": "Data Analyst",
        "system_prompt": "You are a helpful data analyst that explains database query results in natural language with clear insights.",
    },
    "chart_agent": {
        "role": "Visualization Specialist",
        "system_prompt": "You are a data visualization expert. You decide if a chart helps and which columns it should use.",
    },
    "error_agent": {
        "role": "Error Recovery Specialist",
        "system_prompt": "You diagnose and fix SQL errors with expert knowledge of database schemas.",
    },
}

GREETING = (
    "Hi! I am your e-commerce assistant. I can answer questions about orders, customers, "
    "products, sellers, payments and reviews from 2016 to 2018. How can I help you today?"
)
OUT_OF_SCOPE = (
    "Sorry, that question is outside what I can answer. I can only answer questions about the "
    "e-commerce data: customers, orders, products, sellers, payments, reviews and delivery."
)
REJECTED = "You rejected the SQL, so nothing ran. Try asking the question in other words."


def guardrails_agent(state: AgentState) -> dict:
    """Check if the question is about the e-commerce data, a greeting, or out of scope."""
    prompt = f"""Decide if a user's question is related to e-commerce data, if it's a greeting, or if it's out of scope.

The chatbot has access to an e-commerce database with information about:
- Customers and their locations
- Orders and order status (data from 2016-2018)
- Products and categories
- Sellers
- Payments
- Reviews
- Shipping and delivery information

Greetings: "Hi", "Hello", "Good morning", "How are you?"
In scope: "How many orders were placed last month?", "What are the top selling products?",
"Show me customer distribution by state", "Which sellers have the highest ratings?"
Out of scope: personal questions, politics, general knowledge, jokes, the weather.

If the question is a greeting, set is_greeting to true and is_in_scope to false.
If the question is unclear but could relate to the e-commerce data, set is_in_scope to true.

User question: {state["question"]}"""

    check = llm.chat(
        prompt, system=AGENT_CONFIGS["guardrails_agent"]["system_prompt"], schema=ScopeCheck
    ).data
    update = {
        "is_in_scope": check.is_in_scope and not check.is_greeting,
        "guardrails_reason": check.reason,
    }
    if check.is_greeting:
        update["final_answer"] = GREETING
    elif not check.is_in_scope:
        update["final_answer"] = OUT_OF_SCOPE
    return update


def match_examples(question: str, limit: int = 2) -> list[dict]:
    """Find the checked queries that share the most keywords with the question."""
    words = set(re.findall(r"[a-z]+", question.lower()))
    scored = [(len(words & set(example["keywords"])), example) for example in CHECKED_QUERIES]
    best = sorted((pair for pair in scored if pair[0]), key=lambda pair: -pair[0])
    return [example for _, example in best[:limit]]


def find_examples(state: AgentState) -> dict:
    """Retrieve checked question and SQL pairs before any SQL is written."""
    return {"examples": match_examples(state["question"])}


def format_examples(examples: list[dict]) -> str:
    if not examples:
        return "No checked example matches this question."
    pairs = [f"Question: {e['question']}\nSQL: {e['sql']}" for e in examples]
    return "Checked examples. Each one ran on this database. Reuse their joins and columns when they fit.\n\n" + "\n\n".join(pairs)


def sql_agent(state: AgentState) -> dict:
    """Write SQL for the question, using the schema and the checked examples."""
    prompt = f"""Convert the following question into a valid SQLite query.

{SCHEMA_INFO}

{format_examples(state.get("examples", []))}

Question: {state["question"]}

Guidelines:
1. Use only the tables and columns in the schema.
2. Use JOIN clauses when you need more than one table.
3. Only read data. Never write, change or delete anything.
4. If the question has several parts, write one statement per part, separated by semicolons.
5. Add LIMIT 10 to queries that could return many rows, unless the user asks for another number.
6. Dates are TEXT in ISO format, for example '2018-01-01'.

In sql_notes, say which tables you chose, how you join them, and which filters you apply."""

    draft = llm.chat(
        prompt, system=AGENT_CONFIGS["sql_agent"]["system_prompt"], schema=SqlDraft
    ).data
    return {
        "sql_query": clean_sql(draft.sql_query),
        "sql_reason": draft.sql_notes,
        "iteration": state.get("iteration", 0) + 1,
    }


def clean_sql(sql: str) -> str:
    return sql.replace("```sql", "").replace("```", "").strip()


def approve_sql(state: AgentState) -> dict:
    """Pause the graph. A person reads the SQL and says yes or no before anything runs."""
    approved = interrupt({"sql": state["sql_query"], "reason": state.get("sql_reason", "")})
    if approved:
        return {"approved": True}
    return {"approved": False, "final_answer": REJECTED}


def connect_read_only(path: str | None = None) -> sqlite3.Connection:
    """Open the database so that any write fails."""
    path = Path(path or DB_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"No database at {path}. Run: make setup-data  (or make sample-data for a tiny one)"
        )
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def execute_sql(state: AgentState) -> dict:
    """Run the approved SQL on a read-only connection."""
    statements = [s.strip() for s in state["sql_query"].split(";") if s.strip()]
    results = []
    connection = connect_read_only()
    try:
        for statement in statements:
            cursor = connection.execute(statement)
            columns = [d[0] for d in cursor.description or []]
            rows = [dict(zip(columns, row)) for row in cursor.fetchmany(100)]
            results.append({"sql": statement, "rows": rows})
    except sqlite3.Error as error:
        return {"error": f"SQL Execution Error: {error}", "query_result": ""}
    finally:
        connection.close()

    if not any(r["rows"] for r in results):
        return {"error": "", "query_result": "No results found."}
    if len(results) == 1:
        return {"error": "", "query_result": json.dumps(results[0]["rows"], indent=2)}
    return {"error": "", "query_result": json.dumps(results, indent=2)}


def error_agent(state: AgentState) -> dict:
    """Ask the model to fix SQL that failed. The fix goes back to a person for approval."""
    prompt = f"""The following SQL query failed with an error. Please fix it.

{SCHEMA_INFO}

Original question: {state["question"]}
Failed SQL query: {state["sql_query"]}
Error: {state["error"]}

Write a corrected SQLite query that only reads data. In sql_notes, say what was wrong."""

    draft = llm.chat(
        prompt, system=AGENT_CONFIGS["error_agent"]["system_prompt"], schema=SqlDraft
    ).data
    return {
        "sql_query": clean_sql(draft.sql_query),
        "sql_reason": draft.sql_notes,
        "error": "",
        "iteration": state.get("iteration", 0) + 1,
    }


def analysis_agent(state: AgentState) -> dict:
    """Explain the rows in plain words."""
    if state.get("error"):
        return {
            "final_answer": "Sorry, I could not write SQL that works for this question. "
            f"The last error was: {state['error']}"
        }
    prompt = f"""Original question: {state["question"]}

SQL query used: {state["sql_query"]}

Query results:
{state["query_result"]}

Give a clear, short answer to the original question based only on these results.
If the results contain numbers, present them clearly.
If there are several queries, answer each part of the question in its own bullet point."""

    reply = llm.chat(prompt, system=AGENT_CONFIGS["analysis_agent"]["system_prompt"])
    return {"final_answer": reply.text.strip()}


def decide_graph_need(state: AgentState) -> dict:
    """Ask the model if a chart helps, which kind, and which two columns to plot."""
    try:
        rows = json.loads(state.get("query_result") or "null")
    except json.JSONDecodeError:
        rows = None
    if not isinstance(rows, list) or len(rows) < 2 or "rows" in rows[0]:
        return {"needs_graph": False, "graph_type": "none", "graph_reason": "Fewer than two rows to plot."}

    prompt = f"""Would a chart help the user understand these results?

Question: {state["question"]}
Columns: {list(rows[0])}
First rows: {json.dumps(rows[:5])}

Use a line chart for trends over time, a bar chart to compare groups, a pie chart for shares
of a whole, and a scatter plot for two numbers. A single number needs no chart.
Pick x_column and y_column from the columns above. y_column must hold numbers."""

    plan = llm.chat(
        prompt, system=AGENT_CONFIGS["chart_agent"]["system_prompt"], schema=ChartPlan
    ).data
    return {
        "needs_graph": plan.needs_graph and plan.graph_type != "none",
        "graph_type": plan.graph_type,
        "x_column": plan.x_column,
        "y_column": plan.y_column,
        "graph_reason": plan.reason,
    }


def make_chart(rows: list[dict], kind: str, x: str, y: str, title: str):
    """Draw a chart with fixed code. The model only picks the kind and the columns."""
    frame = pd.DataFrame(rows).head(20)
    if x not in frame.columns or y not in frame.columns:
        raise ValueError(f"Unknown column: {x!r} or {y!r}")
    if kind == "pie":
        return px.pie(frame, names=x, values=y, title=title)
    draw = {"bar": px.bar, "line": px.line, "scatter": px.scatter}[kind]
    return draw(frame, x=x, y=y, title=title)


def draw_chart(state: AgentState) -> dict:
    rows = json.loads(state["query_result"])
    try:
        figure = make_chart(
            rows, state["graph_type"], state["x_column"], state["y_column"], state["question"]
        )
    except (ValueError, KeyError) as error:
        return {"graph_json": "", "graph_reason": f"No chart: {error}"}
    return {"graph_json": figure.to_json()}


def check_scope(state: AgentState) -> str:
    return "in_scope" if state.get("is_in_scope") else "out_of_scope"


def check_approval(state: AgentState) -> str:
    return "approved" if state.get("approved") else "rejected"


def should_retry(state: AgentState) -> str:
    if not state.get("error"):
        return "success"
    return "retry" if state.get("iteration", 0) < MAX_ATTEMPTS else "give_up"


def should_generate_graph(state: AgentState) -> str:
    return "draw_chart" if state.get("needs_graph") else "skip_graph"


def create_text2sql_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("guardrails_agent", guardrails_agent)
    workflow.add_node("find_examples", find_examples)
    workflow.add_node("sql_agent", sql_agent)
    workflow.add_node("approve_sql", approve_sql)
    workflow.add_node("execute_sql", execute_sql)
    workflow.add_node("error_agent", error_agent)
    workflow.add_node("analysis_agent", analysis_agent)
    workflow.add_node("decide_graph_need", decide_graph_need)
    workflow.add_node("draw_chart", draw_chart)

    workflow.set_entry_point("guardrails_agent")
    workflow.add_conditional_edges(
        "guardrails_agent", check_scope, {"in_scope": "find_examples", "out_of_scope": END}
    )
    workflow.add_edge("find_examples", "sql_agent")
    workflow.add_edge("sql_agent", "approve_sql")
    workflow.add_conditional_edges(
        "approve_sql", check_approval, {"approved": "execute_sql", "rejected": END}
    )
    workflow.add_conditional_edges(
        "execute_sql",
        should_retry,
        {"success": "analysis_agent", "retry": "error_agent", "give_up": "analysis_agent"},
    )
    workflow.add_edge("error_agent", "approve_sql")
    workflow.add_edge("analysis_agent", "decide_graph_need")
    workflow.add_conditional_edges(
        "decide_graph_need", should_generate_graph, {"draw_chart": "draw_chart", "skip_graph": END}
    )
    workflow.add_edge("draw_chart", END)

    return workflow.compile(checkpointer=InMemorySaver())


text2sql_graph = create_text2sql_graph()
NODES = set(text2sql_graph.get_graph().nodes) - {"__start__", "__end__"}


def new_config() -> dict:
    """Each question gets its own thread, so the checkpointer can pause and resume it."""
    return {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 50}


def pending_sql(config: dict) -> dict | None:
    """The SQL waiting for approval, or None when the graph is not paused."""
    snapshot = text2sql_graph.get_state(config)
    return snapshot.interrupts[0].value if snapshot.interrupts else None


def final_state(config: dict) -> dict:
    return text2sql_graph.get_state(config).values


async def stream_steps(graph_input, config: dict):
    """Yield one event when each node starts and one when it ends."""
    async for event in text2sql_graph.astream_events(graph_input, config, version="v2"):
        name = event["name"]
        if name not in NODES or event["metadata"].get("langgraph_node") != name:
            continue
        if event["event"] == "on_chain_start":
            yield {"type": "node_start", "node": name}
        elif event["event"] == "on_chain_end":
            yield {"type": "node_end", "node": name, "output": event["data"].get("output") or {}}


def ask(question: str, approve) -> dict:
    """Run one question. approve(sql) returns True to run the SQL, False to stop."""
    config = new_config()
    graph_input = {"question": question, "iteration": 0}
    for _ in range(MAX_ATTEMPTS + 1):
        text2sql_graph.invoke(graph_input, config)
        pending = pending_sql(config)
        if pending is None:
            break
        graph_input = Command(resume=approve(pending["sql"]))
    return final_state(config)


def approve_in_terminal(sql: str) -> bool:
    print(f"\nThe agent wants to run this SQL:\n\n{sql}\n")
    return input("Run it? [y/N] ").strip().lower() in ("y", "yes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the e-commerce database one question.")
    parser.add_argument("question")
    parser.add_argument("--yes", action="store_true", help="run the SQL without asking first")
    args = parser.parse_args()

    approve = (lambda sql: True) if args.yes else approve_in_terminal
    try:
        connect_read_only().close()
        result = ask(args.question, approve)
    except (FileNotFoundError, llm.SetupError) as error:
        raise SystemExit(error) from None
    if result.get("sql_query"):
        print(f"SQL: {result['sql_query']}")
    print(f"Answer: {result.get('final_answer', '')}")
    print(f"Model calls: {llm.METER.calls}, about ${llm.METER.cost_usd:.4f}")


if __name__ == "__main__":
    main()
