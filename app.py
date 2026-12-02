"""Chainlit chat for the Text-to-SQL agent. Every SQL query waits for your Approve or Reject click."""

import json

import chainlit as cl
import plotly.graph_objects as go
from langgraph.types import Command

from text2sql_agent import MAX_ATTEMPTS, final_state, new_config, pending_sql, stream_steps

STEP_NAMES = {
    "guardrails_agent": "🛡️ Guardrails Check",
    "find_examples": "📚 Find Checked Examples",
    "sql_agent": "📝 Generate SQL Query",
    "approve_sql": "✋ Wait for Approval",
    "execute_sql": "⚙️ Execute SQL Query",
    "error_agent": "🔧 Handle Error",
    "analysis_agent": "💬 Generate Answer",
    "decide_graph_need": "📊 Decide Graph Need",
    "draw_chart": "📈 Draw Chart",
}

WELCOME = """👋 Welcome to the Text2SQL E-commerce Assistant!

Ask a question about orders, customers, products, payments, reviews or sellers.
I write the SQL, show it to you, and run it only after you click **Approve**.

**Example questions:**
- How many orders were delivered?
- What are the top 5 product categories by sales?
- What's the average review score?
- Which sellers have the most orders?"""


def describe(node: str, output: dict) -> str:
    if node == "guardrails_agent":
        status = "✅ In Scope" if output.get("is_in_scope") else "❌ Out of Scope"
        return f"**Status:** {status}\n**Reasoning:** {output.get('guardrails_reason', '')}"
    if node == "find_examples":
        found = output.get("examples", [])
        return "\n".join(f"- {e['question']}" for e in found) or "No checked example matched."
    if node in ("sql_agent", "error_agent"):
        return f"**Reasoning:** {output.get('sql_reason', '')}\n\n```sql\n{output.get('sql_query', '')}\n```"
    if node == "approve_sql":
        return "✅ Approved" if output.get("approved") else "❌ Rejected"
    if node == "execute_sql":
        if output.get("error"):
            return f"❌ **Error:**\n```\n{output['error']}\n```"
        return f"**Query Results:**\n```json\n{output.get('query_result', '')[:500]}\n```"
    if node == "analysis_agent":
        return output.get("final_answer", "")
    if node == "decide_graph_need":
        if output.get("needs_graph"):
            return f"✅ **{output['graph_type'].title()} chart**\n**Reasoning:** {output.get('graph_reason', '')}"
        return f"ℹ️ No chart needed.\n**Reasoning:** {output.get('graph_reason', '')}"
    if node == "draw_chart":
        return "✅ Chart drawn" if output.get("graph_json") else f"⚠️ {output.get('graph_reason', '')}"
    return ""


async def show_steps(graph_input, config: dict, parent: cl.Step) -> None:
    steps = {}
    async for event in stream_steps(graph_input, config):
        node = event["node"]
        if event["type"] == "node_start":
            steps[node] = cl.Step(name=STEP_NAMES.get(node, node), type="tool", parent_id=parent.id)
            await steps[node].send()
        elif node in steps:
            steps[node].output = describe(node, event["output"])
            await steps[node].update()


async def ask_for_approval(pending: dict) -> bool:
    answer = await cl.AskActionMessage(
        content=f"I want to run this SQL. It can only read data.\n\n```sql\n{pending['sql']}\n```",
        actions=[
            cl.Action(name="approve", payload={"approved": True}, label="✅ Approve"),
            cl.Action(name="reject", payload={"approved": False}, label="❌ Reject"),
        ],
        timeout=600,
    ).send()
    return bool(answer and answer["payload"].get("approved"))


@cl.on_chat_start
async def start():
    await cl.Message(content=WELCOME).send()


@cl.on_message
async def main(message: cl.Message):
    config = new_config()
    graph_input = {"question": message.content, "iteration": 0}

    for _ in range(MAX_ATTEMPTS + 1):
        async with cl.Step(name="🤖 Agent Workflow", type="llm") as workflow_step:
            try:
                await show_steps(graph_input, config, workflow_step)
            except Exception as error:
                workflow_step.output = f"❌ **Error:** {error}"
                await cl.Message(content=f"❌ {error}").send()
                return
        pending = pending_sql(config)
        if pending is None:
            break
        graph_input = Command(resume=await ask_for_approval(pending))

    result = final_state(config)
    answer = result.get("final_answer", "")
    if result.get("approved") and result.get("sql_query"):
        answer = f"**SQL Query:**\n```sql\n{result['sql_query']}\n```\n\n**Answer:**\n{answer}"
    await cl.Message(content=answer).send()

    if result.get("graph_json"):
        chart = cl.Plotly(
            name="chart", figure=go.Figure(json.loads(result["graph_json"])), display="inline"
        )
        await cl.Message(content="📊 Hover over the chart for details.", elements=[chart]).send()
