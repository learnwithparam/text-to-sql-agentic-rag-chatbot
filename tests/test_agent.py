"""Offline tests. A fake llm.chat stands in for the model, so no key is needed."""

import asyncio
import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
import sample_data  # noqa: E402

FOLDER = tempfile.mkdtemp()
SAMPLE = str(sample_data.build(os.path.join(FOLDER, "sample.db")))
os.environ["DB_PATH"] = SAMPLE

import text2sql_agent as agent  # noqa: E402

agent.DB_PATH = SAMPLE


BY_STATUS = "SELECT order_status, COUNT(*) AS orders FROM orders GROUP BY order_status;"


class FakeModel:
    """Answers each schema with a fixed object and records every prompt."""

    def __init__(self, sql=BY_STATUS, fix=None):
        self.sql, self.fix, self.prompts = sql, fix, []

    def chat(self, prompt=None, *, schema=None, **_):
        self.prompts.append(prompt)
        if schema is agent.ScopeCheck:
            greeting = "hello" in prompt.lower().split("user question:")[-1]
            data = agent.ScopeCheck(is_in_scope=not greeting, is_greeting=greeting, reason="test")
        elif schema is agent.SqlDraft:
            sql = self.fix if "failed" in prompt and self.fix else self.sql
            data = agent.SqlDraft(sql_notes="test", sql_query=sql)
        elif schema is agent.ChartPlan:
            data = agent.ChartPlan(
                needs_graph=True, graph_type="bar", x_column="order_status", y_column="orders", reason="test"
            )
        else:
            return llm.Reply("There are 6 delivered orders.", [], {})
        return llm.Reply(data.model_dump_json(), [], {}, data)


class AgentTest(unittest.TestCase):
    def run_with(self, model, question, approve):
        with mock.patch.object(llm, "chat", model.chat):
            return agent.ask(question, approve)

    def test_read_only_connection_refuses_writes(self):
        connection = agent.connect_read_only(SAMPLE)
        with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
            connection.execute("DELETE FROM orders")
        connection.close()
        with sqlite3.connect(SAMPLE) as check:
            self.assertEqual(check.execute("SELECT COUNT(*) FROM orders").fetchone()[0], 8)

    def test_missing_database_gives_a_clear_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "make setup-data"):
            agent.connect_read_only(os.path.join(FOLDER, "missing.db"))
        self.assertFalse(os.path.exists(os.path.join(FOLDER, "missing.db")))

    def test_checked_queries_run_and_return_rows(self):
        connection = agent.connect_read_only(SAMPLE)
        for example in agent.CHECKED_QUERIES:
            with self.subTest(example["question"]):
                self.assertTrue(connection.execute(example["sql"]).fetchall())
        connection.close()

    def test_keywords_find_the_right_example(self):
        found = agent.match_examples("How many orders were delivered last year?")
        self.assertEqual(found[0]["question"], "How many orders were delivered?")
        self.assertEqual(agent.match_examples("What is the capital of France?"), [])

    def test_examples_reach_the_sql_prompt(self):
        model = FakeModel()
        self.run_with(model, "How many orders were delivered?", lambda sql: True)
        sql_prompt = next(p for p in model.prompts if "Convert the following question" in p)
        self.assertIn("WHERE order_status = 'delivered'", sql_prompt)

    def test_approved_sql_runs_and_draws_a_chart(self):
        seen = []
        result = self.run_with(FakeModel(), "Orders by status?", lambda sql: seen.append(sql) or True)
        self.assertEqual(len(seen), 1)
        self.assertIn('"order_status": "delivered"', result["query_result"])
        self.assertEqual(json.loads(result["graph_json"])["data"][0]["type"], "bar")

    def test_rejected_sql_never_runs(self):
        model = FakeModel(sql="SELECT * FROM orders;")
        with mock.patch.object(agent, "execute_sql", side_effect=AssertionError("ran")):
            result = self.run_with(model, "Show orders", lambda sql: False)
        self.assertEqual(result["final_answer"], agent.REJECTED)
        self.assertNotIn("query_result", result)

    def test_write_sql_fails_even_when_approved(self):
        model = FakeModel(sql="DELETE FROM orders;", fix="SELECT COUNT(*) AS orders FROM orders;")
        seen = []
        result = self.run_with(model, "Remove the orders", lambda sql: seen.append(sql) or True)
        self.assertEqual(seen, ["DELETE FROM orders;", "SELECT COUNT(*) AS orders FROM orders;"])
        self.assertIn('"orders": 8', result["query_result"])

    def test_retries_stop_after_max_attempts(self):
        model = FakeModel(sql="SELECT nope FROM orders;", fix="SELECT nope FROM orders;")
        seen = []
        result = self.run_with(model, "Broken", lambda sql: seen.append(sql) or True)
        self.assertEqual(len(seen), agent.MAX_ATTEMPTS)
        self.assertIn("could not write SQL", result["final_answer"])

    def test_command_line_runs_with_the_yes_flag(self):
        argv = ["text2sql_agent.py", "--yes", "How many orders were delivered?"]
        output = io.StringIO()
        with mock.patch.object(sys, "argv", argv), mock.patch.object(llm, "chat", FakeModel().chat):
            with contextlib.redirect_stdout(output):
                agent.main()
        self.assertRegex(output.getvalue(), r"SQL: SELECT .*\nAnswer: There are 6 delivered orders")

    def test_greeting_skips_sql(self):
        result = self.run_with(FakeModel(), "Hello there!", lambda sql: self.fail("asked"))
        self.assertEqual(result["final_answer"], agent.GREETING)

    def test_chart_refuses_unknown_columns(self):
        with self.assertRaises(ValueError):
            agent.make_chart([{"a": 1}], "bar", "a", "__import__", "t")

    def test_stream_pauses_then_resumes(self):
        async def run():
            config = agent.new_config()
            start = {"question": "Orders by status?", "iteration": 0}
            first = [e async for e in agent.stream_steps(start, config)]
            pending = agent.pending_sql(config)
            second = [e async for e in agent.stream_steps(agent.Command(resume=True), config)]
            return first, pending, second, agent.pending_sql(config)

        with mock.patch.object(llm, "chat", FakeModel().chat):
            first, pending, second, after = asyncio.run(run())
        ended = [e["node"] for e in first if e["type"] == "node_end"]
        self.assertEqual(ended, ["guardrails_agent", "find_examples", "sql_agent"])
        self.assertIn("SELECT", pending["sql"])
        self.assertIn("execute_sql", [e["node"] for e in second if e["type"] == "node_end"])
        self.assertIsNone(after)


if __name__ == "__main__":
    unittest.main()
