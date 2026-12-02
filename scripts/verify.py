"""The paid proof: run every notebook and listed script on real models, and record the cost."""

# Copied from curriculum/workshop-kit. Edit it there, then sync it.
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "docs" / "runs"
CAP_USD = 1.00
SECRET = re.compile(r"sk-ant-[\w-]{10,}|sk-or-v1-\w{10,}")


def plan() -> tuple[list[Path], list[dict]]:
    path = ROOT / "scripts" / "verify.toml"
    settings = tomllib.loads(path.read_text()) if path.exists() else {}
    if "notebooks" in settings:
        books = [ROOT / name for name in settings["notebooks"]]
    else:
        books = sorted(
            p for p in ROOT.rglob("*.ipynb")
            if not {".venv", ".ipynb_checkpoints"} & set(p.parts)
        )
    return books, settings.get("run", [])


def tidy(text: str) -> str:
    """Saved output must not carry a key or a path from one computer."""
    text = SECRET.sub("<key>", text)
    return text.replace(str(ROOT), ".").replace(str(Path.home()), "~")


def run_notebook(path: Path, meter: Path) -> str:
    import nbformat
    from nbclient import NotebookClient

    book = nbformat.read(path, as_version=4)
    client = NotebookClient(
        book, timeout=600, kernel_name="python3", record_timing=False,
        resources={"metadata": {"path": str(path.parent)}},
    )
    try:
        client.execute()
    except Exception as error:  # the report must hold any failure, then move on
        return tidy(str(error))[-3000:]
    models = sorted({row["model"] for row in rows(meter)})
    book.metadata["lwp"] = {"verified": {"date": str(datetime.date.today()), "models": models}}
    path.write_text(tidy(nbformat.writes(book)) + "\n")
    return ""


def run_script(step: dict) -> str:
    try:
        done = subprocess.run(
            step["command"], cwd=ROOT / step.get("cwd", "."), input=step.get("stdin", ""),
            capture_output=True, text=True, timeout=step.get("timeout", 300),
        )
    except subprocess.TimeoutExpired:
        return "timed out"
    output = done.stdout + done.stderr
    if done.returncode != 0:
        return tidy(output)[-3000:]
    wanted = step.get("expect")
    if wanted and not re.search(wanted, output, re.S):
        return tidy(f"output does not match {wanted!r}\n{output}")[-3000:]
    return ""


def rows(meter: Path) -> list[dict]:
    return [json.loads(line) for line in meter.read_text().splitlines()] if meter.exists() else []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="one notebook or script name")
    wanted = parser.parse_args().only
    books, scripts = plan()
    jobs = [(str(p.relative_to(ROOT)).removesuffix(".ipynb"), p) for p in books]
    jobs += [(step["name"], step) for step in scripts]
    if wanted:
        jobs = [j for j in jobs if wanted.removesuffix(".ipynb") == j[0]]
    if not jobs:
        print("verify: nothing to run")
        return 1
    RUNS.mkdir(parents=True, exist_ok=True)
    spent, failed = 0.0, []
    for name, job in jobs:
        if spent >= CAP_USD:
            failed.append(f"{name} (spend cap)")
            continue
        with tempfile.TemporaryDirectory() as folder:
            meter = Path(folder) / "meter.jsonl"
            os.environ |= {"LWP_METER_FILE": str(meter), "SPEND_CAP_USD": f"{CAP_USD - spent:.4f}"}
            os.environ["PYTHONPATH"] = str(ROOT)
            error = run_script(job) if isinstance(job, dict) else run_notebook(job, meter)
            used = rows(meter)
        cost = sum(row["cost_usd"] for row in used)
        spent += cost
        record = {
            "name": name, "ok": not error, "date": str(datetime.date.today()),
            "models": sorted({row["model"] for row in used}), "calls": len(used),
            "cost_usd": round(cost, 6), "error": error,
        }
        (RUNS / f"{name.replace('/', '-')}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"{'ok  ' if not error else 'FAIL'} {name}: {len(used)} calls, ${cost:.4f}", flush=True)
        if error:
            print(error, flush=True)
            failed.append(name)
    print(f"verify: {len(jobs) - len(failed)} of {len(jobs)} passed, ${spent:.4f} spent")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
