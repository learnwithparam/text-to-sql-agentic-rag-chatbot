"""The one offline gate for a workshop repo: plain English, one model file, a page that matches."""

# Copied from curriculum/workshop-kit. Edit it there, then sync it.
import ast
import fnmatch
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

GRADE = 6
EM_DASH = chr(0x2014)
LONGEST_SENTENCE = 25
LONGEST_PARAGRAPH = 5
HARD_WORDS = {
    "utilize": "use", "utilise": "use", "facilitate": "help", "commence": "start",
    "terminate": "end or stop", "subsequently": "then", "approximately": "about",
    "sufficient": "enough", "prior to": "before", "in order to": "to", "numerous": "many",
    "obtain": "get", "endeavor": "try", "ascertain": "find out", "thereby": "so", "hence": "so",
    "thus": "so", "whereas": "while", "e.g.": "for example", "i.e.": "that is",
    "etc.": "the full list", "via": "through or with", "paradigm": "way of working",
    "robust": "strong, or say what it survives", "in terms of": "a plainer phrase",
    "it is worth noting": "nothing", "basically": "nothing", "simply": "nothing",
    "obviously": "nothing", "just": "nothing",
}
SECTIONS = [
    "Objective", "Who it is for", "Before you start", "Run it", "The picture", "Lessons",
    "Switch provider", "Where to go next",
]
MODEL_ID = re.compile(
    r"\b(claude-(?:opus|sonnet|haiku|fable|\d)[\w.-]*|gpt-\d[\w.-]*|gemini-\d[\w.-]*"
    r"|text-embedding-[\w-]+|nemotron-[\w.-]+)",
    re.I,
)
SDK_IMPORT = re.compile(
    r"^\s*(?:from|import)\s+(openai|anthropic|google\.genai|google\.generativeai)\b"
    r"|^\s*from\s+litellm\s+import\s+[^\n]*\b(?:a?completion|a?embedding)\b"
    r"|\blitellm\.(?:a?completion|a?embedding)\(",
    re.M,
)
SAMPLING = re.compile(r"\btemperature\s*=\s*[\d.]|[\"']temperature[\"']\s*:\s*[\d.]")
SECRET = re.compile(r"sk-ant-[\w-]{20,}|sk-or-v1-[0-9a-f]{20,}|AIza[\w-]{30,}")
ENV_READ = re.compile(
    r"(?:getenv|environ\.get|environ\.setdefault)\(\s*[\"']([A-Z][A-Z0-9_]+)[\"']"
    r"|environ\[\s*[\"']([A-Z][A-Z0-9_]+)[\"']\s*\](?!\s*=[^=])"
)
COMPOSE_READ = re.compile(r"\$\{([A-Z][A-Z0-9_]+)(?=[}:?-])")
ENV_LINE = re.compile(r"^\s*(#\s*)?([A-Z][A-Z0-9_]+)=(.*)$")
# Settings a library reads on its own, and settings only the gate or the computer sets.
LIBRARY_SETTINGS = re.compile(r"(_API_KEY|_API_BASE|_BASE_URL)$|^(LANGFUSE|LANGCHAIN|LANGSMITH)_")
NOT_SETTINGS = {"LWP_METER_FILE", "HOME", "PATH", "CI", "PWD", "USER", "SHELL", "UV", "VIRTUAL_ENV"}


def repo_files(root: Path) -> list[Path]:
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True, text=True,
    )
    if listed.returncode == 0:
        found = [root / line for line in listed.stdout.splitlines()]
    else:
        skip = {".venv", ".git", "node_modules", "__pycache__"}
        found = [p for p in root.rglob("*") if not skip & set(p.relative_to(root).parts)]
    settings = root / "scripts" / "check.toml"
    excluded = tomllib.loads(settings.read_text()).get("exclude", []) if settings.exists() else []
    return sorted(
        p for p in found
        if p.is_file() and not any(fnmatch.fnmatch(str(p.relative_to(root)), e) for e in excluded)
    )


def split_fences(markdown: str):
    """Yield (line, is_code). A block closes only on a fence as long as the one that opened it."""
    open_fence = ""
    for line in markdown.split("\n"):
        found = re.match(r"`{3,}", line.strip())
        fence = found.group(0) if found else ""
        was_open = open_fence
        if not open_fence:
            open_fence = fence
        elif len(fence) >= len(open_fence):
            open_fence = ""
        yield line, bool(fence or was_open or open_fence)


def prose_of(markdown: str) -> str:
    """Only the lines a person reads as sentences."""
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    kept = [
        line for line, code in split_fences(markdown)
        if not code and not re.match(r"\s*(#|\||<|!\[|Expect:)", line)
    ]
    text = re.sub(r"`[^`\n]*`", "it", "\n".join(kept))
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).replace("**", "")


def sentences_of(prose: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n|\n\s*(?:[-*]|\d+[.)])\s", prose)
    found = (s for p in paragraphs for s in re.split(r"(?<=[.!?:])\s+", p))
    return [t for t in (" ".join(s.split()) for s in found) if t]


def words_of(sentence: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]*", sentence)


def syllables_in(word: str) -> int:
    trimmed = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word.lower())
    return max(1, len(re.findall(r"[aeiouy]{1,2}", trimmed)))


def reading_grade(sentences: list[str]) -> float:
    words = [w for s in sentences for w in words_of(s)]
    if not sentences or not words:
        return 0.0
    syllables = sum(syllables_in(w) for w in words)
    return 0.39 * len(words) / len(sentences) + 11.8 * syllables / len(words) - 15.59


def paragraphs_of(markdown: str) -> list[str]:
    blocks, current = [], []
    for line, code in split_fences(markdown):
        text = line.strip()
        breaks = code or not text or text.startswith(("#", "|"))
        if breaks or re.match(r"([-*]\s|\d+[.)]\s|\*\*[^*]+:\*\*)", text):
            if current:
                blocks.append(" ".join(current))
            current = [] if breaks else [text]
        else:
            current.append(text)
    return blocks + ([" ".join(current)] if current else [])


def english_problems(markdown: str) -> list[str]:
    prose = prose_of(markdown)
    sentences = sentences_of(prose)
    visible = "\n".join(line for line, code in split_fences(markdown) if not code)
    spoken = re.sub(r"`[^`\n]*`|\]\([^)]*\)", " ", visible).lower()
    found = [
        f'hard word "{word}": write {better}' for word, better in HARD_WORDS.items()
        if re.search(rf"(?<![a-z-]){re.escape(word)}(?![a-z-])", spoken)
    ]
    found += [
        f'{len(words_of(s))}-word sentence "{s[:60]}..."; split it'
        for s in sentences if len(words_of(s)) > LONGEST_SENTENCE
    ]
    for paragraph in paragraphs_of(markdown):
        if len(sentences_of(re.sub(r"`[^`]*`", "it", paragraph))) > LONGEST_PARAGRAPH:
            found.append(f'paragraph over {LONGEST_PARAGRAPH} sentences: "{paragraph[:50]}..."')
    if len(sentences) >= 5 and reading_grade(sentences) > GRADE:
        longest = sorted(sentences, key=lambda s: reading_grade([s]), reverse=True)[:3]
        found.append(
            f"reading grade {reading_grade(sentences):.1f}, above {GRADE}. Hardest: "
            + " / ".join(s[:60] for s in longest)
        )
    return found


def cells_of(path: Path) -> tuple[dict, list[tuple[str, str, list]]]:
    book = json.loads(path.read_text())
    cells = [
        (c["cell_type"], "".join(c.get("source", "")), c.get("outputs", []))
        for c in book.get("cells", [])
    ]
    return book.get("metadata", {}), cells


def code_problems(code: str) -> list[str]:
    found = []
    if hit := SDK_IMPORT.search(code):
        found.append(f'"{hit.group(0).strip()}": every model call goes through llm.py')
    if SAMPLING.search(code):
        found.append("temperature is sent: current Claude models reject it")
    return found


def field_problems(code: str) -> list[str]:
    """Claude refuses a structured answer with a field named thinking beside a step-by-step prompt."""
    try:
        tree = ast.parse(re.sub(r"^\s*[%!].*$", "", code, flags=re.M))
    except SyntaxError:
        return []
    shapes = (
        node for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and any("BaseModel" in ast.unparse(base) for base in node.bases)
    )
    named = any(
        isinstance(line, ast.AnnAssign) and getattr(line.target, "id", "") == "thinking"
        for shape in shapes for line in shape.body
    )
    return ['a model field named "thinking": Claude can refuse it, so name it "reasoning"'] if named else []


def notebook_problems(path: Path) -> list[str]:
    metadata, cells = cells_of(path)
    code = "\n".join(source for kind, source, _ in cells if kind == "code")
    pages = "\n\n".join(source for kind, source, _ in cells if kind == "markdown")
    found = english_problems(pages) + code_problems(code)
    # one cell at a time: a cell that does not parse must not hide the others
    found += sorted({p for kind, source, _ in cells if kind == "code" for p in field_problems(source)})
    if re.search(r"^\s*[%!]\s*(?:uv\s+)?pip\s", code, re.M):
        found.append("pip install cell: add the package to pyproject.toml instead")
    if re.search(r"(?<![\w.])input\(", code):
        found.append("input() blocks a full run: set the value in the cell")
    outputs = [o for _, _, cell_outputs in cells for o in cell_outputs]
    if outputs and not metadata.get("lwp", {}).get("verified"):
        found.append("saved output without a verify stamp: clear it, or run scripts/verify.py")
    if any(o.get("output_type") == "error" for o in outputs):
        found.append("a saved output is an error")
    if "/Users/" in json.dumps(outputs):
        found.append("a saved output shows a path from one computer")
    return found


def readme_problems(root: Path) -> list[str]:
    path = root / "README.md"
    if not path.exists():
        return ["README.md is missing"]
    parts: dict[str, list[str]] = {}
    current = ""
    for line, code in split_fences(path.read_text()):
        if not code and line.startswith("## "):
            current = line[3:].strip()
        parts.setdefault(current, []).append(line)
    titles = [t for t in parts if t in SECTIONS]
    missing = [t for t in SECTIONS if t not in parts]
    found = [f'README.md: add the "## {t}" section' for t in missing]
    if not missing and titles != SECTIONS:
        found.append("README.md: order the sections as " + ", ".join(SECTIONS))
    needs = {
        "Who it is for": ["Not for you if"],
        "Run it": ["Expect:"],
        "The picture": ["```mermaid", "!["],
    }
    for title, texts in needs.items():
        body = "\n".join(parts.get(title, []))
        found += [f'README.md: "{title}" needs {t}' for t in texts if title in parts and t not in body]
    return found


def link_problems(root: Path, path: Path, markdown: str) -> list[str]:
    links = re.findall(r"!\[[^\]]*\]\(([^)\s]+)|<img[^>]+src=[\"']([^\"']+)", markdown)
    links += [(t, "") for t in re.findall(r"(?<!!)\[[^\]]*\]\(([^)\s#]+)", markdown)]
    found = []
    for target in (a or b for a, b in links):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            if re.match(r"!?https?://images\.unsplash\.com", target):
                found.append(f"hotlinked picture {target[:50]}: save it in the repo")
            continue
        if not (path.parent / target.split("#")[0]).exists():
            found.append(f"link to a missing file: {target}")
    return found


def settings_problems(root: Path, files: list[Path]) -> list[str]:
    path = root / "env.example"
    if not path.exists():
        return ["env.example is missing"]
    listed, found = {}, []
    for line in path.read_text().splitlines():
        if hit := ENV_LINE.match(line):
            commented, key, value = hit.groups()
            listed[key] = value.strip()
            if key.endswith("_API_KEY") and value.strip() and "<" not in value:
                found.append(f"env.example: {key} must be empty")
    read: set[str] = set()
    for source in files:
        if source.suffix in (".py", ".yml", ".yaml", ".toml"):
            text = source.read_text(errors="ignore")
        elif source.suffix == ".ipynb":
            text = "\n".join(s for kind, s, _ in cells_of(source)[1] if kind == "code")
        else:
            continue
        if ".github" in source.parts or source.name in ("check.py", "verify.py"):
            continue
        if source.suffix in (".yml", ".yaml"):
            read |= set(COMPOSE_READ.findall(text))
        read |= {name for groups in ENV_READ.findall(text) for name in groups if name}
    read -= NOT_SETTINGS
    found += [f"env.example: add {name}, the code reads it" for name in sorted(read - listed.keys())]
    found += [
        f"env.example: remove {name}, nothing reads it"
        for name in sorted(listed.keys() - read) if not LIBRARY_SETTINGS.search(name)
    ]
    if "ANTHROPIC_API_KEY" not in listed:
        found.append("env.example: add ANTHROPIC_API_KEY")
    return found


def model_name_problems(path: Path, relative: str, text: str) -> list[str]:
    if relative in ("llm.py", "scripts/check.py"):
        return []
    if relative == "env.example":
        text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    if relative == "README.md":
        text = re.sub(r"^## Switch provider$.*?(?=^## |\Z)", "", text, flags=re.M | re.S)
    if path.suffix == ".ipynb":
        text = "\n".join(source for _, source, _ in cells_of(path)[1])
    hit = MODEL_ID.search(text)
    return [f"model id {hit.group(0)!r}: only llm.py names a model"] if hit else []


def problems(root: Path) -> list[str]:
    files = repo_files(root)
    found = readme_problems(root) + settings_problems(root, files)
    for path in files:
        relative = str(path.relative_to(root))
        if path.suffix in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".db", ".pdf", ".lock"):
            continue
        text = path.read_text(errors="ignore")
        here = []
        if SECRET.search(text):
            here.append("looks like a real key")
        if relative.startswith(("docs/runs/", "tests/fixtures/")):
            found += [f"{relative}: {p}" for p in here]
            continue
        if path.suffix in (".py", ".ipynb", ".md", ".yml", ".yaml", ".toml", ".json", ".sh", ".mjs", ".js") or relative in ("env.example", "Makefile"):
            here += model_name_problems(path, relative, text)
        if path.suffix == ".ipynb":
            here += notebook_problems(path)
            for kind, source, _ in cells_of(path)[1]:
                if kind == "markdown":
                    here += link_problems(root, path, source)
        if path.suffix == ".md":
            here += english_problems(text) + link_problems(root, path, text)
        if path.suffix == ".py" and relative not in ("llm.py", "scripts/check.py"):
            here += code_problems(text) + field_problems(text)
        if path.suffix == ".ipynb":
            text = "\n".join(source for _, source, _ in cells_of(path)[1])
        if path.suffix in (".md", ".py", ".ipynb") and relative != "scripts/check.py" and EM_DASH in text:
            here.append("em dash")
        found += [f"{relative}: {p}" for p in here]
    return found


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    found = problems(target)
    print("\n".join(found) if found else "check: 0 problems")
    if found:
        print(f"check: {len(found)} problems")
    sys.exit(1 if found else 0)
