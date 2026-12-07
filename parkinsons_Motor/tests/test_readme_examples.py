"""Run the README's self-contained Python examples so the docs can't silently rot.

Examples that need the training stack (Unsloth, TRL), an LLM API or the network are
skipped; everything that only uses this package must run as written.
"""

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[2] / "README.md"
NEEDS_EXTERNAL = ("unsloth", "trl", "openai", "transformers", ".sync()", "base_url=")


def runnable_examples() -> list[tuple[int, str]]:
    examples = []
    for match in re.finditer(
        r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S
    ):
        code = match.group(1)
        if "parkinsons_Motor" in code and not any(m in code for m in NEEDS_EXTERNAL):
            line = README.read_text(encoding="utf-8")[: match.start()].count("\n") + 1
            examples.append((line, code))
    return examples


EXAMPLES = runnable_examples()


def test_readme_has_a_runnable_example() -> None:
    assert EXAMPLES, "expected at least one self-contained example in README.md"


@pytest.mark.parametrize(
    "code", [c for _, c in EXAMPLES], ids=[f"README.md:L{n}" for n, _ in EXAMPLES]
)
def test_readme_example_runs(code: str) -> None:
    exec(compile(code, str(README), "exec"), {"__name__": "__readme__"})
