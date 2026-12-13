"""Helpers to drive the graph: run until it pauses or finishes, resume, and save outputs.

Used by both the CLI and the Streamlit UI so pause/resume logic lives in one place.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass
class RunOutcome:
    status: str  # "paused" | "done"
    interrupt: Optional[dict] = None  # payload passed to interrupt(): questions or plan
    state: dict = field(default_factory=dict)  # latest graph state values
    steps: list[str] = field(default_factory=list)  # node names executed, in order


def run_until_pause_or_end(graph, graph_input, config: dict, on_step: Callable[[str], None] | None = None) -> RunOutcome:
    """graph_input is the initial state dict, or Command(resume=...) to continue a paused run."""
    steps: list[str] = []
    for chunk in graph.stream(graph_input, config, stream_mode="updates"):
        for node in chunk:
            if node != "__interrupt__":
                steps.append(node)
                if on_step:
                    on_step(node)
    snap = graph.get_state(config)
    pending = [i for t in snap.tasks for i in getattr(t, "interrupts", ())]
    if pending:
        return RunOutcome("paused", pending[0].value, dict(snap.values), steps)
    return RunOutcome("done", None, dict(snap.values), steps)


def save_outputs(state: dict, out_dir: str | Path) -> Path:
    """Write brief.json, brief.md and questions.json (the format the assessment asks for)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(state.get("brief", {}), indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(state.get("brief_markdown", ""), encoding="utf-8")
    (out / "questions.json").write_text(
        json.dumps(state.get("qa_log", []), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "fetch_log.txt").write_text("\n".join(state.get("fetch_log", [])), encoding="utf-8")
    return out
