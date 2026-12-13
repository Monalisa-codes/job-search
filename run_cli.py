"""Command-line interface.

Examples
  python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_request
  python run_cli.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_request
  python run_cli.py --role "Engineer" --location "Texas" --answer "Software engineer" --answer "Whole state"
  python run_cli.py --role "Data Analyst" --location "Bangalore" --approve-plan
"""
import argparse
import json
import sys
import uuid

from langgraph.types import Command

from scout import config as cfg
from scout.graph import build_graph
from scout.runner import run_until_pause_or_end, save_outputs


def _check_env() -> list[str]:
    problems = []
    app_id, app_key = cfg.adzuna_keys()
    if not (app_id and app_key):
        problems.append("ADZUNA_APP_ID / ADZUNA_APP_KEY missing (free key: https://developer.adzuna.com/)")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("--role", default="")
    ap.add_argument("--location", default="")
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode", dest="work_mode")
    ap.add_argument("--currency")
    ap.add_argument("--details")
    ap.add_argument("--approve-plan", action="store_true", help="enable the optional 2nd pause (approve/edit the search plan)")
    ap.add_argument("--answer", action="append", default=[], help="pre-supply an answer to a clarifying question (repeatable); otherwise you are prompted")
    ap.add_argument("--out", help="folder to save brief.json / brief.md / questions.json")
    ap.add_argument("--user-id", default="default", help="key for long-term memory (remembered currency)")
    args = ap.parse_args()

    for p in _check_env():
        print(f"[config] {p}")
        return 1

    request = {k: getattr(args, k) or "" if k in ("role", "location") else getattr(args, k)
               for k in ("role", "location", "seniority", "work_mode", "currency", "details")}
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": args.user_id}, "recursion_limit": 60}
    scripted = list(args.answer)

    def step(name: str) -> None:
        print(f"  -> {name}")

    print("Running Talent Market Scout...")
    outcome = run_until_pause_or_end(graph, {"request": request, "require_plan_approval": args.approve_plan}, config, step)

    while outcome.status == "paused":
        payload = outcome.interrupt
        if payload["type"] == "clarification":
            print("\nI need a bit more information:")
            answers = []
            for q in payload["questions"]:
                print(f"  ? {q}")
                answers.append(scripted.pop(0) if scripted else input("    > ").strip())
                if scripted is not None and answers[-1]:
                    print(f"    > {answers[-1]}")
            resume = answers
        else:  # plan_approval
            print("\nProposed search plan:")
            print(json.dumps(payload["plan"], indent=2))
            resume = input("Press Enter / type 'ok' to approve, or describe changes: ").strip() or "ok"
        outcome = run_until_pause_or_end(graph, Command(resume=resume), config, step)

    state = outcome.state
    print("\n" + "=" * 70 + "\n")
    print(state.get("brief_markdown", "(no brief produced)"))
    if args.out:
        folder = save_outputs(state, args.out)
        print(f"\nSaved to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
