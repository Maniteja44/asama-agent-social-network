from __future__ import annotations

import argparse
import json
import sys

from hw_assistant.assistant import DEMO_LINUX_FIXTURES, HardwareQAAssistant
from hw_assistant.tools import SystemToolExecutor


def main() -> int:
    parser = argparse.ArgumentParser(description="Linux Hardware Q&A Assistant")
    parser.add_argument("--demo", action="store_true", help="Run using simulated Linux laptop hardware outputs")
    parser.add_argument("--ask", type=str, default=None, help="Ask a single question and print JSON or text")
    parser.add_argument("--json", action="store_true", help="Output structured JSON response")
    args = parser.parse_args()

    executor = SystemToolExecutor(fixtures=DEMO_LINUX_FIXTURES if args.demo else None)
    assistant = HardwareQAAssistant(executor=executor)

    if args.ask:
        res = assistant.ask(args.ask)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[{res['source']} / {res['tool_selection_mode']}] {res['answer']}")
        return 0

    print("Linux Hardware Q&A Assistant (type 'exit' to quit)")
    if args.demo:
        print("[Demo mode active with simulated Linux hardware fixtures]")
    print(f"Available tools: {', '.join(assistant.available_tools.keys()) or 'none'}\n")

    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        res = assistant.ask(q)
        print(f"Assistant [{res['tool_selection_mode']}]> {res['answer']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
