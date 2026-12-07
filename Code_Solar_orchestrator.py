"""
Code_Solar_orchestrator.py
A basic tool-calling loop using llama3.2 via Ollama + the tools defined
in Code_Solar_Tools.py. This is a stepping-stone test to see how well a plain
(non-fine-tuned) model can pick and use tools on its own, before moving
to a fine-tuned model as described in the playbook.

Usage:
    python orchestrator.py
"""

import json
import ollama
from Code_Solar_Tools import TOOL_SCHEMAS, execute_tool

CHAT_MODEL = "llama3.2"
MAX_TOOL_ROUNDS = 3

SYSTEM_PROMPT = """You are SolarCore, an assistant for solar power plants only.
You have access to tools for looking up generation data, alarms, work orders,
and documents, plus a calculator for performance ratio (PR).
Rules:
- Use a tool whenever the question needs real plant data, alarms, work orders, or a PR calculation.
- Never guess numbers you could look up with a tool.
- If a question is unrelated to solar plants, politely refuse and do not call any tool.
- Be concise and factual in your final answer.
"""


def run(question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for round_num in range(MAX_TOOL_ROUNDS):
        response = ollama.chat(model=CHAT_MODEL, messages=messages, tools=TOOL_SCHEMAS)
        msg = response["message"]
        messages.append(msg)

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            # No tool requested -> this is the final answer
            return msg.get("content", "").strip()

        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            # Ollama may hand back arguments as a dict already, or as a JSON string
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}

            print(f"  [tool call] {name}({args})")
            result = execute_tool(name, args)

            messages.append({
                "role": "tool",
                "content": result,
            })

    return "Reached max tool-call rounds without a final answer."


def main():
    print("SolarCore Orchestrator (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        answer = run(question)
        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    main()