"""
main.py  -  AutoStream AI Agent CLI (OpenRouter version)
Run:  python main.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from agent.autostream_agent import AutoStreamAgent

BANNER = """
╔══════════════════════════════════════════════════════════╗
║          AutoStream AI Assistant                         ║
║   Automated Video Editing for Content Creators           ║
╠══════════════════════════════════════════════════════════╣
║  Type your message and press Enter.                      ║
║  Commands:  /reset  - start new session                  ║
║             /quit   - exit                               ║
╚══════════════════════════════════════════════════════════╝
"""

def main():
    print(BANNER)

    if not os.getenv("OPENROUTER_API_KEY"):
        print("ERROR: OPENROUTER_API_KEY environment variable not set.")
        print("Set it with:  $env:OPENROUTER_API_KEY='sk-or-v1-...'")
        sys.exit(1)

    agent = AutoStreamAgent()
    print("Agent ready. Say hi!\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "/quit":
            print("Thanks for chatting with AutoStream! Goodbye!")
            break

        if user_input.lower() == "/reset":
            agent.reset()
            print("[Session reset]\n")
            continue

        reply = agent.chat(user_input)
        print(f"\nAutoStream: {reply}\n")

if __name__ == "__main__":
    main()