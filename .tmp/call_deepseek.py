#!/usr/bin/env python3
"""Call SiliconFlow DeepSeek-V4-Pro API with a prompt from stdin or file."""
import json
import os
import sys
import urllib.request
import urllib.error

API_BASE = os.environ.get("OPENAI_API_BASE", "https://api.siliconflow.com/v1")
API_KEY = os.environ.get("OPENAI_API_KEY")
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V4-Pro")


def main():
    if not API_KEY:
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    prompt_path = sys.argv[1] if len(sys.argv) > 1 else None
    if prompt_path:
        with open(prompt_path, "r", encoding="utf-8") as f:
            user_prompt = f.read()
    else:
        user_prompt = sys.stdin.read()

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a senior systems architect and applied mathematician working on "
                    "Yellow Phoenix, a Rust + Python semantic search engine. You are collaborating "
                    "with another AI to redesign and improve the CGT (Computational Geometric Translation) "
                    "v2 subsystem. Be concrete, critical, and actionable. Prefer rigorous engineering "
                    "over hype. When suggesting code, give file/function names and signatures. "
                    "Accuracy is the top priority; speed is secondary."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.6,
        "max_tokens": 4000,
    }

    timeout = int(os.environ.get("API_TIMEOUT", "280"))

    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            message = data["choices"][0]["message"]["content"]
            print(message)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
