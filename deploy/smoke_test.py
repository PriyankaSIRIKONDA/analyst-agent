"""Check a deployed API before it gets traffic: ready, page served, one real question answered.

    python deploy/smoke_test.py https://candidate---analyst-agent-xyz.a.run.app

Standard library only. Exit code 1 on the first failure. SMOKE_API_KEY is sent if it is set
(a server without PUBLIC_DEMO needs it).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

QUESTION = "How many customers live in Germany?"
EXPECTED = "70"


def call(url: str, body: dict | None = None, timeout: float = 90) -> tuple[int, str]:
    headers = {"Content-Type": "application/json"}
    if os.getenv("SMOKE_API_KEY"):
        headers["X-API-Key"] = os.environ["SMOKE_API_KEY"]
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    base = argv[0].rstrip("/")
    for _attempt in range(10):  # a cold start can take a while
        try:
            status, text = call(f"{base}/ready", timeout=30)
        except OSError as exc:
            status, text = 0, str(exc)
        if status == 200:
            break
        time.sleep(3)
    print(f"/ready {status}: {text[:300]}")
    if status != 200:
        return 1
    status, text = call(f"{base}/")
    print(f"/ {status}")
    if status != 200 or "Ask your business data" not in text:
        return 1
    status, text = call(f"{base}/ask", {"question": QUESTION})
    print(f"/ask {status}: {text[:500]}")
    if status != 200:
        return 1
    body = json.loads(text)
    if EXPECTED not in json.dumps(body["rows"]):
        print(f"wrong answer: expected {EXPECTED} in the rows")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
