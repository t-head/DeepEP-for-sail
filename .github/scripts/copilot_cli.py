import json
import os
import re
import subprocess
import sys
import tempfile
import time


def diagnostic_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,80}", value):
        return "unknown"
    tokens = (os.environ.get("GITHUB_TOKEN"), os.environ.get("GH_TOKEN"))
    if any(token and token in value for token in tokens):
        return "redacted"
    return value


def final_response(output):
    replies = []
    ignored_lines = 0
    for line_number, line in enumerate(output.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        # CLI 1.0.100 can mis-escape the user.message echo; it is never a response.
        if line.startswith('{"type":"user.message",'):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            if line.startswith(("{", "[")):
                raise ValueError(f"Copilot returned malformed event JSON at line {line_number}, "
                                 f"column {error.colno}") from None
            # Startup notices can appear on stdout even in JSON output mode.
            ignored_lines += 1
            continue
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise ValueError("Copilot returned an invalid event")
        event_type = event["type"]
        if event_type == "user.message":
            continue
        data = event.get("data", {})
        if not isinstance(data, dict):
            raise ValueError("Copilot returned invalid event data")
        requests = data.get("toolRequests") or []
        if event_type.startswith("tool.execution_") or requests:
            names = [data.get("toolName")] if event_type.startswith("tool.execution_") else []
            if isinstance(requests, list):
                names.extend(request.get("name") for request in requests[:3] if isinstance(request, dict))
            tools = ", ".join(sorted({diagnostic_name(name) for name in names})) or "unknown"
            raise ValueError("Copilot request must not execute tools "
                             f"(event={diagnostic_name(event_type)}, tools={tools})")
        content = data.get("content")
        if event_type == "assistant.message" and isinstance(content, str) and content.strip():
            replies.append(content)
    if not replies:
        raise ValueError(f"Copilot did not return a response (ignored {ignored_lines} non-JSON lines)")
    return replies[-1]


def ask(prompt):
    deadline = time.monotonic() + 300
    with tempfile.TemporaryDirectory(prefix="deepep-classify-") as directory:
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Copilot request exceeded 5 minutes; rerun the workflow")
            result = subprocess.run(
                # An empty allowlist enables default tools instead of disabling them.
                [os.environ["COPILOT_CLI"], "--no-auto-update", "-s", "--no-ask-user",
                 "--no-custom-instructions", "--disable-builtin-mcps", "--available-tools=none",
                 "--deny-tool=shell", "--deny-tool=write",
                 "--no-color", "--stream", "off", "--output-format", "json",
                 "--log-level", "error", "--log-dir", directory],
                cwd=directory, input=prompt, capture_output=True, text=True, timeout=remaining,
                env={"PATH": os.environ.get("PATH", ""), "COPILOT_HOME": directory,
                     "COPILOT_AUTO_UPDATE": "false", "GITHUB_TOKEN": os.environ["GITHUB_TOKEN"],
                     "CI": "true", "NO_COLOR": "1"})
            if not result.returncode:
                break
            # The CLI's model-catalog timeout is internal; retry only that transient error.
            if "Model catalog request timed out" not in result.stderr or attempt == 2:
                raise RuntimeError(f"Copilot request failed (exit {result.returncode}); rerun the workflow")
            delay = min(5 * (attempt + 1), max(0, deadline - time.monotonic()))
            print(f"Model catalog timed out; retry {attempt + 1}/2 in {delay:g}s", file=sys.stderr)
            time.sleep(delay)
    return final_response(result.stdout)
