"""Route each request to Hope-mini (local, free) or the cloud model.

Easy turns (greetings, thanks, check-ins, short follow-ups) go local; anything
that needs tools or actions (reminders, saving, sending, deleting), research,
writing, images or a long answer goes to the cloud. If the local model is down
or errors, the request falls back to the cloud.

Two ways to use it:

1. As a library:   from router import route
2. As an OpenAI-compatible proxy in front of both models, so Hermes can use
   it as a "custom" provider:
       HOPE_MINI_URL=http://127.0.0.1:8081/v1 OPENROUTER_API_KEY=... \
       python3 hope-mini/router.py serve --port 8090
   then point Hermes's custom provider at http://127.0.0.1:8090/v1.
   Every decision is appended to hope-mini/data/router_log.jsonl so you can
   measure how much traffic (and cost) went local.

The rules are deliberately conservative: a wrong "local" costs quality, a
wrong "cloud" only costs a few cents.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOG = Path(__file__).resolve().parent / "data" / "router_log.jsonl"

CLOUD_WORDS = re.compile(
    r"\b(research|paper|papers|arxiv|code|debug|error|traceback|analy[sz]e|compare|"
    r"draft|write|rewrite|email|cover letter|resume|notion|search|latest|news|"
    r"plan|schedule|why|explain|summari[sz]e|job|apply|interview)\b", re.I)

# Requests to *do* something need tools, which the local model never gets.
ACTION_WORDS = re.compile(
    r"\b(remind|reminder|set|add|save|remember|delete|remove|pay|accept|decline|send|"
    r"book|cancel|todo|to-do|timer|alarm|calendar|move|create|update|run|check)\b", re.I)

LOCAL_SYSTEM_CHARS = 2000   # the local model serves a 4k context; keep its prompt small
LOCAL_HISTORY = 6           # last N user/assistant turns sent to the local model


def last_user_message(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            return m
    return {}


def last_user_text(messages):
    content = last_user_message(messages).get("content")
    if isinstance(content, list):  # OpenAI "parts" format
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def has_non_text(messages):
    content = last_user_message(messages).get("content")
    return isinstance(content, list) and any(
        isinstance(p, dict) and p.get("type", "text") != "text" for p in content)


def route(messages, max_local_chars=400):
    """Returns ("local" | "cloud", reason)."""
    if messages and messages[-1].get("role") == "tool":
        return "cloud", "mid tool-call loop"
    if has_non_text(messages):
        return "cloud", "image or file attached"
    text = last_user_text(messages).strip()
    if text.startswith("/deep"):
        return "cloud", "user asked for the big model"
    if len(text) > max_local_chars:
        return "cloud", f"long message ({len(text)} chars)"
    if text.count("?") > 1:
        return "cloud", "several questions"
    m = ACTION_WORDS.search(text)
    if m:
        return "cloud", f"asks for an action ('{m.group(0).lower()}')"
    m = CLOUD_WORDS.search(text)
    if m:
        return "cloud", f"needs depth or tools ('{m.group(0).lower()}')"
    return "local", "short, conversational"


def trim_for_local(messages):
    """Short system prompt + the last few turns, so the request fits a small context."""
    system = [dict(m, content=(m.get("content") or "")[:LOCAL_SYSTEM_CHARS])
              for m in messages if m.get("role") == "system"][:1]
    turns = [m for m in messages if m.get("role") in ("user", "assistant")
             and isinstance(m.get("content"), str)]
    return system + turns[-LOCAL_HISTORY:]


def upstreams():
    return {
        "local": {"url": os.environ.get("HOPE_MINI_URL", "http://127.0.0.1:8081/v1"),
                  "key": os.environ.get("HOPE_MINI_KEY", ""),
                  "model": os.environ.get("HOPE_MINI_MODEL", "hope-mini")},
        "cloud": {"url": os.environ.get("CLOUD_URL", "https://openrouter.ai/api/v1"),
                  "key": os.environ.get("CLOUD_KEY") or os.environ.get("OPENROUTER_API_KEY", ""),
                  "model": os.environ.get("CLOUD_MODEL", "deepseek/deepseek-v4-pro")},
    }


def _forward(target, body, timeout):
    payload = dict(body, model=target["model"])
    headers = {"Content-Type": "application/json"}
    if target["key"]:
        headers["Authorization"] = f"Bearer {target['key']}"
    req = urllib.request.Request(f"{target['url'].rstrip('/')}/chat/completions",
                                 data=json.dumps(payload).encode(), headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def _log(entry):
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):  # keep stdout quiet; decisions go to the log
        pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json(200, {"object": "list", "data": [{"id": "hope-router", "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        choice, reason = route(body.get("messages", []))
        targets = upstreams()
        order = ["local", "cloud"] if choice == "local" else ["cloud"]
        started, errors = time.perf_counter(), []
        for name in order:
            send = dict(body)
            if name == "local":
                send.pop("tools", None)       # small models handle tools badly
                send.pop("tool_choice", None)
                send["messages"] = trim_for_local(body.get("messages", []))
            try:
                resp = _forward(targets[name], send, timeout=30 if name == "local" else 180)
            except urllib.error.HTTPError as e:
                if name == order[-1]:         # last upstream: pass its error through
                    data = e.read()
                    self.send_response(e.code)
                    self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    _log({"t": time.time(), "route": name, "wanted": choice, "status": e.code,
                          "fallback": bool(errors)})
                    return
                errors.append(f"{name}: HTTP {e.code}")
                continue
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                errors.append(f"{name}: {e}")
                continue
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
            self.end_headers()
            while chunk := resp.read1(8192):  # read1: forward SSE events as they arrive
                self.wfile.write(chunk)
                self.wfile.flush()
            _log({"t": time.time(), "route": name, "wanted": choice, "reason": reason,
                  "fallback": bool(errors), "seconds": round(time.perf_counter() - started, 2)})
            return
        _log({"t": time.time(), "route": "error", "wanted": choice, "errors": errors})
        self._json(502, {"error": {"message": "all upstreams failed", "details": errors}})

    def _json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hope-mini router.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8090)
    r = sub.add_parser("route", help="print the routing decision for a message")
    r.add_argument("text")
    st = sub.add_parser("stats", help="summarize router_log.jsonl")
    args = ap.parse_args(argv)

    if args.cmd == "route":
        print(*route([{"role": "user", "content": args.text}]))
    elif args.cmd == "stats":
        rows = [json.loads(l) for l in LOG.read_text().splitlines()] if LOG.exists() else []
        total = len(rows) or 1
        for name in ("local", "cloud", "error"):
            n = sum(r["route"] == name for r in rows)
            print(f"{name:<6} {n:>5}  ({100 * n / total:.0f}%)")
        print(f"fallbacks to cloud: {sum(r.get('fallback', False) for r in rows)}")
    else:
        print(f"Hope router on http://{args.host}:{args.port}/v1", file=sys.stderr)
        ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
