"""Minimal client for any OpenAI-compatible chat endpoint (OpenRouter,
llama.cpp's llama-server, vLLM, ...). Standard library only.

Defaults to OpenRouter with OPENROUTER_API_KEY. Override with base_url/api_key.
"""
import json
import os
import time
import urllib.error
import urllib.request

OPENROUTER = "https://openrouter.ai/api/v1"


class LLMError(RuntimeError):
    pass


def chat(messages, model, base_url=None, api_key=None, temperature=0.2,
         max_tokens=600, timeout=120, retries=2):
    """Returns {"text", "prompt_tokens", "completion_tokens", "seconds"}."""
    base_url = (base_url or os.environ.get("LLM_BASE_URL") or OPENROUTER).rstrip("/")
    api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "hope-llm/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last = None
    for attempt in range(retries + 1):
        started = time.perf_counter()
        try:
            req = urllib.request.Request(f"{base_url}/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            usage = data.get("usage") or {}
            return {
                "text": data["choices"][0]["message"]["content"] or "",
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "seconds": round(time.perf_counter() - started, 2),
            }
        except urllib.error.HTTPError as e:
            last = LLMError(f"HTTP {e.code} from {base_url}: {e.read()[:200]!r}")
            if e.code not in (429, 500, 502, 503, 504):
                break  # 401/402/404 won't fix themselves
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last = LLMError(f"{type(e).__name__} calling {base_url}: {e}")
        if attempt < retries:
            time.sleep(2 * (attempt + 1))
    raise last
