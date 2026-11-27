import json
import os
import time
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import _paths  # noqa: F401
import router
from prepare_data import build, normalize_row, scrub
from train_qlora import tokenize_example


class RouteTests(unittest.TestCase):
    def r(self, text, **kw):
        return router.route([{"role": "user", "content": text}], **kw)[0]

    def test_rules(self):
        self.assertEqual(self.r("good morning!"), "local")
        self.assertEqual(self.r("thanks, that helped"), "local")
        self.assertEqual(self.r("draft a cover letter for Stripe"), "cloud")
        self.assertEqual(self.r("/deep tell me a joke"), "cloud")
        self.assertEqual(self.r("x" * 500), "cloud")
        self.assertEqual(self.r("is it on? are you up?"), "cloud")
        self.assertEqual(router.route([{"role": "user", "content": "hi"},
                                       {"role": "tool", "content": "{}"}])[0], "cloud")

    def test_actions_go_to_cloud(self):
        for text in ["remind me to call mom at 5pm", "add milk to my todo list",
                     "delete that file", "pay my credit card bill"]:
            self.assertEqual(self.r(text), "cloud", text)

    def test_parts_format(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "hello there"}]}]
        self.assertEqual(router.route(msgs)[0], "local")
        msgs[0]["content"].append({"type": "image_url", "image_url": {"url": "data:..."}})
        self.assertEqual(router.route(msgs)[0], "cloud")

    def test_trim_for_local(self):
        msgs = [{"role": "system", "content": "S" * 5000}] + [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(10)]
        trimmed = router.trim_for_local(msgs)
        self.assertEqual(len(trimmed[0]["content"]), router.LOCAL_SYSTEM_CHARS)
        self.assertEqual([m["content"] for m in trimmed[1:]], [f"m{i}" for i in range(4, 10)])


def fake_upstream(reply, status=200, stream_events=None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if stream_events:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in stream_events:
                    self.wfile.write(f"data: {ev}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.3)
                return
            data = json.dumps({"model": body["model"], "tools_sent": "tools" in body,
                               "choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.cloud = fake_upstream("from cloud")
        self.local = fake_upstream("from local")
        self.proxy = ThreadingHTTPServer(("127.0.0.1", 0), router.Handler)
        threading.Thread(target=self.proxy.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self._log = router.LOG
        router.LOG = Path(self.tmp.name) / "log.jsonl"
        self.env = {k: os.environ.get(k) for k in ("HOPE_MINI_URL", "CLOUD_URL", "CLOUD_KEY")}
        os.environ["CLOUD_URL"] = f"http://127.0.0.1:{self.cloud.server_port}/v1"
        os.environ["CLOUD_KEY"] = "test"
        os.environ["HOPE_MINI_URL"] = f"http://127.0.0.1:{self.local.server_port}/v1"

    def tearDown(self):
        for s in (self.cloud, self.local, self.proxy):
            s.shutdown()
            s.server_close()
        router.LOG = self._log
        self.tmp.cleanup()
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def ask(self, text, tools=False):
        body = {"model": "x", "messages": [{"role": "user", "content": text}]}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": "f"}}]
        req = urllib.request.Request(f"http://127.0.0.1:{self.proxy.server_port}/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    def test_easy_goes_local_without_tools(self):
        out = self.ask("good morning", tools=True)
        self.assertEqual(out["choices"][0]["message"]["content"], "from local")
        self.assertFalse(out["tools_sent"])

    def test_hard_goes_cloud_with_tools(self):
        out = self.ask("research new papers on EEG", tools=True)
        self.assertEqual(out["choices"][0]["message"]["content"], "from cloud")
        self.assertTrue(out["tools_sent"])

    def test_cloud_error_is_passed_through(self):
        self.cloud.shutdown()
        self.cloud.server_close()
        self.cloud = fake_upstream("bad key", status=401)
        os.environ["CLOUD_URL"] = f"http://127.0.0.1:{self.cloud.server_port}/v1"
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.ask("draft an email")
        self.assertEqual(ctx.exception.code, 401)

    def test_streaming_is_forwarded_as_it_arrives(self):
        self.cloud.shutdown()
        self.cloud.server_close()
        self.cloud = fake_upstream("", stream_events=["a", "b", "c"])
        os.environ["CLOUD_URL"] = f"http://127.0.0.1:{self.cloud.server_port}/v1"
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.proxy.server_port}/v1/chat/completions",
            data=json.dumps({"stream": True, "messages": [{"role": "user", "content": "draft an email"}]}).encode(),
            headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=10) as r:
            first = r.read1(100)
            first_at = time.perf_counter() - start
            rest = r.read()
        self.assertIn(b"data: a", first)
        self.assertLess(first_at, 0.5)        # not held back until the stream ends (~0.9 s)
        self.assertIn(b"data: c", first + rest)

    def test_local_down_falls_back_to_cloud(self):
        os.environ["HOPE_MINI_URL"] = "http://127.0.0.1:9/v1"  # nothing listens there
        out = self.ask("hello")
        self.assertEqual(out["choices"][0]["message"]["content"], "from cloud")
        log = [json.loads(l) for l in router.LOG.read_text().splitlines()]
        self.assertTrue(log[-1]["fallback"])


class DataTests(unittest.TestCase):
    def test_scrub(self):
        text = scrub("key sk-or-v1-abcdefghijklmnopqrstu mail me at a.b@x.com or 585-555-0123")
        self.assertNotIn("sk-or", text)
        self.assertIn("[EMAIL]", text)
        self.assertIn("[PHONE]", text)

    def test_normalize_row_formats(self):
        self.assertEqual(len(normalize_row({"user": "hi", "assistant": "hello"})), 2)
        self.assertIsNone(normalize_row({"messages": [{"role": "user", "content": "hi"}]}))

    def test_build_dedupes_and_splits_deterministically(self):
        with tempfile.TemporaryDirectory() as d:
            soul = Path(d) / "SOUL.md"
            soul.write_text("You are Hope.")
            raw = Path(d) / "raw.jsonl"
            rows = [{"user": f"q{i}", "assistant": f"a detailed answer number {i}"} for i in range(50)]
            rows += rows[:5] + [{"user": "x", "assistant": "ok"}]  # duplicates + too short
            raw.write_text("\n".join(json.dumps(r) for r in rows))
            t1, v1 = build([raw], soul)
            t2, v2 = build([raw], soul)
            self.assertEqual(len(t1) + len(v1), 50)
            self.assertEqual((t1, v1), (t2, v2))
            self.assertEqual(t1[0][0], {"role": "system", "content": "You are Hope."})


class FakeTok:
    """Chat template: '<role>content|' per message; generation prompt adds '<assistant>'."""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        s = "".join(f"<{m['role']}>{m['content']}|" for m in msgs)
        return s + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [ord(c) for c in text]
        return {"input_ids": ids[:max_length] if truncation and max_length else ids}


class MaskTests(unittest.TestCase):
    def test_only_the_final_reply_is_trained(self):
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                {"role": "assistant", "content": "REPLY"}]
        ex = tokenize_example(msgs, FakeTok(), max_len=1000)
        trained = "".join(chr(i) for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100)
        self.assertEqual(trained, "REPLY|")


if __name__ == "__main__":
    unittest.main()
