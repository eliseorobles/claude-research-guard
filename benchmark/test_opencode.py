import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import opencode_cli as benchmark_go
import opencode_go as go


class GoTests(unittest.TestCase):
    model = "opencode-go/kimi-k3.1-pro"
    usage = {"usage": {name: {"status": "ok"} for name in ("rolling", "weekly", "monthly")}}
    complete = {
        "model": "kimi-k3.1-pro",
        "choices": [{"message": {"content": "verified\n"}, "finish_reason": "stop"}],
        "usage": {"cost": 0, "opencode": {"billing_source": "go"}},
    }

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name)
        self.store = self.out / "opencode" / "auth.json"
        self.store.parent.mkdir()
        self.store.write_text(json.dumps({"opencode-go": {"type": "api", "key": "fixture-go-key"}}))
        env = patch.dict(os.environ, {"XDG_DATA_HOME": str(self.out), "OPENCODE_API_KEY": "other-key"})
        env.start()
        self.addCleanup(env.stop)

    def connections(self, replies):
        mocked = []
        for status, body in replies:
            connection = MagicMock()
            response = connection.getresponse.return_value
            response.status = status
            response.read.return_value = json.dumps(body).encode()
            mocked.append(connection)
        return mocked

    def run_replies(self, replies, *, transport=benchmark_go, **options):
        conns = self.connections(replies)
        with patch.object(go.http.client, "HTTPSConnection", side_effect=conns) as factory:
            result = transport.run_opencode(self.model, "Packet →", self.out, 5, **options)
        self.assertEqual(factory.call_count, len(conns))
        for call in factory.call_args_list:
            self.assertEqual(call.args, ("opencode.ai",))
        return result, [c.request.call_args for c in conns]

    def test_one_native_request_with_verified_billing_receipt(self):
        result, requests = self.run_replies([(200, {"useBalance": False}), (200, self.usage),
                                             (200, self.complete)])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["balance_cost_usd"], 0)
        self.assertEqual(result["billing_source"], "go")
        self.assertEqual((self.out / "response.md").read_bytes(), b"verified\n")
        self.assertEqual((self.out / "stdout.json").read_bytes(), json.dumps(self.complete).encode())
        self.assertEqual([call.args for call in requests], [
            ("GET", "/console/api/go/status"), ("GET", "/inference/go/v1/usage"),
            ("POST", "/inference/go/openai/v1/chat/completions"),
        ])
        for call in requests:
            self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer fixture-go-key")
        final = requests[-1]
        self.assertTrue(final.kwargs["headers"]["x-opencode-session"].startswith("ses_"))
        payload = json.loads(final.kwargs["body"])
        self.assertEqual(payload["model"], "kimi-k3.1-pro")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Packet →"}])

    def test_deepseek_flash_uses_go_only_and_persists_just_visible_receipt(self):
        self.model = "opencode-go/deepseek-v4.1-flash"
        raw = copy.deepcopy(self.complete)
        raw.update(model="deepseek/deepseek-v4.1-flash", private_metadata="never store this")
        raw["choices"][0]["message"].update(role="assistant", reasoning_content="never store this")
        raw["usage"].update(cost=0.0, hidden_data="never store this")
        raw["usage"]["opencode"].update(billing_source="go-plus", private_id="never store this")
        result, calls = self.run_replies([(200, {"useBalance": False}), (200, self.usage), (200, raw)],
                                         transport=go, max_tokens=2048)
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["model"], self.model)
        self.assertEqual(result["provider"], "opencode-go")
        self.assertEqual(result["billing_source"], "go-plus")
        self.assertEqual(result["balance_cost_usd"], 0)
        self.assertEqual([call.args[0] for call in calls], ["GET", "GET", "POST"])
        self.assertEqual(calls[-1].args[1], "/inference/go/openai/v1/chat/completions")
        self.assertEqual(json.loads(calls[-1].kwargs["body"]), {
            "model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "Packet →"}],
            "max_tokens": 2048,
        })
        saved = (self.out / "stdout.json").read_bytes()
        self.assertNotIn(b"never store this", saved)
        self.assertNotIn(b"reasoning_content", saved)
        text, receipt = go.parse_receipt(saved, self.model)
        self.assertEqual(text, (self.out / "response.md").read_text())
        self.assertEqual(receipt["reported_model"], raw["model"])
        self.assertNotIn("fixture-go-key", str(result) + str(saved))

    def test_deepseek_refuses_wrong_model_or_charge_and_saves_no_incomplete_reply(self):
        self.model = go.DEEPSEEK_MODEL
        done = {**self.complete, "model": "deepseek-v4.1-flash"}
        for field, value in (("model", "deepseek-v4.1-flash-fast"), ("model", "deepseek-v4.1-flash-free"),
                             ("model", "deepseek-v4-pro"), ("model", "opencode/deepseek-v4.1-flash"),
                             ("usage", {"cost": 0, "opencode": {"billing_source": "balance"}}),
                             ("usage", {"cost": 0.01, "opencode": {"billing_source": "go"}}),
                             ("choices", [{"finish_reason": "length", "message": {"content": "cut off"}}])):
            with self.subTest(field=field, value=value):
                result, _ = self.run_replies([(200, {"useBalance": False}), (200, self.usage),
                                              (200, {**done, field: value})], transport=go)
                self.assertEqual(result["status"], "error")
                self.assertFalse((self.out / "response.md").exists())
                self.assertFalse((self.out / "stdout.json").exists())
        for bad in ({"function_call": {"name": "call"}}, {"tool_calls": [{"name": "call"}]},
                    {"role": "tool"}, {"content": "bad\0text"}, {"content": "repeat me " * 30},
                    {"content": "untrusted \x1b[2J text"},
                    {"reasoning_content": "private", "content": ""}):
            with self.subTest(bad=bad):
                message = {"content": "not a valid answer", **bad}
                done["choices"] = [{"finish_reason": "stop", "message": message}]
                result, _ = self.run_replies([(200, {"useBalance": False}), (200, self.usage), (200, done)],
                                             transport=go)
                self.assertEqual(result["status"], "error")
                self.assertFalse((self.out / "response.md").exists())
                self.assertFalse((self.out / "stdout.json").exists())

    def test_ambiguous_or_malformed_receipts_are_not_free_calls(self):
        receipt = json.dumps({**self.complete, "model": go.DEEPSEEK_MODEL})
        for cost in ("1e-500", "1e9999999999999999999999999999", '1, "cost": 0', "NaN"):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                go.parse_receipt(receipt.replace('"cost": 0', '"cost": ' + cost), go.DEEPSEEK_MODEL)
        with patch.object(go, "request", return_value=b'{"private":1,"private":2}') as request:
            result = go.run_opencode(go.DEEPSEEK_MODEL, "question", self.out, 1)
            self.assertEqual(request.call_count, 1)
            self.assertEqual(result["status"], "error")
            self.assertNotIn("private", result["error"])

    def test_old_benchmark_cannot_dispatch_the_new_model(self):
        self.assertEqual(set(benchmark_go.MODELS), {"opencode-go/gpt-6-luna", "opencode-go/kimi-k3.1-pro",
                                                    "opencode-go/qwen4-max"})
        with patch.object(go, "request") as call:
            self.assertEqual(benchmark_go.run_opencode(go.DEEPSEEK_MODEL, "prompt", self.out, 5)["status"], "error")
            for tokens in (False, 0, -1, 65537):
                self.assertEqual(go.run_opencode(go.DEEPSEEK_MODEL, "prompt", self.out, 5,
                                                 max_tokens=tokens)["status"], "error")
            call.assert_not_called()

    def test_billing_and_entitlement_errors_stop_before_post(self):
        bad_windows = copy.deepcopy(self.usage)
        bad_windows["usage"]["rolling"]["status"] = "rate-limited"
        for replies in ([(403, {})], [(302, {})], [(200, {})], [(200, {"useBalance": True})],
                        [(200, {"useBalance": 0})], [(200, {"useBalance": False}), (403, {})],
                        [(200, {"useBalance": False, "error": "incomplete"})],
                        [(200, {"useBalance": False}), (200, bad_windows)],
                        [(200, {"useBalance": False}), (200, [])],
                        [(200, {"useBalance": False}), (200, {**self.usage, "error": "incomplete"})]):
            for transport, model in ((benchmark_go, GoTests.model), (go, go.DEEPSEEK_MODEL)):
                with self.subTest(replies=replies, model=model):
                    self.model = model
                    result, requests = self.run_replies(replies, transport=transport)
                    self.assertEqual(result["status"], "error")
                    self.assertTrue(all(call.args[0] == "GET" for call in requests))
                    self.assertFalse((self.out / "response.md").exists())

    def test_luna_routes_one_post_to_general_purpose_model(self):
        self.model = "opencode-go/gpt-6-luna"
        result, calls = self.run_replies([(200, {"useBalance": False}), (200, self.usage),
                                          (200, {**self.complete, "model": "openai/gpt-6-luna"})])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["billing_source"], "go")
        self.assertEqual(result["balance_cost_usd"], 0)
        posts = [call for call in calls if call.args[0] == "POST"]
        self.assertEqual(len(posts), 1)
        payload = json.loads(posts[0].kwargs["body"])
        self.assertEqual(payload["model"], "gpt-6-luna")
        self.assertEqual(payload["max_completion_tokens"], go.MAX_OUTPUT_TOKENS)
        self.assertNotIn("max_tokens", payload)

    def test_reject_mismatched_or_incomplete_receipts(self):
        for field, value in (("model", "wrong-model"), ("usage", {}),
                             ("usage", {"cost": 0, "opencode": {"billing_source": "balance"}}),
                             ("usage", {"cost": False, "opencode": {"billing_source": "go"}}),
                             ("usage", {"cost": 0.001, "opencode": {"billing_source": "go"}}),
                             ("choices", [{"message": {"content": "partial"}, "finish_reason": "length"}])):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                go.parse_receipt(json.dumps({**self.complete, field: value}), self.model)
        self.assertEqual(go.parse_receipt(json.dumps({**self.complete, "model": "alibaba/qwen4-max"}),
                                         "opencode-go/qwen4-max")[1]["balance_cost_usd"], 0)

    def test_non_go_model_and_missing_go_credentials_never_make_network_calls(self):
        with patch.object(go, "request") as request:
            result = go.run_opencode("opencode/kimi-k3.1-pro", "packet", self.out, 5)
            self.assertEqual(result["status"], "error")
            self.store.write_text(json.dumps({"opencode": {"type": "api", "key": "other-key"}}))
            result = go.run_opencode(self.model, "packet", self.out, 5)
            self.assertEqual(result["status"], "error")
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
