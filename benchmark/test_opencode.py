import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opencode_cli as go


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

    def run_replies(self, replies):
        conns = self.connections(replies)
        with patch.object(go.http.client, "HTTPSConnection", side_effect=conns) as factory:
            result = go.run_opencode(self.model, "Packet →", self.out, 5)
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

    def test_billing_and_entitlement_errors_stop_before_post(self):
        bad_windows = copy.deepcopy(self.usage)
        bad_windows["usage"]["rolling"]["status"] = "rate-limited"
        for replies in ([(403, {})], [(302, {})], [(200, {})], [(200, {"useBalance": True})],
                        [(200, {"useBalance": 0})], [(200, {"useBalance": False}), (403, {})],
                        [(200, {"useBalance": False}), (200, bad_windows)],
                        [(200, {"useBalance": False}), (200, [])]):
            with self.subTest(replies=replies):
                result, requests = self.run_replies(replies)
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
