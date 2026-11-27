import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import access


class IncludedUsageTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def request(self, provider):
        return access.edit(provider, "test-model", "test-prompt", self.directory, 15)

    def test_explicit_confirmations_are_provider_specific(self):
        with patch.object(access, "run_provider") as codex, patch.object(access, "run_claude") as claude:
            self.assertEqual(self.request("codex")["status"], "error")
            self.assertEqual(self.request("claude")["status"], "error")
            os.environ["DELEGATE52_CLAUDE_INCLUDED_ONLY"] = "confirmed"
            self.assertEqual(self.request("codex")["status"], "error")
            self.request("claude")
            claude.assert_called_once()
            codex.assert_not_called()

    def test_codex_requires_zero_verified_credits_and_an_available_personal_allowance(self):
        os.environ["DELEGATE52_CODEX_INCLUDED_ONLY"] = "confirmed"
        limits = {"credits": {"hasCredits": False, "unlimited": False, "balance": "0"},
                  "planType": "promax", "primary": {"usedPercent": 30}}
        with patch.object(access, "run_provider") as run:
            for difference in ({"credits": None}, {"credits": {"hasCredits": True, "balance": 0}},
                               {"credits": {"hasCredits": False, "unlimited": False, "balance": 1}},
                               {"planType": "enterprise"}, {"primary": None}, {"primary": {"usedPercent": 100}},
                               {"rateLimitReachedType": "primary"}, {"spendControlReached": True}):
                with self.subTest(difference=difference), patch.object(access, "_codex_limits", return_value={**limits, **difference}):
                    self.assertEqual(self.request("codex")["status"], "error")
            run.assert_not_called()
            with patch.object(access, "_codex_limits", return_value=limits):
                self.request("codex")
            run.assert_called_once()

    def test_google_consumer_route_and_credit_fallback(self):
        base = self.directory / ".gemini/antigravity-cli"
        (base / "cache").mkdir(parents=True)
        (base / "cache/onboarding.json").write_text(json.dumps({
            "consumerOnboardingComplete": True, "enterpriseOnboardingComplete": False
        }))
        with patch.object(access.Path, "home", return_value=self.directory), patch.object(access, "run_provider") as run:
            self.request("agy")
            run.assert_called_once()
            run.reset_mock()
            with patch.dict(os.environ, {"AGY_ADC_AUTH": "true"}):
                self.assertEqual(self.request("agy")["status"], "error")
            (base / "settings.json").write_text('{"gcp":{"project":"billing-project"}}')
            self.assertEqual(self.request("agy")["status"], "error")
            run.assert_not_called()
        from providers import _agy_command
        argv = _agy_command("test-model", 15)
        self.assertIs(json.loads(argv[argv.index("--settings") + 1])["useG1Credits"], False)

    def test_go_billing_metadata_is_preserved(self):
        receipt = {"status": "ok", "billing_source": "go", "balance_cost_usd": 0}
        with patch.object(access, "run_opencode", return_value=receipt) as adapter:
            for provider in ("go", "opencode-go"):
                self.assertEqual(self.request(provider), receipt)
            self.assertEqual(adapter.call_count, 2)


if __name__ == "__main__":
    unittest.main()
