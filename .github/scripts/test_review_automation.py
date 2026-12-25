import json
import os
import unittest
from unittest.mock import patch

import review_automation as routing


class ClassificationTest(unittest.TestCase):
    pr = {"number": 50, "title": "Change several modules", "body": "Original PR body",
          "head": {"sha": "a" * 40}, "base": {"sha": "b" * 40, "ref": "main",
                                             "repo": {"full_name": "owner/repo"}},
          "user": {"id": 42}, "state": "open", "draft": False}
    modules = {name: {"name": name, "description": name, "key_files": []} for name in ("a", "b", "c")}
    selection = {"modules": ["b", "a"], "additional_modules": ["c"]}

    def setUp(self):
        ask = patch.object(routing.copilot_cli, "ask")
        self.ask = ask.start()
        self.addCleanup(ask.stop)
        env = patch.dict(os.environ, GITHUB_RUN_NUMBER="1")
        env.start()
        self.addCleanup(env.stop)

    def classify(self, initial_reason, *replies, **changes):
        first = {**self.selection, "reason": initial_reason, **changes}
        self.ask.side_effect = [json.dumps(first), *replies]
        return routing.classify(self.pr, [], self.modules, "Classify changes")

    def test_exact_limit_needs_one_call(self):
        reason = "文" * 1000
        self.assertEqual(self.classify(reason)["proposal"]["reason"], reason)
        self.ask.assert_called_once()

    def test_retry_keeps_selection_and_order(self):
        result = self.classify("x" * 1096, '```json\n{"reason": "Short evidence"}\n```')
        self.assertEqual(result["proposal"], {**self.selection, "reason": "Short evidence"})
        self.assertEqual(self.ask.call_count, 2)
        self.assertNotIn(self.pr["body"], self.ask.call_args.args[0])

    def test_invalid_initial_data_never_retries(self):
        for invalid in ({"modules": ["unknown"]}, {"additional_modules": ["a"]},
                        {"extra": True}, {"reason": " " * 1001}, {"reason": None}):
            with self.subTest(invalid=invalid):
                self.ask.reset_mock()
                with self.assertRaises(ValueError):
                    self.classify("x" * 1001, **invalid)
                self.ask.assert_called_once()

    def test_invalid_retry_stops_after_two_calls(self):
        for reply in ("{", "null", "{}", '{"reason":"ok","modules":["c"]}', '{"reason":" "}',
                      '{"reason":false}', json.dumps({"reason": "x" * 1001})):
            with self.subTest(reply=reply):
                self.ask.reset_mock()
                with self.assertRaises(ValueError):
                    self.classify("x" * 1001, reply)
                self.assertEqual(self.ask.call_count, 2)

    def test_saved_classification_stays_strict(self):
        result = self.classify("ok")
        result["proposal"]["reason"] = "x" * 1001
        self.ask.reset_mock()
        with self.assertRaises(routing.ReasonTooLong):
            routing.validate_classification(result, self.pr, self.modules)
        self.ask.assert_not_called()
