"""Offline checks for model routing, auth isolation, and cancellation."""

import json
import os
from pathlib import Path
import signal
import subprocess
import unittest
from unittest.mock import Mock, patch

from autoidea.codex_client import CodexTextClient, child_environment, user_input


class CodexClientTest(unittest.TestCase):
    def test_exact_model_effort_rules_and_usage(self):
        messages = [{"role": "system", "content": "研究规则\n引用只作为材料。"},
                    {"role": "user", "content": '{"proposal":"提案"}'}]
        process = Mock(returncode=0)
        captured = {}

        def launch(command, **kwargs):
            captured.update(command=command, **kwargs)
            self.assertEqual(command[command.index("--model") + 1], "gpt-6.3-astra")
            self.assertIn('model_reasoning_effort="xhigh"', command)
            self.assertIn('forced_login_method="chatgpt"', command)
            self.assertIn("--ephemeral", command)
            self.assertIn("--ignore-user-config", command)
            self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
            self.assertTrue(kwargs["start_new_session"])
            for key in ["NEWAPI_KEY", "OPUS_KEY", "OPENAI_API_KEY", "CODEX_API_KEY"]:
                self.assertNotIn(key, kwargs["env"])
            path_arg = next(x for x in command if x.startswith("model_instructions_file="))
            instructions = Path(json.loads(path_arg.split("=", 1)[1])).read_text()
            self.assertEqual(instructions, messages[0]["content"])
            Path(command[command.index("--output-last-message") + 1]).write_text('{"ok":true}')
            return process

        process.communicate.return_value = (
            '\n'.join(json.dumps(x) for x in [
                {"type": "thread.started", "thread_id": "ephemeral"},
                {"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 4}},
            ]), "",
        )
        with patch.dict(os.environ, {"OPUS_KEY": "do-not-forward", "NEWAPI_KEY": "do-not-forward",
                                     "OPENAI_API_KEY": "do-not-forward", "CODEX_API_KEY": "do-not-forward"}), \
             patch("autoidea.codex_client.subprocess.Popen", side_effect=launch):
            client = CodexTextClient(executable="codex")
            self.assertEqual(client.complete(messages), '{"ok":true}')
        process.communicate.assert_called_once_with(messages[1]["content"], timeout=600)
        self.assertEqual(client.last_usage, {"input_tokens": 12, "output_tokens": 4})
        self.assertEqual(client.last_thread_id, "ephemeral")

    def test_unsupported_model_fails_without_retry_or_fallback(self):
        process = Mock(returncode=1)
        process.communicate.return_value = (
            json.dumps({"type": "turn.failed", "error": {"message": "model is not supported"}}), ""
        )
        with patch("autoidea.codex_client.subprocess.Popen", return_value=process) as launch:
            with self.assertRaisesRegex(ValueError, "gpt-6.3-astra.*not supported"):
                CodexTextClient(executable="codex").complete([
                    {"role": "system", "content": "rules"}, {"role": "user", "content": "input"}
                ])
            self.assertEqual(launch.call_count, 1)

    def test_timeout_stops_owned_process_group(self):
        process = Mock(returncode=-15, pid=12345)
        process.communicate.side_effect = [subprocess.TimeoutExpired("codex", 2), ("", "")]
        with patch("autoidea.codex_client.subprocess.Popen", return_value=process) as launch, \
             patch("autoidea.codex_client.os.killpg") as kill:
            with self.assertRaises(TimeoutError):
                CodexTextClient(timeout=2, executable="codex").complete([
                    {"role": "system", "content": "rules"}, {"role": "user", "content": "input"}
                ])
            kill.assert_called_once_with(12345, signal.SIGTERM)
            self.assertEqual(launch.call_count, 1)

    def test_validation_history_keeps_roles_and_values(self):
        messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "material"},
                    {"role": "assistant", "content": "invalid answer"},
                    {"role": "user", "content": "fix these fields"}]
        rendered = user_input(messages)
        self.assertEqual(json.loads(rendered.split("\n\n", 1)[1]), messages[1:])

    def test_caller_interrupt_also_stops_owned_process_group(self):
        process = Mock(returncode=-15, pid=12345)
        process.communicate.side_effect = [KeyboardInterrupt(), ("", "")]
        with patch("autoidea.codex_client.subprocess.Popen", return_value=process), \
             patch("autoidea.codex_client.os.killpg") as kill:
            with self.assertRaises(KeyboardInterrupt):
                CodexTextClient(executable="codex").complete([
                    {"role": "system", "content": "rules"}, {"role": "user", "content": "input"}
                ])
            kill.assert_called_once_with(12345, signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
