import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beliefnav import prompt_config as config
from prompt_cases import collect


class PromptConfigTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, BELIEFNAV_PROMPT_CONFIG=str(config.DEFAULT_PATH))
        self.environment.start()
        config.active_config.cache_clear()
        self.data = yaml.safe_load(config.DEFAULT_PATH.read_text(encoding="utf-8"))
        self.values = config.load_config(config.DEFAULT_PATH)

    def tearDown(self):
        config.active_config.cache_clear()
        self.environment.stop()

    def parse(self, data):
        with patch.object(Path, "read_text", return_value=yaml.safe_dump(data)):
            return config.load_config(config.DEFAULT_PATH)

    def test_default_requests_match_before_migration(self):
        expected = json.loads((ROOT / "tests/prompt_defaults.json").read_text())
        actual = {
            key: hashlib.sha256(
                json.dumps(
                    value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
            for key, value in collect().items()
        }
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            with self.subTest(request=key):
                self.assertEqual(actual[key], expected[key])

    def test_all_templates_render_with_declared_fields(self):
        for name, fields in config.FIELDS.items():
            with self.subTest(prompt=name):
                self.assertTrue(config.render(name, **dict.fromkeys(fields, "value")))

    def test_missing_unknown_empty_and_nontext_entries_fail(self):
        for kind in ("missing", "unknown", "empty", "number"):
            data = copy.deepcopy(self.data)
            if kind == "missing":
                del data["observer"]["scene"]
            elif kind == "unknown":
                data["observer"]["typo"] = "Unexpected"
            else:
                data["observer"]["scene"] = "" if kind == "empty" else 123
            with self.subTest(kind=kind), self.assertRaises(config.PromptConfigError) as error:
                self.parse(data)
            self.assertIn(str(config.DEFAULT_PATH), str(error.exception))

    def test_missing_and_unknown_placeholders_fail(self):
        for value in ("Missing variables", "{instruction} {options} {typo}"):
            data = copy.deepcopy(self.data)
            data["camera"]["neutral"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(config.PromptConfigError, "camera.neutral.*placeholder"),
            ):
                self.parse(data)

    def test_duplicate_keys_and_invalid_yaml_fail(self):
        for text in (
            "observer:\n  scene: one\n  scene: two\n",
            "observer: {}\nobserver: {}\n",
            "observer: [unterminated",
            "[]",
            "observer: text",
            "1: {}",
        ):
            with self.subTest(text=text), patch.object(Path, "read_text", return_value=text):
                with self.assertRaises(config.PromptConfigError):
                    config.load_config(config.DEFAULT_PATH)

    def test_missing_file_reports_path(self):
        with patch.object(Path, "read_text", side_effect=FileNotFoundError("missing")):
            with self.assertRaisesRegex(config.PromptConfigError, "prompts.yaml"):
                config.load_config(config.DEFAULT_PATH)

    def test_parameters_are_exact_and_substitution_is_not_recursive(self):
        with self.assertRaises(config.PromptConfigError):
            config.render("camera.neutral", instruction="task")
        with self.assertRaises(config.PromptConfigError):
            config.render("observer.scene", unused="value")
        with self.assertRaises(config.PromptConfigError):
            config.render("unknown")
        values = dict(self.values)
        values["camera.neutral"] = '{instruction}\n{options}\n{"description":"JSON"}'
        with patch.object(config, "active_config", return_value=(config.DEFAULT_PATH, values)):
            text = config.render(
                "camera.neutral", instruction="English — $5 {options}\\n", options="A"
            )
        self.assertEqual(text, 'English — $5 {options}\\n\nA\n{"description":"JSON"}')

    def test_relative_override_uses_repo_root_and_is_loaded_once(self):
        with patch.dict(os.environ, BELIEFNAV_PROMPT_CONFIG="configs/experiment.yaml"):
            with patch.object(config, "load_config", return_value=self.values) as loader:
                first = config.active_config()
                self.assertIs(first, config.active_config())
                self.assertEqual(first[0], ROOT / "configs/experiment.yaml")
                loader.assert_called_once_with(ROOT / "configs/experiment.yaml")

    def test_worker_only_edit_changes_model_and_caption_fingerprints(self):
        from beliefnav.models import Models, Observer

        model = Models.__new__(Models)
        observer = Observer(SimpleNamespace(cache=ROOT))
        cfg = observer.config()
        before = (model.fingerprint(["visual_jev"]), observer.fingerprint(cfg))
        values = dict(self.values)
        values["visual_worker.stage_context"] += "Custom layout.\n"
        with patch.object(config, "active_config", return_value=(config.DEFAULT_PATH, values)):
            after = (model.fingerprint(["visual_jev"]), observer.fingerprint(cfg))
        self.assertNotEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])

    def test_stage_cache_changes_when_worker_context_changes(self):
        from beliefnav import stages
        from beliefnav.models import Models

        model = SimpleNamespace(
            cache=ROOT / "unused-test-cache",
            fingerprint=lambda providers: Models.fingerprint(None, providers),
            local=lambda *args: dict(
                answers=dict(
                    current_subtask=dict(
                        type="choice", choice="A", probabilities=dict(A=0.6, B=0.4)
                    )
                )
            ),
            validate=lambda *args: None,
            publish=lambda *args: None,
        )
        branch = dict(
            trace=dict(instruction="Go, then stop.", high_level_trace=[]),
            intervention=dict(direction_suffix=dict(subinstructions=["Go", "Stop"])),
        )
        packet = dict(stage_frames=[], history=[], views=[])
        paths = []

        def run():
            with patch.object(stages, "validate_images"), patch.object(stages, "camera"):
                with patch.object(Path, "exists", return_value=False), patch.object(Path, "mkdir"):
                    with patch.object(
                        stages, "atomic_json", side_effect=lambda path, value: paths.append(path)
                    ):
                        stages.neutral(model, branch, packet)

        run()
        values = dict(self.values)
        values["visual_worker.stage_context"] += "Changed context.\n"
        with patch.object(config, "active_config", return_value=(config.DEFAULT_PATH, values)):
            run()
        self.assertEqual(len(paths), 2)
        self.assertNotEqual(paths[0], paths[1])

    def test_parent_passes_config_fingerprint_and_worker_checks_it(self):
        from beliefnav.models import Models

        model = Models.__new__(Models)
        model.check = lambda: None
        model.family = "visual"
        model.worker = SimpleNamespace(infer=lambda request: request)
        request = model.local("visual", "score", {}, {}, [])
        self.assertEqual(request["prompt_config_sha256"], config.fingerprint())
        config.check_worker(request)
        request["prompt_config_sha256"] = "different"
        with self.assertRaisesRegex(config.PromptConfigError, "restart"):
            config.check_worker(request)

    def test_edited_profile_reaches_actual_model_input_builders_after_restart(self):
        data = copy.deepcopy(self.data)
        data["observer"]["scene"] = "Custom scene description.\n"
        data["observer"]["descriptor"] = "Custom place summary.\n"
        data["camera"]["neutral"] = "Follow {instruction}; options: {options}"
        data["contrast"]["grounded_historical"] = "Historical ray question: {instruction}"
        data["visual_worker"]["camera_context"] = "Custom camera layout.\n"
        data["qwen_worker"]["image_label"] = "Observation H{step}:"
        with tempfile.TemporaryDirectory(prefix=".prompt-config-test-", dir=ROOT) as directory:
            profile = Path(directory) / "custom.yaml"
            profile.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
            env = dict(
                os.environ, BELIEFNAV_PROMPT_CONFIG=str(profile), PYTHONDONTWRITEBYTECODE="1"
            )
            script = (
                "import json,sys; sys.path.insert(0,'tests'); "
                "from prompt_cases import collect; print(json.dumps(collect(), ensure_ascii=False))"
            )
            process = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            actual = json.loads(process.stdout)
            self.assertTrue(actual["observer_default"].startswith("Custom scene description.\n"))
            self.assertEqual(
                actual["qwen_descriptor"]["messages"][0]["content"], "Custom place summary.\n"
            )
            self.assertTrue(
                actual["visual_camera"]["questions"][0]["instruction"].startswith("Follow ")
            )
            self.assertTrue(
                actual["visual_camera"]["shared_context"].startswith("Custom camera layout.\n")
            )
            self.assertEqual(
                actual["qwen_caption"]["messages"][1]["content"][1]["text"], "Observation H0:"
            )
            self.assertTrue(
                actual["grounded_True"][0]["instructions"].startswith("Historical ray question: ")
            )
            display = subprocess.run(
                [sys.executable, "-B", "-m", "beliefnav.prompt_config", "--show", "observer.scene"],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(display.stdout, "Custom scene description.\n")


if __name__ == "__main__":
    unittest.main()
