import argparse
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "configs/prompts.yaml"
PLACEHOLDER = re.compile(r"\{([a-z][a-z0-9_]*)\}")
FIELDS = {
    "observer.scene": [],
    "observer.descriptor": [],
    "observer.single_camera_suffix": [],
    "observer.timeline_camera_suffix": [],
    "observer.truncation_retry_suffix": [],
    "observer.ray": [],
    "observer.unmerged_prefix": [],
    "observer.unavailable": [],
    "observer.contrast": [],
    "stage.timeline": ["history", "instruction", "step"],
    "stage.timeline_history": ["history"],
    "stage.completion_condition": [],
    "stage.timeline_semantics": [],
    "stage.current_phase": [],
    "stage.completed_phase": [],
    "stage.current_question": [],
    "stage.completed_question": [],
    "stage.choice": ["choices", "instruction", "phase", "question"],
    "stage.legacy": ["choices", "history", "instruction"],
    "stage.legacy_history": ["history"],
    "camera.neutral": ["instruction", "options"],
    "camera.advisory": ["instruction", "options", "subtask"],
    "camera.move_front": [],
    "camera.move_left": [],
    "camera.move_back": [],
    "camera.move_right": [],
    "camera.current_layout": [],
    "camera.camera_numbering": [],
    "fork.with_current": ["instruction", "options"],
    "fork.historical_only": ["instruction", "options"],
    "fork.option": ["description", "location", "number", "step"],
    "fork.current_position": [],
    "fork.historical_position": [],
    "fork.panel_description": ["number"],
    "fork.layout": [],
    "fork.eligibility": [],
    "fork.evidence_semantics": [],
    "fork.full_task_semantics": [],
    "fork.advice_semantics": [],
    "fork.stage_advice": ["plan", "subtask"],
    "live_fork.instruction": [],
    "live_fork.routes_suffix": [],
    "live_fork.option": ["candidates", "location", "step"],
    "live_fork.current_position": [],
    "live_fork.historical_position": [],
    "live_fork.unresolved": [],
    "live_fork.evidence_semantics": [],
    "task_belief.semantics": [],
    "task_belief.suffix": [],
    "observed.option": ["camera", "direction", "number"],
    "observed.initial": ["instruction", "options", "plan"],
    "observed.historical": ["instruction", "options", "plan"],
    "observed.layout": [],
    "contrast.current": ["instruction"],
    "contrast.historical": ["instruction"],
    "contrast.grounded_current": ["instruction"],
    "contrast.grounded_historical": ["instruction"],
    "contrast.camera_option": ["camera", "description"],
    "contrast.unresolved": [],
    "contrast.evidence_source": [],
    "grounding.grounding_semantics": [],
    "grounding.instruction_suffix": [],
    "grounding.ray_observation_prefix": [],
    "grounding.ray": ["bearing", "distance", "image_x"],
    "grounding.option": ["candidate", "observation", "rays", "step"],
    "visual_worker.stage_context": [],
    "visual_worker.camera_context": [],
    "visual_worker.fork_layout": [],
    "visual_worker.observed_layout": [],
    "visual_worker.panel_order": [],
    "qwen_worker.image_label": ["step"],
    "image_labels.missing_observation": [],
    "image_labels.camera_instruction": [],
}


class PromptConfigError(ValueError):
    pass


class _Loader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise PromptConfigError("Configuration keys must be strings")
        if key in result:
            raise PromptConfigError("Duplicate configuration key: " + key)
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_config(path):
    path = Path(path).expanduser().resolve()
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
        if not isinstance(data, dict):
            raise PromptConfigError("The configuration must contain top-level groups")
        values = {}
        for group, entries in data.items():
            if not isinstance(entries, dict):
                raise PromptConfigError(group + " must be a mapping of configuration entries")
            for key, value in entries.items():
                name = group + "." + key
                if not isinstance(value, str) or not value.strip():
                    raise PromptConfigError(name + " must be nonempty text")
                values[name] = value
        missing = sorted(set(FIELDS) - set(values))
        unknown = sorted(set(values) - set(FIELDS))
        if missing or unknown:
            raise PromptConfigError(
                f"Missing configuration entries: {missing}; unknown entries: {unknown}"
            )
        for name, value in values.items():
            actual = set(PLACEHOLDER.findall(value))
            expected = set(FIELDS[name])
            if actual != expected:
                raise PromptConfigError(
                    f"{name} placeholder mismatch: expected {sorted(expected)}, got {sorted(actual)}"
                )
        return MappingProxyType(values)
    except (OSError, UnicodeError, yaml.YAMLError, PromptConfigError) as exc:
        raise PromptConfigError(f"{path}: {exc}") from exc


@lru_cache(maxsize=1)
def active_config():
    path = Path(os.environ.get("BELIEFNAV_PROMPT_CONFIG", DEFAULT_PATH)).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve(), load_config(path)


def template(name):
    try:
        return active_config()[1][name]
    except KeyError:
        raise PromptConfigError("Unknown prompt: " + name) from None


def render(name, **values):
    text = template(name)
    expected = set(FIELDS[name])
    if set(values) != expected:
        raise PromptConfigError(
            f"{name} argument mismatch: expected {sorted(expected)}, got {sorted(values)}"
        )
    return PLACEHOLDER.sub(lambda match: str(values[match.group(1)]), text)


def fingerprint():
    payload = json.dumps(
        dict(active_config()[1]), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_worker(request):
    expected = request.get("prompt_config_sha256")
    if expected is not None and expected != fingerprint():
        raise PromptConfigError(
            "The main process and worker have different prompt configurations; restart the service or inference process"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Check or inspect model prompt configuration without loading models"
    )
    parser.add_argument(
        "--check", action="store_true", help="Validate all configuration entries and placeholders"
    )
    parser.add_argument(
        "--show", choices=sorted(FIELDS), help="Display the raw template for one prompt"
    )
    args = parser.parse_args()
    try:
        path, values = active_config()
        if args.show:
            print(template(args.show), end="")
        else:
            print(f"Valid configuration: {path}\nEntries: {len(values)}\nSHA256: {fingerprint()}")
    except PromptConfigError as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
