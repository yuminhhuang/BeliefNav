import argparse
import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beliefnav import settings, prompts
from beliefnav.prompt_config import render as prompt_text
from beliefnav.frames import camera_sheet


def stable(value):
    ignored = {"inference_seconds", "generation_seconds", "peak_allocated_gib", "peak_reserved_gib"}
    if isinstance(value, dict):
        return {k: stable(v) for (k, v) in value.items() if k not in ignored}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["visual", "qwen"])
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy / "MilestoneChecker"))
    with gzip.open(args.reference / "7/state.json.gz", "rt") as f:
        branch = json.load(f)
    step = branch["trace"]["high_level_trace"][0]
    audit = step["direction_suffix"]["choice_review"]
    cache = ROOT / "validation/artifacts/new-nav"
    frames = copy.deepcopy(audit["views"])
    for frame in frames:
        path = next(
            cache.glob("branches/probe/direction_frames/H0_camera" + frame["camera_id"] + "_*.png")
        )
        assert hashlib.sha256(path.read_bytes()).hexdigest() == frame["sha256"]
        frame["path"] = str(path)
    output = ROOT / "validation/artifacts/model-probe"
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    if args.family == "visual":
        from beliefnav.workers.visual import VisualJev, CameraVisualJev, ScoreVisual
        from milestone_checker.visual_jev_worker import VisualJev as OldVisual
        from milestone_checker.camera_direction_worker import CameraVisualJev as OldCamera
        from milestone_checker.node_score_worker import ScoreVisual as OldScore

        cfg = settings.visual_config()
        model = VisualJev(cfg)
        sheet = output / "camera.png"
        camera_sheet(frames, [], sheet)
        cases.append(
            (
                "camera",
                CameraVisualJev,
                OldCamera,
                dict(
                    context=dict(
                        camera_choice_protocol="camera-choice-direction-v1",
                        state=audit["request_state"],
                        questions={"camera_view": audit["question"]},
                    ),
                    image_paths=[str(sheet)],
                ),
            )
        )
        observed = step["topology_snapshot"]["node_score_pipeline"]["observed_choices"]["0"]
        by_id = {f["camera_id"]: f for f in frames}
        selected = [by_id[v["camera_id"]] for v in observed["view_options"]]
        sheet = output / "observed.png"
        prompts.sheet_for(
            [[f] for f in selected],
            [str(i + 1) + " | camera " + f["camera_id"] for (i, f) in enumerate(selected)],
            sheet,
        )
        cases.append(
            (
                "score",
                ScoreVisual,
                OldScore,
                dict(
                    context=dict(
                        node_score_protocol="node-score-pipeline-v1",
                        slot="observed_0",
                        state=observed["request_state"],
                        questions={"observed_0": observed["question"]},
                    ),
                    image_paths=[str(sheet)],
                ),
            )
        )
        stage = audit["stage_choice"]
        question = prompts.legacy_stage_question(
            branch["trace"]["instruction"], stage["context"]["jev_plan"]
        )
        panorama = next(cache.glob("branches/probe/review_frames/H0_*.jpg"))
        cases.append(
            (
                "stage",
                VisualJev,
                OldVisual,
                dict(
                    context=dict(
                        questions={"current_subtask": question},
                        state=dict(
                            original_instruction=branch["trace"]["instruction"],
                            camera_layout="panorama",
                        ),
                        observations=[dict(decision_step=0)],
                        contact_sheet_path=str(output / "stage.png"),
                        choice_prompt_version="v2",
                    ),
                    image_paths=[str(panorama)],
                ),
            )
        )
    else:
        from beliefnav.workers.qwen import LocalVLM, Descriptor
        from milestone_checker.vlm_worker import LocalVLM as OldCaption
        from milestone_checker.panorama_descriptor_worker import Descriptor as OldDescriptor

        model = Descriptor(settings.qwen_config())
        cases.append(
            (
                "caption",
                LocalVLM,
                OldCaption,
                dict(
                    context=dict(
                        observations=[dict(decision_step=0, image_sha256=frames[0]["sha256"])],
                        camera_layout="monocular",
                    ),
                    image_paths=[frames[0]["path"]],
                    prompt=prompts.OBSERVER_PROMPT + prompt_text("observer.single_camera_suffix"),
                ),
            )
        )
        cases.append(
            (
                "summary",
                Descriptor,
                OldDescriptor,
                dict(
                    context=dict(
                        observations=[],
                        unordered_caption_set=sorted(
                            [
                                "A white hallway with a doorway and a wooden floor.",
                                "A stairway rises beside a white wall.",
                            ]
                        ),
                    ),
                    image_paths=[],
                    prompt=prompts.DESCRIPTOR_PROMPT,
                ),
            )
        )
    results = []
    for name, new_class, old_class, request in cases:
        if name == "summary":
            model.config = dict(model.config, max_new_tokens=1536)
        old = object.__new__(old_class)
        old.__dict__.update(model.__dict__)
        a = old_class.review(old, copy.deepcopy(request))
        b = new_class.review(model, copy.deepcopy(request))
        assert stable(a) == stable(b), (name, stable(a), stable(b))
        (output / (args.family + "-" + name + ".json")).write_text(json.dumps(stable(b), indent=2))
        results.append(
            dict(
                role=name,
                status="passed",
                input_tokens=b.get("usage", {}).get("input_tokens"),
                output_tokens=b.get("usage", {}).get("output_tokens"),
            )
        )
        print(name, "exact", flush=True)
    report = dict(
        status="passed",
        comparison="exact equality except runtime and GPU memory counters",
        family=args.family,
        scope="Fresh inference through original and extracted worker methods on shared public weights; no paid API calls.",
        roles=results,
    )
    (ROOT / ("validation/" + args.family + "-models.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
