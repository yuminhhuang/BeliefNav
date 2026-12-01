import copy
import gzip
import hashlib
import json
import io
import os
from unittest.mock import patch
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beliefnav import stages
from beliefnav.models import Models
from beliefnav.common import canonical
from regression import equal


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    args = p.parse_args()
    with gzip.open(args.reference / "7/state.json.gz", "rt") as f:
        branch = json.load(f)
    output = ROOT / "validation/artifacts"
    checks = 0
    with tempfile.TemporaryDirectory(prefix="stage-", dir=output) as directory:
        cache = Path(directory)
        image_by_sha = {}
        for file in (output / "new-nav/branches/probe").rglob("*"):
            if file.suffix in (".jpg", ".png"):
                destination = cache / file.name
                shutil.copyfile(file, destination)
                image_by_sha[hashlib.sha256(file.read_bytes()).hexdigest()] = destination
        for h in range(2):
            prefix = copy.deepcopy(branch)
            prefix["trace"]["high_level_trace"] = prefix["trace"]["high_level_trace"][:h]
            expected = branch["trace"]["high_level_trace"][h]["direction_suffix"]["choice_review"]
            packet = {}
            for field, source in [
                ("views", "views"),
                ("history", "history"),
                ("stage_frames", "stage_images"),
            ]:
                packet[field] = copy.deepcopy(expected[source])
                for f in packet[field]:
                    f["path"] = str(image_by_sha[f["sha256"]])

            class Model:
                validate = staticmethod(Models.validate)
                observer = SimpleNamespace(
                    prompt="probe", config=lambda: {}, fingerprint=lambda cfg: "probe"
                )

                def fingerprint(self, providers):
                    return "stage-probe"

                def publish(self, *args):
                    pass

                def official(self, kind, question, state):
                    equal(question, expected["stage_choice"]["question"], "stage question")
                    equal(state, expected["stage_choice"]["request_state"], "stage API state")
                    original_call = expected["stage_choice"]["api_calls"][0]
                    payload = json.dumps(original_call["response"]).encode()

                    class Transport:
                        def open(self, request, timeout):
                            equal(
                                request.data,
                                canonical(original_call["request"]).encode(),
                                "Jev wire bytes",
                            )
                            assert request.full_url == "https://api.typesafe.ai/v1/systemone"
                            return io.BytesIO(payload)

                    with patch.dict(os.environ, {"TYPESAFE_API_KEY": "local-transport-test"}):
                        with patch("urllib.request.build_opener", return_value=Transport()):
                            result = Models(cache).official(kind, question, state)
                    equal(
                        result[0], expected["stage_choice"]["choice_answer"], "Jev response parser"
                    )
                    return result

                def captions(self, frames):
                    rows = expected["stage_choice"]["context"]["stage_evidence"]["rows"]
                    found = {
                        (r["decision_step"], v["camera_id"]): v for r in rows for v in r["views"]
                    }
                    return [
                        dict(
                            description=found[f["decision_step"], f["camera_id"]]["description"],
                            audit_url=found[f["decision_step"], f["camera_id"]][
                                "caption_audit_url"
                            ],
                        )
                        for f in frames
                    ]

                def local(self, family, role, cfg, context, paths):
                    assert family == "visual" and role == "camera"
                    equal(context["state"], expected["request_state"], "camera request state")
                    equal(
                        json.dumps(context["state"], ensure_ascii=False),
                        json.dumps(expected["request_state"], ensure_ascii=False),
                        "camera wire order",
                    )
                    equal(
                        context["questions"],
                        {"camera_view": expected["question"]},
                        "camera question",
                    )
                    equal(
                        hashlib.sha256(Path(paths[0]).read_bytes()).hexdigest(),
                        expected["local_output"]["contact_sheet_sha256"],
                        "camera sheet",
                    )
                    return copy.deepcopy(expected["local_output"])

            model = Model()
            model.cache = cache
            actual = stages.advisory(model, prefix, packet)
            equal(
                actual["choice_review"]["choice_answer"],
                expected["choice_answer"],
                "camera response",
            )
            checks += 1
    report = dict(
        status="passed",
        decisions=checks,
        comparison="exact equality",
        scope="Final stage/camera request text, causal state and contact-sheet bytes; frozen response transport.",
    )
    (ROOT / "validation/stages.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
