import argparse
import copy
import gzip
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from pipeline_replay import ReplayModels, numeric_payload, ray_evidence
from regression import equal, ROOT
from beliefnav.common import digest
from beliefnav.pipeline import ObservationBank
from ablations.r2 import Agent as R2
from ablations.v4 import Agent as V4
from ablations.r3 import Agent as R3
from ablations.r3_gmm import Agent as GMM


class Responses(ReplayModels):
    def ask(self, branch, slot, provider, question, groups, state, scope, *, extra=None):
        evidence = [
            [{k: f.get(k) for k in ("decision_step", "camera_id", "sha256")} for f in g]
            for g in groups
        ]
        if slot == "fork_location":
            saved = self.saved["fork_choice"]
        elif slot == "qj_fork":
            saved = self.saved["probabilistic_robot"]["fork_estimation"]["audit"]
        elif slot.startswith("observed_"):
            saved = self.saved["observed_choices"].get(slot.split("_")[1], {})
        else:
            saved = {}
        keys = list(question["criteria"])
        answer = saved.get("choice_answer")
        if not answer or set(answer["probabilities"]) != set(keys):
            probabilities = dict.fromkeys(keys, 1 / len(keys))
            answer = dict(type="choice", choice=keys[0], probabilities=probabilities)
        result = dict(
            slot=slot,
            provider=provider,
            fingerprint=self.fingerprint(["visual_jev"]),
            decision_step=len(branch["trace"]["high_level_trace"]),
            question=question,
            request_state=state,
            evidence=evidence,
            choice_answer=copy.deepcopy(answer),
            created_at=0,
            new_api_calls=0,
            request_hash=digest(dict(question=question, state=state, evidence=evidence)),
            **(extra or {}),
        )
        if len(keys) == 1:
            result["skip_reason"] = "single_option_no_model_request"
        self.calls.append(
            dict(
                slot=slot,
                question=question,
                state=state,
                evidence=evidence,
                wire_state=json.dumps(state, ensure_ascii=False)
                if provider == "visual_jev"
                else None,
            )
        )
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--legacy", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.legacy / "ETP-R1/failure_viewer"))
    import node_score_runtime as old
    import qj_gmm_observation
    from beliefnav.core import ray_observations
    import candidate_selection

    qj_gmm_observation.additional = ray_observations.additional = ray_evidence
    results = []
    with gzip.open(args.reference / "7/state.json.gz", "rt") as f:
        branch = json.load(f)
    history = branch["trace"]["high_level_trace"]
    for klass in [R2, V4, R3, GMM]:
        decisions = 0
        for h, step in enumerate(history[:3]):
            saved = step["topology_snapshot"]["node_score_pipeline"]
            prefix = copy.deepcopy(branch)
            prefix.pop("node_score_fingerprint", None)
            prefix["trace"]["high_level_trace"] = copy.deepcopy(history[:h])
            prefix["intervention"]["direction_suffix"].update(
                klass.direction_contract, node_scoring=klass.definition
            )
            packets = [
                dict(views=s["direction_suffix"]["choice_review"]["views"])
                for s in history[: h + 1]
            ]
            bank = ObservationBank(packets)
            before = Responses(saved)
            old.ScoreModels = lambda *args: before
            old.ObservationBank = lambda *args: bank
            old.fingerprint = lambda *args: "ablation-regression"
            runtime = SimpleNamespace(
                node_choice_services=(
                    SimpleNamespace(release_unused=lambda *args: None),
                    lambda text: None,
                    threading.Event(),
                ),
                ghost_observation_history=[s["topology_snapshot"] for s in history[:h]],
            )
            pose = dict(position=step["position_before"], rotation=step["rotation_xyzw_before"])
            a = copy.deepcopy(step["topology_snapshot"])
            b = copy.deepcopy(a)
            expected = old.prepare(
                runtime, copy.deepcopy(prefix), a, pose, step["direction_suffix"]
            )
            after = Responses(saved)
            actual = klass().score(after, bank, prefix, b, pose, step["direction_suffix"])
            equal(
                sorted(before.calls, key=lambda c: c["slot"]),
                sorted(after.calls, key=lambda c: c["slot"]),
                "requests",
            )
            for key in ["channels", "cohorts", "top_two_steps"]:
                equal(
                    numeric_payload(expected[key]),
                    numeric_payload(actual[key]),
                    klass.name + "/" + str(h) + "/" + key,
                )
            if klass is GMM:
                for key in ["task", "locals", "fork", "scores", "state_digest"]:
                    equal(
                        expected["probabilistic_robot"][key],
                        actual["probabilistic_robot"][key],
                        key,
                    )
            expected_choice = candidate_selection.choose(
                a, dict(mode="observed", s_scope="latest", stop_rule="policy"), h
            )
            actual_choice = klass.select(b, h)
            equal(expected_choice["selected_index"], actual_choice["selected_index"], "action")
            decisions += 1
            print(klass.name, h, "exact", flush=True)
        results.append(dict(algorithm=klass.name, decisions=decisions))
    report = dict(
        status="passed",
        comparison="exact equality (zero tolerance)",
        variants=results,
        scope="Full orchestration of four independent ablations versus current original source, using frozen or deterministic model-response fixtures at the I/O boundary. No fresh API trajectory claim.",
    )
    (ROOT / "validation/ablations.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
