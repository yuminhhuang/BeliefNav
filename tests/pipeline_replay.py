import argparse
import copy
import gzip
import json
import sys
import threading
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beliefnav.agent import Agent
from beliefnav.models import Models
from beliefnav.common import digest
from beliefnav.pipeline import ObservationBank
from regression import equal


class ReplayModels:
    validate = staticmethod(Models.validate)

    def __init__(self, saved):
        self.saved = saved
        self.calls = []
        self.observer = type("Observer", (), dict(prompt=""))()

    def publish(self, *args):
        pass

    def release(self):
        pass

    def check(self):
        pass

    def progress(self, text):
        pass

    def fingerprint(self, providers):
        records = [self.saved["fork_choice"]] + list(self.saved["observed_choices"].values())
        return next((a["fingerprint"] for a in records if a.get("provider") == providers[0]))

    def ask(self, branch, slot, provider, question, groups, state, scope, *, extra=None):
        if slot == "fork_location":
            expected = self.saved["fork_choice"]
        elif slot == "qj_fork":
            expected = self.saved["probabilistic_robot"]["fork_estimation"]["audit"]
        elif slot.startswith("observed_"):
            expected = self.saved["observed_choices"][slot.split("_")[1]]
        elif slot == "qj_verify":
            evidence = [
                [{k: f.get(k) for k in ("decision_step", "camera_id", "sha256")} for f in g]
                for g in groups
            ]
            expected = dict(
                slot=slot,
                provider=provider,
                decision_step=len(branch["trace"]["high_level_trace"]),
                question=question,
                request_state=state,
                evidence=evidence,
                fingerprint="frozen-verification-fixture",
                request_hash=digest(dict(question=question, state=state, evidence=evidence)),
                created_at=0,
                choice_answer=dict(
                    type="choice", choice="3", probabilities={"1": 0.25, "2": 0.35, "3": 0.4}
                ),
                new_api_calls=0,
                **extra,
            )
        else:
            raise AssertionError("Unexpected model request: " + slot)
        equal(question, expected["question"], slot + " question")
        equal(state, expected["request_state"], slot + " state")
        evidence = [
            [{k: f.get(k) for k in ("decision_step", "camera_id", "sha256")} for f in g]
            for g in groups
        ]
        equal(evidence, expected["evidence"], slot + " causal images")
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
        return copy.deepcopy(expected)

    def captions(self, frames):
        return [
            dict(
                description="Task-free regression observation of visible indoor structure.",
                image_sha256=f["sha256"],
                decision_step=f["decision_step"],
            )
            for f in frames
        ]

    def descriptors(self, packets, **kwargs):
        records = self.saved["probabilistic_robot"]["fork_estimation"]["audit"]["descriptors"]
        assert [p["views"][0]["decision_step"] for p in packets] == [
            d["decision_step"] for d in records
        ]
        return copy.deepcopy(records)

    def cached_descriptors(self, packets):
        text = self.saved["probabilistic_robot"]["fork_estimation"]["state_estimation"]["ledger"][
            -1
        ]["text"]
        records = []
        for packet in packets:
            source = text["sources"][str(packet["views"][0]["decision_step"])]
            descriptions = {r["image"]: r["description"] for r in source["routes"]}
            records.append(
                dict(
                    description=source["panorama"],
                    caption_sources=[
                        dict(
                            image_sha256=f["sha256"],
                            description=descriptions.get(
                                f["sha256"], "DESCRIPTION UNAVAILABLE: no existing caption"
                            ),
                        )
                        for f in packet["views"]
                    ],
                    cache_only=True,
                )
            )
        return records


def numeric_payload(value):
    if isinstance(value, dict):
        return {k: numeric_payload(v) for (k, v) in value.items() if k != "observed_memory_reuse"}
    if isinstance(value, list):
        return [numeric_payload(v) for v in value]
    return value


def ray_evidence(observer, profile, history_frames, actions, frames, grounded):
    rays = []
    for f, g in zip(frames, grounded):
        ray = g["observed_waypoint_rays"]
        sha = digest(dict(image=f["sha256"], rays=ray))
        rays.append(
            dict(
                description="A visible passage beside a wall.",
                image_sha256s=[f["sha256"]],
                rendered_image_sha256=sha,
                render=dict(source_sha256=f["sha256"], rendered_sha256=sha, rays=ray),
            )
        )
    return (None, rays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy / "ETP-R1/failure_viewer"))
    import node_score_runtime as old
    import qj_fork_estimator_runtime as old_state
    import qj_gmm_observation as old_observations
    from beliefnav.core import ray_observations as new_observations

    old_observations.additional = new_observations.additional = ray_evidence
    old_state.cached_descriptors = lambda models, packets: models.cached_descriptors(packets)
    count = 0
    requests = 0
    stops = 0
    single = 0
    contrasts = 0
    for ep, indices in [("7", range(5)), ("13", range(4)), ("247", range(4))]:
        with gzip.open(args.reference / ep / "state.json.gz", "rt") as f:
            branch = json.load(f)
        history = branch["trace"]["high_level_trace"]
        for h in indices:
            step = history[h]
            saved = step["topology_snapshot"]["node_score_pipeline"]
            prefix = copy.deepcopy(branch)
            prefix["trace"]["high_level_trace"] = copy.deepcopy(history[:h])
            prefix.pop("node_score_fingerprint", None)
            packets = [
                {"views": s["direction_suffix"]["choice_review"]["views"]} for s in history[: h + 1]
            ]
            bank = ObservationBank(packets)
            before = ReplayModels(saved)
            old.ScoreModels = lambda *args: before
            old.ObservationBank = lambda *args: bank
            old.fingerprint = lambda *args: "frozen-regression"
            runtime = SimpleNamespace(
                node_choice_services=(
                    SimpleNamespace(release_unused=lambda *args: None),
                    lambda text: None,
                    threading.Event(),
                ),
                ghost_observation_history=[s["topology_snapshot"] for s in history[:h]],
            )
            pose = dict(position=step["position_before"], rotation=step["rotation_xyzw_before"])
            old_snapshot = copy.deepcopy(step["topology_snapshot"])
            expected = old.prepare(
                runtime, copy.deepcopy(prefix), old_snapshot, pose, step["direction_suffix"]
            )
            models = ReplayModels(saved)
            snapshot = copy.deepcopy(step["topology_snapshot"])
            result = Agent().score(models, bank, prefix, snapshot, pose, step["direction_suffix"])
            equal(
                sorted(models.calls, key=lambda c: c["slot"]),
                sorted(before.calls, key=lambda c: c["slot"]),
                "model requests",
            )
            for key in ["channels", "top_two_steps", "cohorts"]:
                equal(
                    numeric_payload(result[key]),
                    numeric_payload(expected[key]),
                    ep + "/" + str(h) + "/" + key,
                )
            actual = result["probabilistic_robot"]
            reference = expected["probabilistic_robot"]
            for key in ["identity", "task", "locals", "fork", "scores", "state_digest"]:
                equal(actual[key], reference[key], ep + "/" + str(h) + "/" + key)
            a = actual["fork_estimation"]["state_estimation"]
            b = reference["fork_estimation"]["state_estimation"]
            equal(a, b, "complete state estimation")
            chosen = Agent.select(snapshot, h, budget_exhausted=h >= 14)
            import candidate_selection

            old_chosen = candidate_selection.choose(
                old_snapshot,
                dict(mode="observed", s_scope="latest", stop_rule="policy"),
                h,
                budget_exhausted=h >= 14,
            )
            equal(chosen["selected_index"], old_chosen["selected_index"], "selected action")
            count += 1
            requests += len(models.calls)
            stops += a["status"] == "skipped_native_stop"
            single += actual["fork_estimation"]["status"] == "single_source_no_request"
            contrasts += actual["verification"]["status"] == "completed"
            print("Complete decision", ep, h, "exact", flush=True)
    report = dict(
        status="passed",
        comparison="exact equality (zero tolerance)",
        decisions=count,
        model_requests_checked=requests,
        single_source_decisions=single,
        native_stop_decisions=stops,
        local_contrasts=contrasts,
        scope="Original current source versus complete final Agent.score. Frozen causal prefixes and stage/camera/fork/R responses; deterministic task-free caption/ray and Choice fixtures at the local-verification I/O boundary. All decisions, prompts, posterior state and selected actions compared; this does not assert fresh API trajectory equivalence.",
    )
    (ROOT / "validation/pipeline.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
