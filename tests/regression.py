import argparse
import copy
import gzip
import importlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beliefnav import pipeline, prompts, stages
from beliefnav.common import digest
from beliefnav.core import scoring, projection, reassessment, robot, local_belief, state_runtime
from beliefnav.agent import Agent as Final
from ablations.r2 import Agent as R2
from ablations.v4 import Agent as V4
from ablations.r3 import Agent as R3
from ablations.r3_gmm import Agent as GMM


def equal(a, b, label):
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), (label, "keys", set(a) ^ set(b))
        for key in a:
            equal(a[key], b[key], label + "." + str(key))
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), (label, "length")
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, label + "[" + str(i) + "]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        np.testing.assert_array_equal(a, b, err_msg=label)
    else:
        assert a == b, (label, a, b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--episodes", nargs="+", default=["7", "13", "247"])
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--report", type=Path, default=ROOT / "validation/regression.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy / "ETP-R1/failure_viewer"))
    old = importlib.import_module("node_score_pipeline")
    old_projection = importlib.import_module("ghost_view_scores")
    old_reassessment = importlib.import_module("observed_view_scores")
    old_robot = importlib.import_module("qj_robot")
    old_local = importlib.import_module("qj_gmm_state")
    importlib.import_module("qj_fork_estimator_runtime")
    old_estimators = importlib.import_module("qj_fork_estimators")
    old_selection = importlib.import_module("candidate_selection")
    old_direction = importlib.import_module("staged_direction_choice")
    old_stage = importlib.import_module("stage_focus")
    old_observed = importlib.import_module("observed_wording")
    files = args.states or args.legacy / "experiments/paper_replay100_20261029/reference_states"
    count = dict(
        decisions=0,
        variant_decisions=0,
        projections=0,
        reassessments=0,
        local_states=0,
        contrasts=0,
        dynamic_states=0,
        prompts=0,
        selections=0,
    )
    for ep in args.episodes:
        with gzip.open(files / ep / "state.json.gz", "rt") as stream:
            branch = json.load(stream)
        history = branch["trace"]["high_level_trace"]
        for h, step in enumerate(history[: args.steps]):
            print("Replay", ep, h, flush=True)
            saved = step["topology_snapshot"].get("node_score_pipeline")
            if not saved:
                continue
            count["decisions"] += 1
            graphs = [s["topology_snapshot"] for s in history[: h + 1]]
            poses = [
                dict(position=s["position_before"], rotation=s["rotation_xyzw_before"])
                for s in history[: h + 1]
            ]
            prefix = copy.deepcopy(branch)
            prefix["trace"]["high_level_trace"] = copy.deepcopy(history[:h])
            direction = step["direction_suffix"]
            locals_ = {}
            for k, g in enumerate(graphs):
                evidence = saved["local_projections"][k]
                record = {"provider": "visual_jev"}
                pair = (evidence["camera_weights"], evidence["weight_semantics"])
                a = old_projection._local(g, record, poses[k], k, all_nodes=True, evidence=pair)
                b = projection._local(g, record, poses[k], k, all_nodes=True, evidence=pair)
                equal(a, b, f"{ep}/{h}/projection/{k}")
                locals_[k] = b
                count["projections"] += 1
            stage = direction["choice_review"]["stage_choice"]
            subtask = stage["decision"]["current_subtask"]
            task = branch["trace"]["instruction"]
            old_q = old_direction.question_for(task, subtask, usage_mode="advisory")
            options = stages.camera_inputs(prefix, {"history": []}, stage)[0]
            equal(
                old_q,
                prompts.advisory_camera_question(task, subtask, options),
                "advisory camera prompt",
            )
            equal(
                old_direction.question_for(task, subtask, usage_mode="neutral"),
                prompts.neutral_camera_question(task, options),
                "neutral camera prompt",
            )
            if stage.get("backend") != "single_subtask":
                equal(
                    old_stage.question_for(stage["context"]),
                    prompts.timeline_question(stage["context"]),
                    "timeline prompt",
                )
            count["prompts"] += 3
            for klass in (R2, V4, R3, GMM, Final):
                cfg = klass.definition
                (a, own_a) = old.make_cohorts(graphs, locals_, cfg)
                (b, own_b) = scoring.make_cohorts(graphs, locals_)
                equal(a, b, "cohorts")
                equal(own_a, own_b, "ownership")
                for k, audit in saved["observed_choices"].items():
                    if not audit.get("choice_answer"):
                        continue
                    k = int(k)
                    old_reassessment.apply(a[k], copy.deepcopy(audit), graphs[k], poses[k])
                    reassessment.apply(b[k], copy.deepcopy(audit), graphs[k], poses[k])
                    equal(a[k], b[k], "reassessment")
                    count["reassessments"] += 1
                    expected = old_observed.expected(audit)
                    packets = []
                    for j in range(h + 1):
                        views = copy.deepcopy(
                            history[j]["direction_suffix"]["choice_review"]["views"]
                        )
                        packets.append({"views": views})
                    (identity, frames, q, state) = pipeline.observed_inputs(
                        prefix, graphs[-1], b[k], pipeline.ObservationBank(packets)
                    )
                    equal(expected, (q, state), "reassessment prompt")
                    count["prompts"] += 1
                bfs_a = {
                    "S": old.bfs_coefficients(graphs, locals_),
                    "T": old.bfs_coefficients(
                        graphs, {k: c["bfs_local"] for (k, c) in enumerate(a)}
                    ),
                }
                bfs_b = {
                    "S": scoring.bfs_coefficients(graphs, locals_),
                    "T": scoring.bfs_coefficients(
                        graphs, {k: c["bfs_local"] for (k, c) in enumerate(b)}
                    ),
                }
                equal(bfs_a, bfs_b, "BFS")
                raw = saved["fork_choice"]["choice_answer"]
                channels_a = {ch: old.modulate(a, cfg, raw, bfs_a[ch], ch) for ch in ("S", "T")}
                channels_b = {ch: scoring.fork_modulate(b, raw, bfs_b[ch], ch) for ch in ("S", "T")}
                if klass is R2:
                    channels_b["T"] = scoring.bfs_modulate(b, bfs_b["T"], "T")
                equal(channels_a, channels_b, "S/T")
                count["variant_decisions"] += 1
                snap_a = copy.deepcopy(graphs[-1])
                snap_b = copy.deepcopy(graphs[-1])
                ra = dict(
                    copy.deepcopy(saved),
                    request=cfg,
                    cohorts=a,
                    channels=channels_a,
                    bfs_by_channel=bfs_a,
                    local_projections=list(locals_.values()),
                )
                rb = dict(
                    copy.deepcopy(saved),
                    request=cfg,
                    cohorts=b,
                    channels=channels_b,
                    bfs_by_channel=bfs_b,
                    local_projections=list(locals_.values()),
                )
                if klass in (GMM, Final):
                    old_prior = old_robot.begin(prefix, ra, direction)
                    new_prior = robot.begin(prefix, rb, direction)
                    equal(ra["probabilistic_robot"], rb["probabilistic_robot"], "begin")
                    equal(old_prior, new_prior, "previous")
                    base = saved["probabilistic_robot"]["fork_estimation"].get(
                        "base_fork", saved["probabilistic_robot"]["fork"]
                    )
                    for r in (ra, rb):
                        r["probabilistic_robot"]["fork"] = copy.deepcopy(base)
                        r["probabilistic_robot"]["fork_estimation"] = copy.deepcopy(
                            saved["probabilistic_robot"]["fork_estimation"]
                        )
                        r["probabilistic_robot"]["state_digest"] = "regression-completed"
                    old_robot.local_states(ra, graphs, poses, old_prior)
                    robot.local_states(rb, graphs, poses, new_prior)
                    equal(
                        ra["probabilistic_robot"]["locals"],
                        rb["probabilistic_robot"]["locals"],
                        "local GMM",
                    )
                    count["local_states"] += len(rb["probabilistic_robot"]["locals"])
                    old_robot.apply_scores(ra)
                    robot.apply_scores(rb)
                    equal(ra["channels"], rb["channels"], "posterior channels")
                    equal(
                        old_robot.review_target(ra["probabilistic_robot"]),
                        robot.review_target(rb["probabilistic_robot"]),
                        "disambiguation gate",
                    )
                    verification = saved["probabilistic_robot"].get("verification", {})
                    if (
                        verification.get("status") == "completed"
                        and verification.get("target", {}).get("kind") == "local"
                    ):
                        audit = verification["audit"]
                        target = verification["target"]
                        source = str(target["source_step"])
                        (first, second) = target["candidates"]
                        semantic = {
                            k: audit[k]
                            for k in (
                                "question",
                                "request_state",
                                "evidence",
                                "provider",
                                "fingerprint",
                            )
                        }
                        probs = [
                            audit["choice_answer"]["probabilities"][k] for k in ("1", "2", "3")
                        ]
                        aa = old_local.assimilate(
                            ra["probabilistic_robot"]["locals"][source],
                            first,
                            second,
                            probs,
                            digest(semantic),
                            audit["request_hash"],
                        )
                        bb = local_belief.assimilate(
                            rb["probabilistic_robot"]["locals"][source],
                            first,
                            second,
                            probs,
                            digest(semantic),
                            audit["request_hash"],
                        )
                        equal(aa, bb, "full posterior contrast")
                        equal(
                            old_local.samples(aa, "regression", 1024).tolist(),
                            local_belief.samples(bb, "regression", 1024).tolist(),
                            "GMM random stream",
                        )
                        count["contrasts"] += 1
                    if klass is Final:
                        info = saved["probabilistic_robot"]["fork_estimation"]
                        estimator = info.get("state_estimation", {})
                        if estimator.get("status") == "completed":
                            ledger = estimator["ledger"]
                            aa = old_estimators.estimate("dynamic_reference_guard", ledger)
                            bb = state_runtime.estimate(ledger)
                            equal(aa, bb, "dynamic joint state")
                            count["dynamic_states"] += 1
                        for r in (ra, rb):
                            r["probabilistic_robot"] = copy.deepcopy(saved["probabilistic_robot"])
                        old_robot.apply_scores(ra)
                        robot.apply_scores(rb)
                        equal(ra["channels"], rb["channels"], "final readout")
                ra["phase"] = rb["phase"] = "complete"
                old.attach(snap_a, ra)
                scoring.attach(snap_b, rb)
                expected = old_selection.choose(
                    snap_a,
                    {"mode": "observed", "s_scope": "latest", "stop_rule": "policy"},
                    h,
                    budget_exhausted=h >= 14,
                )
                actual = klass.select(snap_b, h, budget_exhausted=h >= 14)
                equal(expected["selected_index"], actual["selected_index"], "selected action")
                equal(expected["reason"], actual["reason"], "STOP reason")
                count["selections"] += 1
    report = dict(
        status="passed",
        comparison="exact equality (zero tolerance)",
        episodes=args.episodes,
        counts=count,
        scope="Frozen causal observations and model responses; five numerical pipelines, prompts, review gates, local posterior sampling, dynamic joint states and selected actions.",
        fresh_model_inference=False,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
