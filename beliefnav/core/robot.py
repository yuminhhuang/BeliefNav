from ..prompt_config import render as prompt_text
import copy
import numpy as np
from . import belief as math, local_belief as gmm_local
from ..common import ReviewPaused, digest
from ..evidence import semantic_fields


def task_instruction(branch):
    return branch["trace"]["instruction"]


PROTOCOL = math.PROTOCOL


def identity(branch, cfg):
    hint = branch["intervention"]["direction_suffix"]
    cfg = {k: v for (k, v) in cfg.items() if k != "qj_fork_readout"}
    return digest(
        {
            "protocol": PROTOCOL,
            "episode": branch["episode_id"],
            "task": task_instruction(branch),
            "config": cfg,
            "stages": hint.get("subinstructions", []),
            "provider": hint.get("provider"),
            "stage_provider": hint.get("stage_provider"),
            "stage_use_mode": hint.get("stage_use_mode"),
        }
    )


def prior_state(branch, key):
    history = branch["trace"]["high_level_trace"]
    if not history:
        return None
    last = history[-1]
    saved = ((last.get("topology_snapshot") or {}).get("node_score_pipeline") or {}).get(
        "probabilistic_robot"
    )
    if (
        not saved
        or saved.get("identity") != key
        or saved.get("protocol") != PROTOCOL
        or (saved.get("decision_step") != len(history) - 1)
    ):
        return None
    return copy.deepcopy(saved)


def image_evidence(audit):
    found = set()

    def collect(value):
        if isinstance(value, dict):
            for name in ("sha256", "image_sha256"):
                if isinstance(value.get(name), str):
                    found.add(value[name])
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    for field in ("evidence", "views", "stage_images", "context"):
        collect(audit.get(field))
    return sorted(found)


def task_state(branch, stage, previous=None):
    if not stage or not stage.get("choice_answer"):
        return None
    spans = branch["intervention"]["direction_suffix"].get("subinstructions", [])
    ps = stage["choice_answer"]["probabilities"]
    keys = [chr(65 + i) for i in range(len(spans))]
    if not keys or set(ps) != set(keys):
        return None
    key = digest(
        {"task": task_instruction(branch), "spans": spans, "protocol": PROTOCOL, "role": "stage"}
    )
    state = math.update_simplex(
        previous,
        keys,
        ps,
        image_evidence(stage),
        key,
        learned=stage.get("inference_performed") is not False
        and stage.get("backend") != "single_subtask",
    )
    state["subtasks"] = dict(zip(keys, spans))
    return state


def begin(branch, result, direction):
    cfg = result["request"]
    key = identity(branch, cfg)
    previous = prior_state(branch, key)
    stage = (direction.get("choice_review") or {}).get("stage_choice")
    task = task_state(branch, stage, (previous or {}).get("task"))
    drift = 0.0
    old = (previous or {}).get("task")
    if task and old and (task["keys"] == old["keys"]):
        drift = sum((abs(task["weights"][k] - old["weights"][k]) for k in task["keys"])) / 2
    history = branch["trace"]["high_level_trace"]
    feedback = None
    if history:
        last = history[-1]
        start = np.asarray(last["position_before"])
        end = np.asarray(last["position_after"])
        feedback = {
            "from_step": len(history) - 1,
            "selected_vp": last.get("selected_vp"),
            "displacement_m": float(np.linalg.norm(end - start)),
            "low_level_action_count": len(last.get("low_level_actions", [])),
            "task_belief_change": drift,
            "semantics": "executed motion and new semantic belief, not ground-truth progress or completion",
        }
    result["probabilistic_robot"] = {
        "protocol": PROTOCOL,
        "identity": key,
        "decision_step": result["decision_step"],
        "evidence_identity": identity(
            branch,
            {k: v for (k, v) in cfg.items() if k not in ("qj_fork_estimator", "qj_fork_readout")},
        ),
        "mode": cfg["probabilistic_robot"],
        "model": copy.deepcopy(math.MODEL),
        "task": task,
        "local_reliability": "gmm_disambiguation",
        "gmm_update": "full_posterior",
        "fork_mode": "live_routes_raw_prior_point",
        "fork_estimator": cfg.get("qj_fork_estimator", "b"),
        "local_model": copy.deepcopy(gmm_local.MODEL),
        "task_drift": drift,
        "feedback": feedback,
        "fork": None,
        "locals": {},
        "verification": {"status": "not_evaluated", "max_requests": 1},
        "assistance": False,
        "native_stop_unchanged": True,
    }
    return previous


def task_hint(robot):
    task = robot.get("task")
    if not task or len(task["keys"]) < 2:
        return None
    return [
        {"subtask": task["subtasks"][k], "belief_weight": task["weights"][k]} for k in task["keys"]
    ]


def fork_prompt(question, state, robot, branch):
    hint = task_hint(robot)
    if not hint:
        return (question, state)
    state = copy.deepcopy(state)
    state["task_belief"] = hint
    state["task_belief_semantics"] = prompt_text("task_belief.semantics")
    question = dict(
        question,
        instructions=question["instructions"] + prompt_text("task_belief.suffix"),
    )
    return (question, state)


def fork_answer(robot, steps):
    weights = robot["fork"]["weights"]
    return {
        "type": "choice",
        "choice": str(max(range(len(steps)), key=lambda i: weights[str(steps[i])]) + 1),
        "probabilities": {str(i + 1): weights[str(h)] for (i, h) in enumerate(steps)},
        "derived": True,
        "semantics": "derived source weights; original Jev response is immutable",
    }


def measurement(audit, cohort, graph, pose):
    from .reassessment import _apply_single

    c = copy.deepcopy(cohort)
    _apply_single(c, audit, graph, pose)
    semantic = semantic_fields(
        audit, ("question", "evidence", "provider", "fingerprint", "view_options", "none_option_id")
    )
    return {
        "identity": digest(semantic),
        "scores": c["observed"],
        "covariance": math.projection_covariance(
            c["observed_view_projection"], cohort["owned_ghosts"]
        ).tolist(),
        "learned": not bool(audit.get("skip_reason")),
        "request_hash": audit.get("request_hash"),
        "role": "reassessment",
        "provider": audit.get("provider"),
    }


def local_states(result, graphs, poses, previous):
    robot = result["probabilistic_robot"]
    for c in result["cohorts"]:
        h = c["step"]
        ghosts = c["owned_ghosts"]
        if not ghosts:
            continue
        local = result["local_projections"][h]
        if not local or any((c["projected"].get(g) is None for g in ghosts)):
            raise ReviewPaused(
                "The probabilistic robot lacks the actual direct projection for source H; scores cannot be fabricated."
            )
        key = digest(
            {
                "task": robot.get("evidence_identity", robot["identity"]),
                "source": h,
                "pose": local["source_pose"],
                "camera_weights": local["camera_weights"],
            }
        )
        audit = result["observed_choices"].get(str(h)) or {}
        items = []
        for a in audit.get("memory_answers") or ([audit] if audit.get("choice_answer") else []):
            if not a.get("view_options") or a.get("skip_reason"):
                continue
            items.append(measurement(a, c, graphs[h], poses[h]))
        old = (previous or {}).get("locals", {}).get(str(h))
        state = gmm_local.update(old, ghosts, c["projected"], key, items)
        state["source_step"] = h
        state["request_hashes"] = [v["request_hash"] for v in items]
        robot["locals"][str(h)] = state


def apply_scores(result):
    from .scoring import fork_modulate, bfs_modulate

    robot = result["probabilistic_robot"]
    result["request"]
    for c in result["cohorts"]:
        state = robot["locals"].get(str(c["step"]))
        if state:
            c.setdefault("pre_belief_observed", copy.deepcopy(c["observed"]))
            c["observed"] = dict(zip(state["keys"], state["mean"]))
            c["observed_origin"] = "qj_" + robot["local_reliability"] + "_before_single_fork"
    answer = fork_answer(robot, result["fork_candidate_steps"])
    result["channels"] = {
        ch: fork_modulate(result["cohorts"], answer, result["bfs_by_channel"][ch], ch)
        for ch in ("S", "T")
    }
    robot["scores"] = math.score_beliefs(
        robot["fork"],
        robot["locals"],
        [robot.get("evidence_identity", robot["identity"]), result["decision_step"]],
    )
    for g, row in robot["scores"]["scores"].items():
        value = result["channels"]["T"]["scores"][g]["score"]
        if abs(value - row["mean"]) > 1e-08:
            raise ReviewPaused(
                "Probabilistic T is inconsistent with a single application of fork modulation."
            )
        result["channels"]["T"]["scores"][g]["uncertainty"] = copy.deepcopy(row)
        result["channels"]["T"]["scores"][g]["utility_protocol"] = "qj-full-posterior-utility-v1"
    try:
        bfs = bfs_modulate(result["cohorts"], result["bfs_by_channel"]["T"], "T")
        baseline = max(bfs["scores"], key=lambda g: bfs["scores"][g]["score"] or 0.0)
        robot["bfs_diagnostic"] = {
            "winner": baseline,
            "scores": {g: r["score"] for (g, r) in bfs["scores"].items()},
            "disagrees": baseline != robot["scores"]["winner"],
            "used_as_modulation": False,
        }
    except (ValueError, ReviewPaused) as exc:
        robot["bfs_diagnostic"] = {
            "winner": None,
            "disagrees": False,
            "used_as_modulation": False,
            "unavailable": str(exc),
        }


def review_target(robot):
    score = robot["scores"]
    if not score["runner_up"]:
        return None
    first = score["winner"]
    second = (
        robot["bfs_diagnostic"]["winner"]
        if robot["bfs_diagnostic"]["disagrees"]
        else score["runner_up"]
    )
    needs_review = score["needs_review"]
    if not needs_review and (not robot["bfs_diagnostic"]["disagrees"]):
        return None
    dominant = lambda g: max(score["scores"][g]["sources"], key=lambda s: s["modulated_score"])[
        "step"
    ]
    (a, b) = (dominant(first), dominant(second))
    if a == b:
        conflict = gmm_local.conflict(robot["locals"][str(a)])
        if conflict["challenger"] is None:
            return None
        return {
            "kind": "local",
            "source_step": a,
            "candidates": [conflict["leader"], conflict["challenger"]],
            "reason": "gmm_competing_opinions",
            "conflict": conflict,
        }
    return {
        "kind": "fork" if a != b else "local",
        "source_step": a,
        "candidates": [first, second],
        "reason": "cross_source_disagreement" if a != b else "local_ranking_uncertainty",
    }


def native_stop(branch, result, snapshot):
    (branch.get("intervention") or {}).get("candidate_selection") or {}
    limit = (branch["trace"].get("protocol") or {}).get(
        "max_high_level_steps", (branch.get("provenance") or {}).get("max_high_level_steps", 15)
    )
    return result["decision_step"] >= limit - 1 or snapshot.get("policy_argmax_index") == 0
