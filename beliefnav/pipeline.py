from .prompt_config import render as prompt_text
import copy
from .common import digest
from .attachments import views_at
from .frames import direction_name
from . import prompts
from .core import projection, scoring, reassessment, robot, verification


class ObservationBank:
    def __init__(self, packets):
        self.packets = packets

    def at(self, h):
        return (None, self.packets[h])


def prepare(branch, snapshot, pose, direction, definition):
    history = branch["trace"]["high_level_trace"]
    graphs = [s["topology_snapshot"] for s in history] + [snapshot]
    poses = [
        {"position": s["position_before"], "rotation": s["rotation_xyzw_before"]} for s in history
    ] + [pose]
    local = {}
    for h, graph in enumerate(graphs):
        audit = direction if h == len(history) else history[h]["direction_suffix"]
        weights = audit["choice_review"]["choice_answer"]["probabilities"]
        local[h] = projection._local(
            graph,
            {"provider": "visual_jev"},
            poses[h],
            h,
            all_nodes=True,
            evidence=(weights, "recorded_camera_choice_distribution"),
        )
        local[h]["evidence_origin"] = (
            "current_camera_choice" if h == len(history) else "recorded_camera_weights"
        )
    (cohorts, ownership) = scoring.make_cohorts(graphs, local)
    snapshot["view_selection_projection"] = dict(local[len(history)], mode="composable")
    result = dict(
        protocol=scoring.PROTOCOL,
        request=copy.deepcopy(definition),
        decision_step=len(history),
        scope=digest(
            {
                "episode": branch["episode_id"],
                "poses": poses,
                "instruction": branch["trace"]["instruction"],
            }
        ),
        phase="preparing",
        cohorts=cohorts,
        ownership=ownership,
        fork_candidate_steps=scoring.fork_steps(cohorts),
        local_projections=list(local.values()),
        observed_choices={},
        task_instruction=branch["trace"]["instruction"],
        base_semantics="merged-ghost-view-projection-v3",
        missing_history_steps=[],
    )
    return (result, graphs, poses)


def fork_inputs(bank, result):
    steps = result["fork_candidate_steps"]
    packets = [bank.at(h)[1] for h in steps]
    question = prompts.fork_question(result["task_instruction"], steps, result["decision_step"])
    state = {
        "layout": prompt_text("fork.layout"),
        "option_steps": steps,
        "eligibility": prompt_text("fork.eligibility"),
        "decision_step": result["decision_step"],
        "evidence_semantics": prompt_text("fork.evidence_semantics"),
    }
    return (question, state, [p["views"] for p in packets])


def ask_fork(models, branch, result, question, state, groups):
    result["fork_choice"] = models.ask(
        branch,
        "fork_location",
        "visual_jev",
        question,
        groups,
        state,
        {"run": result["scope"]},
        extra={"descriptors": None},
    )
    return result["fork_choice"]["choice_answer"]


def advised_fork(branch, direction, question, state):
    import json

    stage = direction["choice_review"]["stage_choice"]
    spans = branch["intervention"]["direction_suffix"]["subinstructions"]
    subtask = spans[ord(stage["choice_answer"]["choice"]) - 65]
    focus = dict(
        source_step=len(branch["trace"]["high_level_trace"]),
        subtask=subtask,
        instruction=branch["trace"]["instruction"],
        source="direction_focus_choice",
        origin="direction",
        kind="current_subtask",
        choice=stage["choice_answer"]["choice"],
        provider="jev",
        choice_variant="subtask_history",
        request_hash=stage["request_hash"],
    )
    full = dict(
        protocol="full-task-local-evidence-v1",
        instruction=branch["trace"]["instruction"],
        ordered_plan=spans,
        semantics=prompt_text("fork.full_task_semantics"),
    )
    state["planning_context"] = dict(
        protocol="full-task-stage-advice-fork-v1",
        full_task=full,
        stage_hint=focus,
        semantics=prompt_text("fork.advice_semantics"),
    )
    prefix = prompt_text(
        "fork.stage_advice",
        plan=json.dumps(spans, ensure_ascii=False),
        subtask=json.dumps(subtask, ensure_ascii=False),
    )
    return (dict(question, instructions=prefix + question["instructions"]), state)


def observed_inputs(branch, snapshot, cohort, bank):
    import json

    h = cohort["step"]
    task = branch["trace"]["instruction"]
    plan = branch["intervention"]["direction_suffix"]["subinstructions"]
    views = views_at(snapshot, h, cohort["owned_ghosts"])
    frames = [bank.at(h)[1]["views"][v["yaw_index"]] for v in views]
    goal = dict(protocol="stage-neutral-ordered-task-v1", instruction=task, ordered_plan=plan)
    identity = dict(
        view_options=views,
        none_option_id=None,
        ghost_ids=cohort["owned_ghosts"],
        source_subtask=None,
        observed_task_context="neutral_task",
        planning_context=goal,
        observed_wording="neutral_initial_evidence",
    )
    criteria = {
        str(i + 1): prompt_text(
            "observed.option",
            camera=v["camera_id"],
            direction=direction_name(v["yaw_index"]),
            number=i + 1,
        )
        for (i, v) in enumerate(views)
    }
    question = dict(
        type="choice",
        instructions=prompt_text(
            "observed.initial" if h == 0 else "observed.historical",
            instruction=json.dumps(task, ensure_ascii=False),
            plan=json.dumps(plan, ensure_ascii=False),
            options="\n".join(f"{k}. {v}" for k, v in criteria.items()),
        ),
        criteria=criteria,
    )
    state = dict(
        source_step=h,
        option_cameras=[v["camera_id"] for v in views],
        none_option_id=None,
        layout=prompt_text("observed.layout"),
        planning_context=dict(instruction=task, ordered_plan=plan),
    )
    return (identity, frames, question, state)


def memory(models, branch, h, identity, frames, question):
    evidence = [[{k: f.get(k) for k in ("decision_step", "camera_id", "sha256")}] for f in frames]
    records = {}
    for s in branch["trace"]["high_level_trace"]:
        a = (
            s["topology_snapshot"]
            .get("node_score_pipeline", {})
            .get("observed_choices", {})
            .get(str(h), {})
        )
        for item in a.get("memory_answers") or ([a] if a.get("choice_answer") else []):
            records[item["request_hash"]] = item
    for a in sorted(
        records.values(), key=lambda a: (a["decision_step"], a.get("created_at", 0)), reverse=True
    ):
        if (
            all((a.get(k) == v for (k, v) in identity.items()))
            and a.get("source_step") == h
            and (a.get("evidence") == evidence)
            and (a.get("question") == question)
            and (a.get("provider") == "visual_jev")
            and (a.get("fingerprint") == models.fingerprint(["visual_jev"]))
        ):
            models.validate(a)
            used = copy.deepcopy(a)
            raw = {
                k: v
                for (k, v) in used.items()
                if k not in ("memory_answers", "memory_reuse", "memory_retention")
            }
            used.update(
                memory_answers=[raw],
                memory_retention="latest",
                cache_hit=True,
                new_api_calls=0,
                memory_reuse=dict(
                    protocol="conditional-observed-choice-memory-v3",
                    source_step=h,
                    original_decision_step=a["decision_step"],
                    request_hash=a["request_hash"],
                    used_at_step=len(branch["trace"]["high_level_trace"]),
                    update="latest",
                    count=1,
                ),
            )
            return used
    return None


def reassess(models, bank, branch, result, graphs, poses, answer):
    result["top_two_steps"] = scoring.top_two(answer, result["fork_candidate_steps"])
    for c in result["cohorts"]:
        h = c["step"]
        if not c["owned_ghosts"]:
            continue
        (identity, frames, question, state) = observed_inputs(branch, graphs[-1], c, bank)
        audit = memory(models, branch, h, identity, frames, question)
        if audit is None and h in result["top_two_steps"]:
            audit = models.ask(
                branch,
                f"observed_{h}",
                "visual_jev",
                question,
                [[f] for f in frames],
                state,
                {"run": result["scope"], "source_step": h, **identity},
                extra={
                    "source_step": h,
                    **identity,
                    "descriptions": None,
                    "planning_context_provenance": {
                        "assessment_step": result["decision_step"],
                        "source_step": h,
                        "stage_conditioned": False,
                    },
                    "observed_choice_mode": "without_none",
                    "projection_semantics": "same positive cosine projection as twelve cameras; attachments select images only",
                },
            )
            audit["memory_answers"] = [copy.deepcopy(audit)]
            audit["memory_retention"] = "latest"
        if audit is not None:
            reassessment.apply(c, audit, graphs[h], poses[h])
            result["observed_choices"][str(h)] = audit
            models.publish("observed_" + str(h), audit)
    local = dict(enumerate(result["local_projections"]))
    result["bfs"] = scoring.bfs_coefficients(graphs, local)
    result["bfs_by_channel"] = {
        "S": result["bfs"],
        "T": scoring.bfs_coefficients(
            graphs, {h: c.get("bfs_local") or local[h] for (h, c) in enumerate(result["cohorts"])}
        ),
    }


def base_channels(result, answer):
    result["channels"] = {
        ch: scoring.fork_modulate(result["cohorts"], answer, result["bfs_by_channel"][ch], ch)
        for ch in ("S", "T")
    }


def disambiguate(models, bank, branch, result, graphs, poses, previous):
    state = result["probabilistic_robot"]
    result["pre_belief_channels"] = copy.deepcopy(result["channels"])
    robot.local_states(result, graphs, poses, previous)
    robot.apply_scores(result)
    state["before_verification"] = copy.deepcopy(state["scores"])
    target = robot.review_target(state)
    if robot.native_stop(branch, result, graphs[-1]):
        state["verification"] = dict(status="skipped_native_stop", max_requests=1)
    elif target and target["kind"] == "fork":
        state["verification"] = dict(
            status="covered_by_fork_mode", target=target, max_requests=1, new_api_calls=0
        )
    elif target:
        verification.verify(models, bank, branch, result, graphs, target)
        robot.apply_scores(result)
    else:
        state["verification"] = dict(status="not_needed", max_requests=1)
    models.publish("verification", state["verification"])


def seal_robot(result):
    state = result["probabilistic_robot"]
    state["posterior_top_two"] = sorted(
        result["fork_candidate_steps"], key=lambda h: (-state["fork"]["weights"][str(h)], -h)
    )[:2]
    state["reassessment_top_two"] = list(result["top_two_steps"])
    state["verification_changed_winner"] = (
        state["before_verification"]["winner"] != state["scores"]["winner"]
    )
    state["state_digest"] = digest(
        {k: state[k] for k in ("identity", "decision_step", "fork", "locals", "task")}
    )


def complete(snapshot, result):
    result["phase"] = "complete"
    scoring.attach(snapshot, result)
    return result
