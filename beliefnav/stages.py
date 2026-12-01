from .prompt_config import render as prompt_text
import json
from . import prompts, settings
from .common import atomic_json, digest, motion_summary
from .frames import direction_name, camera_sheet
from .model_validation import validate_images


def context(branch, packet):
    history = branch["trace"]["high_level_trace"]
    spans = branch["intervention"]["direction_suffix"]["subinstructions"]
    value = dict(
        original_instruction=branch["trace"]["instruction"],
        decision_step=len(history),
        observations=[
            {"decision_step": f["decision_step"], "image_sha256": f["sha256"]}
            for f in packet["stage_frames"]
        ],
        recent_executed_motion=motion_summary(history),
        camera_layout="panorama",
        jev_plan=[
            {
                "instruction_span": s,
                "completion_condition": prompt_text("stage.completion_condition"),
            }
            for s in spans
        ],
    )
    if len(spans) > 1:
        (items, sequence) = ([], [])
        for h, step in enumerate(history):
            stage = step["direction_suffix"]["choice_review"]["stage_choice"]
            if stage.get("backend") == "single_subtask":
                continue
            span = stage["decision"]["current_subtask"]
            items.append(dict(decision_step=h, subtask=span))
            if not sequence or sequence[-1] != span:
                sequence.append(span)
        value.update(
            choice_variant="subtask_history",
            history_prompt_version="direction-v3",
            jev_subtask_history=dict(
                protocol="jev-subtask-history-v1",
                before_step=len(history),
                items=items,
                sequence=sequence,
            ),
        )
    return value


def request_state(ctx, packet):
    return dict(
        original_instruction=ctx["original_instruction"],
        decision_step=ctx["decision_step"],
        ordered_subinstructions=[s["instruction_span"] for s in ctx["jev_plan"]],
        observation_steps=[f["decision_step"] for f in packet["stage_frames"]],
        camera_layout="panorama",
        recent_executed_motion=[
            {
                k: m[k]
                for k in (
                    "high_level_step",
                    "executed_path_length_m",
                    "primitive_actions_available",
                )
            }
            | {"primitive_action_counts": m["primitive_action_counts"]}
            for m in ctx["recent_executed_motion"]
        ],
    )


def finish_stage(ctx, question, answer, backend, **extra):
    index = ord(answer["choice"]) - 65
    audit = dict(
        protocol="direction-"
        + ("official-jev" if backend == "official_jev_within_choice" else "visual-jev")
        + "-current-choice-v1",
        backend=backend,
        prompt_version="v2",
        context=ctx,
        boundary_assumed=False,
        within_assumed=True,
        question=question,
        choice_answer=answer,
        decision=dict(
            selected_index=index,
            current_subtask=ctx["jev_plan"][index]["instruction_span"],
            choice=answer["choice"],
        ),
        **extra,
    )
    audit["request_hash"] = digest(audit)
    return audit


def camera(models, branch, packet, stage, question, state):
    key = digest(
        dict(
            question=question,
            state=state,
            evidence=[f["sha256"] for f in packet["history"] + packet["views"]],
            fingerprint=models.fingerprint(["visual_jev"]),
        )
    )
    path = models.cache / "directions" / (key + ".json")
    if path.exists():
        audit = json.loads(path.read_text())
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet = path.with_suffix(".png")
        camera_sheet(packet["views"], packet["history"], sheet)
        response = models.local(
            "visual",
            "camera",
            settings.visual_config(),
            dict(
                camera_choice_protocol="camera-choice-direction-v1",
                state=state,
                questions={"camera_view": question},
            ),
            [str(sheet)],
        )
        if response.get("error"):
            raise RuntimeError(response["error"])
        audit = dict(
            protocol="current-subtask-camera-direction-v1",
            question=question,
            request_state=state,
            choice_answer=response["answers"]["camera_view"],
            stage_choice=stage,
            local_output=response,
            request_hash=key,
            views=packet["views"],
            history=packet["history"],
            stage_images=packet["stage_frames"],
            contact_sheet_url="/cache/directions/" + sheet.name,
            current_subtask=stage["decision"]["current_subtask"],
            current_subtask_index=stage["decision"]["selected_index"],
        )
        models.validate(audit)
        atomic_json(path, audit)
    models.publish("camera", audit)
    return dict(
        provider="visual_jev_stage",
        choice_review=audit,
        subinstructions=branch["intervention"]["direction_suffix"]["subinstructions"],
        node_score_mode="composable",
        ghost_scores_enabled=True,
        direction_enabled=False,
    )


def camera_inputs(branch, packet, stage):
    task = branch["trace"]["instruction"]
    prefixes = {
        "front": prompt_text("camera.move_front"),
        "left": prompt_text("camera.move_left"),
        "back": prompt_text("camera.move_back"),
        "right": prompt_text("camera.move_right"),
    }
    criteria = {
        str(i + 1): prefixes[direction_name(i)] + " CAMERA_" + str(i + 1) for i in range(12)
    }
    state = dict(
        task_instruction=task,
        current_subtask=stage["decision"]["current_subtask"],
        decision_step=len(branch["trace"]["high_level_trace"]),
        history_steps=[f["decision_step"] for f in packet["history"]],
        recent_executed_motion=motion_summary(branch["trace"]["high_level_trace"]),
        history_layout="12-view panorama",
        current_layout=prompt_text("camera.current_layout"),
        camera_numbering=prompt_text("camera.camera_numbering"),
    )
    return (criteria, state)


def neutral(models, branch, packet):
    ctx = context(branch, packet)
    validate_images(models.cache, ctx, packet["stage_frames"])
    if len(ctx["jev_plan"]) == 1:
        stage = prompts.single_stage_audit(ctx)
    else:
        question = prompts.legacy_stage_question(
            ctx["original_instruction"],
            ctx["jev_plan"],
            history=ctx["jev_subtask_history"]["sequence"],
        )
        state = request_state(ctx, packet)
        key = digest(
            dict(
                question=question,
                state=state,
                evidence=ctx["observations"],
                fingerprint=models.fingerprint(["visual_jev"]),
            )
        )
        path = models.cache / "stages" / (key + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            stage = json.loads(path.read_text())
        else:
            wire = dict(
                state=state,
                questions={"current_subtask": question},
                observations=ctx["observations"],
                choice_prompt_version="v2",
                contact_sheet_path=str(path.with_suffix(".png")),
            )
            response = models.local(
                "visual",
                "stage",
                settings.visual_config(),
                wire,
                [f["path"] for f in packet["stage_frames"]],
            )
            if response.get("error"):
                raise RuntimeError(response["error"])
            stage = finish_stage(
                ctx,
                question,
                response["answers"]["current_subtask"],
                "visual_jev_within_choice",
                local_output=response,
            )
            models.validate(stage)
            atomic_json(path, stage)
    models.publish("stage", stage)
    (criteria, state) = camera_inputs(branch, packet, stage)
    state.pop("current_subtask")
    state["stage_use_mode"] = "neutral"
    return camera(
        models,
        branch,
        packet,
        stage,
        prompts.neutral_camera_question(ctx["original_instruction"], criteria),
        state,
    )


def timeline(models, branch, packet):
    history = branch["trace"]["high_level_trace"]
    sources = [s["direction_suffix"]["choice_review"]["views"] for s in history] + [packet["views"]]
    rows = []
    saved = models.observer.prompt
    try:
        models.observer.prompt = prompts.OBSERVER_PROMPT + prompt_text(
            "observer.timeline_camera_suffix"
        )
        for h, views in enumerate(sources):
            frames = [views[i] for i in (0, 3, 6, 9)]
            captions = models.captions(frames)
            rows.append(
                dict(
                    decision_step=h,
                    views=[
                        dict(
                            camera_id=f["camera_id"],
                            relative_direction=f["direction"],
                            image_sha256=f["sha256"],
                            image_url=f["url"],
                            description=c["description"],
                            caption_audit_url=c["audit_url"],
                        )
                        for (f, c) in zip(frames, captions)
                    ],
                )
            )
        return dict(
            protocol="stage-causal-cardinal-timeline-v1",
            current_step=len(history),
            rows=rows,
            captioner_fingerprint=models.observer.fingerprint(models.observer.config()),
            semantics=prompt_text("stage.timeline_semantics"),
        )
    finally:
        models.observer.prompt = saved


def advisory(models, branch, packet):
    ctx = context(branch, packet)
    validate_images(models.cache, ctx, packet["stage_frames"])
    if len(ctx["jev_plan"]) == 1:
        stage = prompts.single_stage_audit(ctx)
    else:
        evidence = timeline(models, branch, packet)
        ctx.update(
            stage_focus_mode="timeline_focus",
            stage_focus_protocol="stage-next-focus-v2",
            stage_evidence=evidence,
        )
        state = request_state(ctx, packet)
        state["causal_visual_timeline"] = dict(
            semantics=evidence["semantics"],
            current_step=evidence["current_step"],
            observations=[
                dict(
                    decision_step=r["decision_step"],
                    views=[
                        {k: v[k] for k in ("camera_id", "relative_direction", "description")}
                        for v in r["views"]
                    ],
                )
                for r in evidence["rows"]
            ],
        )
        question = prompts.timeline_question(ctx)
        (answer, call) = models.official("current_subtask", question, state)
        stage = finish_stage(
            ctx,
            question,
            answer,
            "official_jev_within_choice",
            api_calls=[call],
            model="jev-1.13.0",
        )
    models.publish("stage", stage)
    (criteria, state) = camera_inputs(branch, packet, stage)
    state["stage_use_mode"] = "advisory"
    question = prompts.advisory_camera_question(
        ctx["original_instruction"], stage["decision"]["current_subtask"], criteria
    )
    return camera(models, branch, packet, stage, question, state)
