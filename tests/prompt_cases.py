import copy
import importlib
import inspect
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class Captured(Exception):
    def __init__(self, value):
        self.value = value


def worker_input(module, method, context, prompt=None):
    def prepare_group(image, questions, **kwargs):
        raise Captured(dict(questions=questions, **kwargs))

    def chat_template(messages, **kwargs):
        raise Captured(dict(messages=messages, **kwargs))

    fake_image = SimpleNamespace(convert=lambda mode: "rgb")
    torch = SimpleNamespace(
        inference_mode=nullcontext,
        cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None),
    )
    worker = SimpleNamespace(
        cfg={},
        config={},
        torch=torch,
        processor=SimpleNamespace(apply_chat_template=chat_template),
        model=SimpleNamespace(prepare_group=prepare_group),
    )
    request = dict(context=context, prompt=prompt, image_paths=["image.png"])
    if method == "descriptor":
        request["image_paths"] = []
    try:
        with patch("PIL.Image.open", return_value=nullcontext(fake_image)):
            if method == "stage":
                with patch.object(module, "contact_sheet", return_value=fake_image):
                    module.VisualJev.review(worker, request)
            elif method == "camera":
                module.CameraVisualJev.review(worker, request)
            elif method == "score":
                module.ScoreVisual.review(worker, request)
            elif method == "caption":
                module.LocalVLM.review(worker, request)
            else:
                module.Descriptor._attempt(worker, prompt, context)
    except Captured as captured:
        return captured.value
    raise AssertionError("Worker did not build a model input")


def collect(package="beliefnav"):
    get = lambda name: importlib.import_module(package + "." + name)
    prompts, stages, pipeline, models = map(get, ("prompts", "stages", "pipeline", "models"))
    contrast, geometry, fork, robot, rays = map(
        get,
        (
            "core.contrast_prompts",
            "core.geometry",
            "core.fork",
            "core.robot",
            "core.ray_observations",
        ),
    )
    visual, qwen = map(get, ("workers.visual", "workers.qwen"))
    task = '  Go through the "doorway"; then turn left.\nStop by {chair}.  '
    spans = ["Go through the doorway", "Turn left", "Stop by {chair}"]
    plan = [dict(instruction_span=s) for s in spans]
    cases = {}
    criteria = {str(i): "Camera option " + str(i) for i in range(1, 13)}
    for within in (False, True):
        for count in (2, 3):
            cases[f"choice_{within}_{count}"] = prompts.choice_question(
                task, plan[:count], within=within
            )
    for history in ([], [spans[0], spans[1]]):
        key = "legacy_" + str(bool(history))
        if "history" in inspect.signature(prompts.legacy_stage_question).parameters:
            cases[key] = prompts.legacy_stage_question(task, plan, history=history)
        else:
            q = prompts.legacy_stage_question(task, plan)
            if history:
                q["instructions"] = (
                    q["instructions"][:-1]
                    + ", given the history "
                    + ", ".join(json.dumps(s, ensure_ascii=False) for s in history)
                    + "?"
                )
            cases[key] = q
        for h in (0, 7):
            cases[f"timeline_{h}_{bool(history)}"] = prompts.timeline_question(
                dict(
                    original_instruction=task,
                    decision_step=h,
                    jev_plan=plan,
                    jev_subtask_history=dict(sequence=history),
                )
            )
    cases["camera_neutral"] = prompts.neutral_camera_question(task, criteria)
    cases["camera_advisory"] = prompts.advisory_camera_question(task, spans[1], criteria)
    for current in (7, 8):
        for descriptors in (None, [dict(description=s) for s in ("Door", "Hall", "Chair")]):
            cases[f"fork_{current}_{descriptors is not None}"] = prompts.fork_question(
                task, [0, 3, 7], current, descriptors
            )

    frame = lambda h, i: dict(
        camera_id=str(i + 1),
        yaw_index=i,
        decision_step=h,
        sha256=f"image-{h}-{i}",
        direction="front",
        url=f"/{h}/{i}",
    )
    packets = {h: dict(views=[frame(h, i) for i in range(12)]) for h in (0, 3, 7)}
    bank = pipeline.ObservationBank(packets)
    stage = dict(
        choice_answer=dict(choice="B"),
        request_hash="stage-request",
        decision=dict(current_subtask=spans[1]),
    )
    history = [
        dict(
            high_level_step=0,
            low_level_segment_positions=[[0, 0, 0], [0, 0, -1]],
            low_level_actions=[1, 2],
            direction_suffix=dict(choice_review=dict(stage_choice=stage)),
        )
    ]
    branch = dict(
        trace=dict(instruction=task, high_level_trace=history),
        intervention=dict(direction_suffix=dict(subinstructions=spans)),
    )
    packet = dict(**packets[7], history=[frame(0, 0)], stage_frames=[frame(0, 0), frame(7, 0)])
    cases["camera_inputs"] = stages.camera_inputs(branch, packet, stage)
    stage["backend"] = "official_jev_within_choice"
    cases["stage_context"] = stages.context(branch, packet)
    cases["stage_request_state"] = stages.request_state(cases["stage_context"], packet)
    result = dict(fork_candidate_steps=[0, 3, 7], task_instruction=task, decision_step=7)
    cases["fork_inputs"] = pipeline.fork_inputs(bank, result)
    question, state, _ = cases["fork_inputs"]
    cases["advised_fork"] = pipeline.advised_fork(
        branch,
        dict(choice_review=dict(stage_choice=stage)),
        copy.deepcopy(question),
        copy.deepcopy(state),
    )
    for h in (0, 3):
        snapshot = dict(
            ghost_attachments=dict(protocol="merged-ghost-observation-attachments-v1"),
            nodes=[
                dict(
                    vp="g" + str(i),
                    kind="frontier",
                    observation_attachments=[
                        dict(
                            ghost_id="g" + str(i), source_step=h, camera_id=str(i + 1), yaw_index=i
                        )
                    ],
                )
                for i in (0, 4)
            ],
        )
        cases[f"observed_{h}"] = pipeline.observed_inputs(
            branch, snapshot, dict(step=h, owned_ghosts=["g0", "g4"]), bank
        )
    for current in (3, 7):
        cases[f"live_fork_{current}"] = fork.question(
            dict(
                instruction=task,
                decision_step=current,
                executed_history=[],
                option_sources=[0, 3],
                sources=[
                    dict(
                        source_step=h,
                        live_ghosts=["g1", "g2"],
                        panorama_description="A doorway",
                        live_routes=[],
                    )
                    for h in (0, 3)
                ],
            )
        )
    belief = dict(
        task=dict(
            keys=["A", "B"], subtasks=dict(A=spans[0], B=spans[1]), weights=dict(A=0.3, B=0.7)
        )
    )
    cases["task_belief"] = robot.fork_prompt(question, state, belief, branch)
    cases["task_belief_absent"] = robot.fork_prompt(question, state, {}, branch)
    cases["observer_scene"] = prompts.OBSERVER_PROMPT
    cases["observer_descriptor"] = prompts.DESCRIPTOR_PROMPT
    cases["observer_ray"] = rays.RAY_PROMPT
    cases["contrast_profile"] = contrast.frozen_profile()
    fake = SimpleNamespace(
        cache=Path("."), local=lambda *args: {"result": {"description": "visible"}}
    )
    observer = models.Observer(fake)
    cases["observer_default"] = observer.prompt
    captured = []

    def local(*args):
        captured.append(args)
        return {"truncated": True} if len(captured) == 1 else {"result": {"description": "visible"}}

    fake.local = local
    observer._infer({}, dict(observations=[]), ["image.png"])
    cases["observer_retry_requests"] = captured

    captions = [dict(description="Door {frame}"), dict(description='Chair "left"')]
    frames = [frame(0, 0), frame(0, 4)]
    for historical in (False, True):
        cases[f"contrast_{historical}"] = contrast.question(
            task, frames, captions, historical=historical
        )
        kwargs = dict(historical=historical)
        if "grounded" in inspect.signature(contrast.question).parameters:
            kwargs["grounded"] = True
        q = contrast.question(task, frames, captions, **kwargs)
        s = dict(
            source_step=0,
            decision_step=3 if historical else 0,
            observations=[dict(image_sha256=f["sha256"]) for f in frames],
        )
        grounding = [
            dict(
                option=str(i + 1),
                candidate_id="g" + str(i),
                source_step=0,
                observed_waypoint_rays=[
                    dict(
                        bearing_left_degrees=12.25 + i,
                        distance_m=1.234 + i,
                        image_x_fraction_from_left=0.42 + 0.03 * i,
                    )
                ],
            )
            for i in range(2)
        ]
        descriptions = [
            dict(
                image_sha256s=[f["sha256"]],
                rendered_image_sha256="render-" + str(i),
                description=captions[i]["description"],
                render=dict(
                    source_sha256=f["sha256"],
                    rendered_sha256="render-" + str(i),
                    rays=grounding[i]["observed_waypoint_rays"],
                ),
            )
            for i, f in enumerate(frames)
        ]
        cases[f"grounded_{historical}"] = geometry.augment(
            q, s, "marked_rays", candidate_grounding=grounding, ray_descriptions=descriptions
        )
    worker_state = dict(original_instruction=task, camera_layout="panorama")
    cases["visual_stage"] = worker_input(
        visual,
        "stage",
        dict(
            state=worker_state,
            observations=[dict(decision_step=0)],
            contact_sheet_path="sheet.png",
            questions=dict(current_subtask=prompts.legacy_stage_question(task, plan)),
        ),
    )
    cases["visual_camera"] = worker_input(
        visual,
        "camera",
        dict(
            state=worker_state,
            camera_choice_protocol="camera-choice-direction-v1",
            questions=dict(camera_view=cases["camera_neutral"]),
        ),
    )
    for slot in ("fork_location", "observed_0"):
        cases["visual_" + slot] = worker_input(
            visual,
            "score",
            dict(
                state=worker_state,
                node_score_protocol="node-score-pipeline-v1",
                slot=slot,
                questions={slot: prompts.fork_question(task, [0, 3], 3)},
            ),
        )
    cases["qwen_caption"] = worker_input(
        qwen, "caption", dict(observations=[dict(decision_step=0)]), cases["observer_default"]
    )
    cases["qwen_descriptor"] = worker_input(
        qwen,
        "descriptor",
        dict(observations=[], unordered_caption_set=["Door", "Hall"]),
        prompts.DESCRIPTOR_PROMPT,
    )
    return cases
