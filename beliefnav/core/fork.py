from ..prompt_config import render as prompt_text
import copy, math
import numpy as np
from ..common import ReviewPaused
from . import geometry

PROTOCOL = "qj-live-fork-v1"


def point(keys, probabilities, identity, method):
    keys = list(map(str, keys))
    p = np.asarray(probabilities, dtype=float)
    if (
        not keys
        or len(set(keys)) != len(keys)
        or p.shape != (len(keys),)
        or (not np.isfinite(p).all())
        or (p < 0).any()
        or (p.sum() <= 0)
    ):
        raise ValueError("Invalid point fork")
    p = p / p.sum()
    log = np.log(np.maximum(p, 1e-300))
    log -= log.mean()
    return dict(
        protocol=PROTOCOL,
        identity=identity,
        keys=keys,
        weights=dict(zip(keys, p.tolist())),
        mean=log.tolist(),
        covariance=np.zeros((len(keys), len(keys))).tolist(),
        std=dict.fromkeys(keys, 0.0),
        sampling="point",
        method=method,
        semantics="one shared deterministic source-weight vector; no historical fusion or added log noise",
    )


def backoff(probabilities, prior):
    (q, p) = (np.asarray(probabilities, dtype=float), np.asarray(prior, dtype=float))
    if (
        q.shape != (len(p) + 1,)
        or not np.isfinite(q).all()
        or (q < 0).any()
        or (q.sum() <= 0)
        or (not np.isfinite(p).all())
        or (p < 0).any()
        or (p.sum() <= 0)
    ):
        raise ValueError("Invalid fork source/UNRESOLVED distribution")
    (q, p) = (q / q.sum(), p / p.sum())
    return q[:-1] + q[-1] * p


def source_card(h, ghosts, snapshot, origin, frames, descriptor):
    captions = {c["image_sha256"]: c["description"] for c in descriptor["caption_sources"]}
    frame_by_camera = {f["camera_id"]: f for f in frames}
    nodes = {n["vp"]: n for n in snapshot["nodes"]}
    by_camera = {}
    for ghost in ghosts:
        node = nodes[ghost]
        records = [a for a in node["observation_attachments"] if a["source_step"] == h]
        if node["kind"] != "frontier" or node.get("masked") or (not records):
            raise ReviewPaused(
                "The live-route fork accepts only actual source attachments of live candidates."
            )
        for a in records:
            camera = a["camera_id"]
            frame = frame_by_camera[camera]
            bearing = geometry.wrap(a["waypoint_angle_radians"])
            offset = geometry.wrap(bearing - (int(camera) - 1) * math.pi / 6)
            if abs(offset) > math.pi / 4 + 1e-06:
                raise ReviewPaused(
                    "The live-route fork candidate ray is outside its source camera view."
                )
            position = a["position_at_observation"]
            card = by_camera.setdefault(
                camera,
                dict(
                    camera_id=camera,
                    image_sha256=frame["sha256"],
                    camera_yaw_left_degrees=(int(camera) - 1) * 30,
                    description=captions[frame["sha256"]],
                    candidates=[],
                ),
            )
            card["candidates"].append(
                dict(
                    ghost=ghost,
                    bearing_left_degrees=round(math.degrees(bearing), 2),
                    horizontal_ray_fraction_from_left=round(0.5 - 0.5 * math.tan(offset), 4),
                    waypoint_distance_m=round(
                        math.hypot(position[0] - origin[0], position[2] - origin[2]), 3
                    ),
                )
            )
    return dict(
        source_step=h,
        live_ghosts=list(ghosts),
        panorama_description=descriptor["description"],
        live_routes=list(by_camera.values()),
    )


INSTRUCTION = prompt_text("live_fork.instruction")


def question(case):
    state = dict(
        original_instruction=case["instruction"],
        decision_step=case["decision_step"],
        executed_history=case["executed_history"],
        option_sources=case["option_sources"],
        source_observations=[],
    )
    criteria = {}
    for i, source in enumerate(case["sources"], 1):
        h = source["source_step"]
        observed = {
            k: copy.deepcopy(source[k])
            for k in ("source_step", "live_ghosts", "panorama_description")
        }
        observed["live_routes"] = copy.deepcopy(source["live_routes"])
        state["source_observations"].append(observed)
        criteria[str(i)] = prompt_text(
            "live_fork.option",
            step=h,
            location=(
                prompt_text("live_fork.current_position")
                if h == case["decision_step"]
                else prompt_text("live_fork.historical_position")
            ),
            candidates=", ".join(source["live_ghosts"]),
        )
    criteria[str(len(criteria) + 1)] = prompt_text("live_fork.unresolved")
    state["none_option_id"] = str(len(criteria))
    state["evidence_semantics"] = prompt_text("live_fork.evidence_semantics")
    prompt = INSTRUCTION + prompt_text("live_fork.routes_suffix")
    return (dict(type="choice", instructions=prompt, criteria=criteria), state)


def estimate(models, bank, branch, result, snapshot, raw, *, terminal=False):
    selected = "live_routes_raw_prior_point"
    steps = result["fork_candidate_steps"]
    robot = result["probabilistic_robot"]
    weights = [raw[h] for h in steps]
    info = dict(method=selected, new_api_calls=0)
    if len(steps) == 1:
        info["status"] = "single_source_no_request"
    elif terminal:
        info["status"] = "skipped_native_stop"
    else:
        packets = [bank.at(h)[1] for h in steps]
        descriptors = models.descriptors(packets)
        sources = [
            source_card(
                h,
                result["cohorts"][h]["owned_ghosts"],
                snapshot,
                result["local_projections"][h]["source_pose"]["position"],
                packet["views"],
                descriptor,
            )
            for (h, packet, descriptor) in zip(steps, packets, descriptors)
        ]
        history = branch["trace"]["high_level_trace"]
        if len(history) != result["decision_step"]:
            raise ReviewPaused(
                "The live-route fork history must match the currently executed prefix."
            )
        case = dict(
            instruction=result["task_instruction"],
            decision_step=result["decision_step"],
            executed_history=[geometry.motion(step, i) for (i, step) in enumerate(history)],
            option_sources=steps,
            sources=sources,
        )
        (q, state) = question(case)
        audit = models.ask(
            branch,
            "qj_fork",
            "jev",
            q,
            [p["views"] for p in packets] + [[]],
            state,
            {"run": result["scope"], "role": "live_routes_fork"},
            extra={
                "qj_protocol": robot["protocol"],
                "qj_group_size": 12,
                "qj_fork_protocol": PROTOCOL,
                "none_option_id": state["none_option_id"],
                "descriptors": descriptors,
                "fork_case": case,
            },
        )
        ps = audit["choice_answer"]["probabilities"]
        values = [ps[str(i + 1)] for i in range(len(steps) + 1)]
        weights = backoff(values, weights).tolist()
        info.update(
            status="completed",
            audit=audit,
            unresolved=values[-1] / sum(values),
            new_api_calls=audit.get("new_api_calls", 0),
            raw_prior=dict(zip(map(str, steps), [raw[h] for h in steps])),
        )
    fork = point(steps, weights, robot["identity"] + ":fork", selected)
    fork["raw_observation"] = {str(h): raw[h] for h in steps}
    fork["source_request_hash"] = result["fork_choice"].get("request_hash")
    if info.get("audit"):
        fork["estimation_request_hash"] = info["audit"]["request_hash"]
    robot.update(fork=fork, fork_estimation=info)
