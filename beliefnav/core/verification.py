from ..prompt_config import render as prompt_text
import math
from . import (
    local_belief as local,
    contrast_prompts as prompts,
    geometry as context,
    ray_observations as observation,
)
from ..attachments import views_at
from ..common import ReviewPaused, digest
from ..evidence import semantic_fields


def task_instruction(branch):
    return branch["trace"]["instruction"]


def representative_views(snapshot, h, candidates, projection):
    attached = views_at(snapshot, h, candidates)
    rows = {r["vp"]: r for r in projection["nodes"]}
    result = []
    for candidate in candidates:
        eligible = [v for v in attached if candidate in v["ghost_ids"]]
        angle = rows[candidate]["relative_angle_radians"]
        if angle is None or not eligible:
            raise ReviewPaused(
                "GMM disambiguation requires actual candidate attachments and orientations."
            )
        result.append(
            min(
                eligible,
                key=lambda v: (
                    -math.cos(angle - v["yaw_index"] * math.pi / 6),
                    int(v["camera_id"]),
                ),
            )
        )
    return result


def distinguishable(frames, grounded=()):
    if frames[0]["sha256"] != frames[1]["sha256"]:
        return True
    if len(grounded) != 2:
        return False
    rays = [
        {r["image_x_fraction_from_left"] for r in g["observed_waypoint_rays"]} for g in grounded
    ]
    return bool(rays[0] and rays[1] and (rays[0] != rays[1]))


def verify(models, bank, branch, result, graphs, target):
    robot = result["probabilistic_robot"]
    h = target["source_step"]
    profile = "marked_rays"
    current = robot["locals"][str(h)]
    (first, second) = target["candidates"]
    views = representative_views(graphs[-1], h, [first, second], result["local_projections"][h])
    packet = bank.at(h)[1]
    frames = [packet["views"][int(v["camera_id"]) - 1] for v in views]
    grounded = context.grounding(
        [first, second], views, result["local_projections"][h], result["decision_step"]
    )
    if not distinguishable(frames, grounded):
        robot["verification"] = {
            "status": "skipped_aliased_views",
            "target": target,
            "max_requests": 1,
            "new_api_calls": 0,
            "reason": "same causal RGB without distinct grounded image rays",
        }
        return
    old_prompt = models.observer.prompt
    try:
        models.observer.prompt = prompts.CAPTION_PROMPT
        descriptions = models.captions(frames)
        task = task_instruction(branch)
        question = prompts.question(
            task, frames, descriptions, historical=h < result["decision_step"], grounded=True
        )
        history = [
            {
                "decision_step": i,
                "position_before": s["position_before"],
                "position_after": s["position_after"],
                "executed_action": s.get("executed_action"),
            }
            for (i, s) in enumerate(branch["trace"]["high_level_trace"])
        ]
        state = {
            "original_instruction": task,
            "decision_step": result["decision_step"],
            "source_step": h,
            "option_cameras": [v["camera_id"] for v in views],
            "none_option_id": "3",
            "observations": [
                {
                    "camera_id": f["camera_id"],
                    "image_sha256": f["sha256"],
                    "description": d["description"],
                }
                for (f, d) in zip(frames, descriptions)
            ],
            "executed_history": history,
            "visual_evidence_source": prompt_text("contrast.evidence_source"),
        }
        extra = {
            "qj_protocol": robot["protocol"],
            "qj_group_size": 1,
            "none_option_id": "3",
            "qj_target": target,
            "view_options": views,
            "source_step": h,
            "descriptions": descriptions,
            "qj_gmm_protocol": local.PROTOCOL,
            "qj_caption_prompt": prompts.CAPTION_PROMPT,
            "qj_prompt_profile": prompts.frozen_profile(),
        }
        (actions, _requested) = ([], [])
        (historical_frames, historical_captions) = ([], [])
        (joint, rays) = observation.additional(
            models.observer, profile, historical_frames, actions, frames, grounded
        )
        (question, state) = context.augment(
            question,
            state,
            profile,
            actions=actions,
            history_frames=historical_frames,
            history_captions=historical_captions,
            candidate_grounding=grounded,
            joint_description=joint,
            ray_descriptions=rays,
        )
        extra["qj_context"] = {
            "protocol": context.PROTOCOL,
            "mode": profile,
            "history_actions": actions if historical_frames else [],
            "history_captions": historical_captions,
            "candidate_grounding": grounded,
            "joint_description": joint,
            "ray_descriptions": rays,
            "history_evidence": [
                {k: f[k] for k in ("decision_step", "camera_id", "sha256", "role")}
                for f in historical_frames
            ],
        }
        audit = models.ask(
            branch,
            "qj_verify",
            "jev",
            question,
            [[f] for f in frames] + [[]],
            state,
            {"run": result["scope"], "role": "local_gmm"},
            extra=extra,
        )
    finally:
        models.observer.prompt = old_prompt
    ps = audit["choice_answer"]["probabilities"]
    probabilities = [ps[k] for k in ("1", "2", "3")]
    evidence_id = digest(
        semantic_fields(audit, ("question", "request_state", "evidence", "provider", "fingerprint"))
    )
    before = local.pair(current, first, second)
    updated = local.assimilate(
        current, first, second, probabilities, evidence_id, audit["request_hash"]
    )
    robot["locals"][str(h)] = updated
    robot["verification"] = {
        "status": "completed",
        "target": target,
        "audit": audit,
        "max_requests": 1,
        "new_api_calls": audit.get("new_api_calls", 0),
        "unresolved": ps["3"] / sum(probabilities),
        "result": "gmm_latest_contrast_factor",
        "pair_before": before,
        "pair_after": local.pair(updated, first, second),
        "weight_update": updated["contrast"],
    }
