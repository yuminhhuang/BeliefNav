from ..prompt_config import render as prompt_text
import copy, math
from .projection import heading

PROTOCOL = "qj-gmm-causal-context-v1"


def wrap(angle):
    return (float(angle) + math.pi) % (2 * math.pi) - math.pi


def motion(step, h):
    (before, after) = (step["position_before"], step["position_after"])
    delta = [float(b) - float(a) for (a, b) in zip(before, after)]
    horizontal = math.hypot(delta[0], delta[2])
    start_heading = heading(step["rotation_xyzw_before"])
    bearing = wrap(math.atan2(-delta[0], -delta[2]) - start_heading) if horizontal > 1e-06 else 0.0
    end_heading = heading(step["rotation_xyzw_after"])
    return {
        "from_step": h,
        "to_step": h + 1,
        "executed_action": step["executed_action"],
        "forward_displacement_m": round(horizontal * math.cos(bearing), 4),
        "left_displacement_m": round(horizontal * math.sin(bearing), 4),
        "vertical_displacement_m": round(delta[1], 4),
        "heading_change_left_degrees": round(math.degrees(wrap(end_heading - start_heading)), 3),
        "low_level_action_count": len(step.get("low_level_actions", [])),
        "collisions": int(step.get("collisions_added", 0)),
        "displacement_bearing_left_degrees": round(math.degrees(bearing), 3),
    }


def grounding(candidates, views, projection, decision_step):
    if len(candidates) != 2 or len(views) != 2:
        raise ValueError("Exactly two original candidates and views are required")
    source = projection["decision_step"]
    if not 0 <= source <= decision_step:
        raise ValueError("Noncausal attachment source")
    origin = projection["source_pose"]["position"]
    out = []
    for i, (candidate, view) in enumerate(zip(candidates, views)):
        camera = int(view["camera_id"])
        if (
            not 1 <= camera <= 12
            or view["source_step"] != source
            or view["yaw_index"] != camera - 1
        ):
            raise ValueError("Attachment camera/source mismatch")
        records = [
            r
            for r in view["attachments"]
            if r["ghost_id"] == candidate
            and r["source_step"] == source
            and (r["camera_id"] == str(camera))
        ]
        if not records:
            raise ValueError("No actual attachment supports the requested candidate")
        rays = []
        for record in sorted(records, key=lambda r: r["waypoint_index"]):
            bearing = wrap(record["waypoint_angle_radians"])
            offset = wrap(bearing - (camera - 1) * math.pi / 6)
            if abs(offset) >= math.pi / 4 + 1e-06:
                raise ValueError("Candidate attachment ray is outside the actual camera HFOV")
            position = record["position_at_observation"]
            distance = math.hypot(position[0] - origin[0], position[2] - origin[2])
            rays.append(
                {
                    "waypoint_index": record["waypoint_index"],
                    "bearing_left_degrees": round(math.degrees(bearing), 3),
                    "distance_m": round(distance, 4),
                    "offset_left_of_camera_center_degrees": round(math.degrees(offset), 3),
                    "image_x_fraction_from_left": round(0.5 - 0.5 * math.tan(offset), 5),
                }
            )
        out.append(
            {
                "option": str(i + 1),
                "candidate_id": candidate,
                "source_step": source,
                "camera_id": str(camera),
                "camera_yaw_left_degrees": (camera - 1) * 30,
                "horizontal_fov_degrees": 90,
                "observed_waypoint_rays": rays,
            }
        )
    return out


def augment(
    question,
    state,
    profile,
    *,
    actions=(),
    history_frames=(),
    history_captions=(),
    candidate_grounding=(),
    joint_description=None,
    ray_descriptions=(),
):
    (q, s) = (copy.deepcopy(question), copy.deepcopy(state))
    s["decision_step"]
    if len(candidate_grounding) != 2:
        raise ValueError("Both options require exact observed attachment grounding")
    s["candidate_image_grounding"] = copy.deepcopy(list(candidate_grounding))
    s["grounding_semantics"] = prompt_text("grounding.grounding_semantics")
    for row in candidate_grounding:
        if row["source_step"] != s["source_step"]:
            raise ValueError("Grounding source differs from the queried local source")
        descriptions = []
        for ray in row["observed_waypoint_rays"]:
            descriptions.append(
                prompt_text(
                    "grounding.ray",
                    bearing=f"{ray['bearing_left_degrees']:+.1f}",
                    distance=f"{ray['distance_m']:.2f}",
                    image_x=f"{100 * ray['image_x_fraction_from_left']:.1f}",
                )
            )
        key = row["option"]
        q["criteria"][key] = prompt_text(
            "grounding.option",
            candidate=row["candidate_id"],
            step=row["source_step"],
            rays="; ".join(descriptions),
            observation=q["criteria"][key],
        )
    q["instructions"] += prompt_text("grounding.instruction_suffix")
    if len(ray_descriptions) != 2:
        raise ValueError("Two actual ray-specific descriptions are required")
    details = []
    for i, description in enumerate(ray_descriptions):
        if description["image_sha256s"] != [s["observations"][i]["image_sha256"]]:
            raise ValueError("Ray description uses a different candidate image")
        render = description.get("render") or {}
        if (
            render.get("source_sha256") != s["observations"][i]["image_sha256"]
            or render.get("rendered_sha256") != description.get("rendered_image_sha256")
            or render.get("rays") != candidate_grounding[i]["observed_waypoint_rays"]
        ):
            raise ValueError("Marked ray provenance differs from actual attachments")
        details.append(
            {
                "option": str(i + 1),
                "description": description["description"],
                "image_sha256s": description["image_sha256s"],
            }
        )
        q["criteria"][str(i + 1)] += (
            prompt_text("grounding.ray_observation_prefix") + description["description"]
        )
    s["candidate_ray_observations"] = details
    return (q, s)
