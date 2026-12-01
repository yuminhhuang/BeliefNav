import copy, math
import numpy as np

FLOW_PROTOCOL = "node-view-projection-v2"


def heading(rotation):
    q = np.asarray(rotation, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-08:
        raise ValueError("Invalid decision orientation")
    inverse = np.quaternion(q[3], *q[:3]).inverse()
    forward = (inverse * np.quaternion(0, 0, 0, -1) * inverse.inverse()).imag
    return float(np.arctan2(forward[0], -forward[2]))


def _local(snapshot, record, pose, step_index, all_nodes=True, evidence=None):
    (weights, semantics) = evidence
    origin = np.asarray(pose["position"], dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Invalid decision position")
    body_heading = heading(pose["rotation"])
    current = snapshot["current_vp"]
    direct = {
        e["target"] if e["source"] == current else e["source"]
        for e in snapshot["edges"]
        if e["kind"] in ("frontier", "visited") and current in (e["source"], e["target"])
    }
    direct.discard(current)
    rows = []
    for node in snapshot["nodes"]:
        if node["kind"] not in ("frontier", "visited") or node["vp"] not in direct:
            continue
        delta = np.asarray(node["position"], dtype=float) - origin
        distance = float(np.hypot(delta[0], delta[2]))
        angle = (
            None
            if distance <= 1e-06
            else (math.atan2(-delta[0], -delta[2]) - body_heading) % (2 * math.pi)
        )
        contributions = {}
        if angle is not None:
            for i in range(12):
                alignment = math.cos(angle - i * math.pi / 6)
                alignment = 0.0 if abs(alignment) <= 1e-12 else max(0.0, alignment)
                contributions[str(i + 1)] = weights[str(i + 1)] * alignment
        rows.append(
            {
                "vp": node["vp"],
                "kind": node["kind"],
                "relative_angle_radians": angle,
                "position_at_update": copy.deepcopy(node["position"]),
                "horizontal_distance_m": distance,
                "contributions": contributions,
                "raw_score": math.fsum(contributions.values()) if angle is not None else None,
            }
        )
    normalizer = math.fsum((row["raw_score"] or 0.0 for row in rows))
    status = (
        "projected" if normalizer > 0 else "zero_positive_support" if rows else "no_direct_nodes"
    )
    cohort = [row["vp"] for row in rows]
    for row in rows:
        row.update(
            score=row["raw_score"] / normalizer
            if normalizer > 0 and row["raw_score"] is not None
            else None,
            updated_step=int(step_index),
            provider=record.get("provider", "manual"),
            source_current_vp=current,
            normalization_cohort=cohort,
            weight_semantics=semantics,
            status="zero_displacement" if row["raw_score"] is None else status,
            protocol=FLOW_PROTOCOL,
        )
    return {
        "protocol": FLOW_PROTOCOL,
        "status": status,
        "decision_step": int(step_index),
        "current_vp": current,
        "provider": record.get("provider", "manual"),
        "camera_weights": weights,
        "weight_semantics": semantics,
        "normalizer": normalizer,
        "nodes": rows,
        "source_pose": {k: copy.deepcopy(pose[k]) for k in ("position", "rotation")},
        "choice_request_hash": record.get("choice_review", {}).get("request_hash"),
        "normalization_scope": "all_direct_nodes",
        "formula": "raw(v)=sum_i w_i*max(cos(theta_i-theta_v),0); score(v)=raw(v)/"
        + "sum_all_direct_nodes raw",
        "maintenance": "native merged-ghost geometry; ordinary camera projection ignores attachments; cross-step aggregation belongs to the composable pipeline"
        if snapshot.get("ghost_attachments")
        else "each observation instance keeps its own source position and evidence; never merge sibling scores into policy"
        if snapshot.get("ghost_observations")
        else "latest direct observation wins; other live ghost IDs retain their timestamped score; never fuse into policy",
    }
