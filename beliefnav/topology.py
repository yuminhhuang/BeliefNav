import math
import numpy as np

SCHEMA = "etp-topology-v1"


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def capture_topology(gmap, vp_ids, probabilities, current, argmax_index, logits=None):
    nodes = []
    for index, vp in enumerate(vp_ids):
        kind = "stop" if vp is None else "visited" if vp in gmap.node_pos else "frontier"
        position = (
            None
            if vp is None
            else gmap.node_pos[vp]
            if kind == "visited"
            else gmap.ghost_aug_pos[vp]
        )
        fronts = list(dict.fromkeys(gmap.ghost_fronts.get(vp, [])))
        nodes.append(
            {
                "vp": vp,
                "index": index,
                "kind": kind,
                "position": None if position is None else np.asarray(position).tolist(),
                "probability": _number(probabilities[index]) if probabilities is not None else None,
                "logit": _number(logits[index]) if logits is not None else None,
                "masked": kind == "visited",
                "current": vp == current,
                "observed_this_step": current in fronts,
                "front_vps": fronts,
                "step_id": gmap.node_stepId.get(vp),
                "historical_stop_probability": _number(gmap.node_stop_scores.get(vp)),
            }
        )
        if kind == "frontier" and getattr(gmap, "has_ghost_attachments", False):
            nodes[-1]["observation_attachments"] = gmap.attachments(vp)
    edges = [
        {"source": a, "target": b, "kind": "visited", "distance_m": float(data["weight"])}
        for (a, b, data) in gmap.graph_nx.edges(data=True)
        if a != b
    ]
    for vp, fronts in gmap.ghost_fronts.items():
        for front in dict.fromkeys(fronts):
            edges.append(
                {
                    "source": front,
                    "target": vp,
                    "kind": "frontier",
                    "distance_m": float(
                        np.linalg.norm(gmap.node_pos[front] - gmap.ghost_aug_pos[vp])
                    ),
                }
            )
    stop_vp = (
        max(gmap.node_stop_scores, key=gmap.node_stop_scores.get)
        if gmap.node_stop_scores
        else current
    )
    result = {
        "schema": SCHEMA,
        "phase": "pre_action",
        "source": "recorded",
        "score_source": "recorded_full",
        "geometry_verified": True,
        "complete_scores": all((n["probability"] is not None for n in nodes if not n["masked"])),
        "current_vp": current,
        "policy_argmax_index": int(argmax_index),
        "policy_argmax_vp": vp_ids[argmax_index],
        "stop_target_vp": stop_vp,
        "stop_target_position": np.asarray(gmap.node_pos[stop_vp]).tolist(),
        "stop_target_historical_probability": _number(gmap.node_stop_scores.get(stop_vp)),
        "nodes": nodes,
        "edges": edges,
    }
    if getattr(gmap, "has_ghost_attachments", False):
        from .attachments import PROTOCOL

        result["ghost_attachments"] = {
            "protocol": PROTOCOL,
            "source": "native_graph_sidecar_only",
            "policy_graph": "original_merge_average_consume",
        }
    return result


def finish_topology(snapshot, action, selected_vp, selected_position, reason):
    snapshot["execution"] = {
        "action": action,
        "target_vp": selected_vp,
        "target_position": np.asarray(selected_position).tolist(),
        "reason": reason,
    }
    return snapshot
