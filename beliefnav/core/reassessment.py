import copy, math
from ..common import ReviewPaused
from .projection import _local
from . import projection_options as node_score_options


def apply(cohort, audit, graph, pose):
    answers = audit.get("memory_answers") or [audit]
    if len(answers) != 1:
        raise ReviewPaused("Latest evidence must contain exactly one retained response")
    original = copy.deepcopy(cohort["observed"])
    original_middle = copy.deepcopy(cohort["non_ghost_base"])
    original_relay = copy.deepcopy(cohort.get("bfs_local"))
    _apply_single(cohort, answers[0], graph, pose)
    cohort["observed_memory_reuse"] = copy.deepcopy(audit.get("memory_reuse"))
    cohort["reassessment_evidence"] = dict(
        retention="latest",
        retained_count=1,
        used_count=1,
        answers=[
            dict(
                request_hash=answers[0].get("request_hash"),
                decision_step=answers[0].get("decision_step"),
            )
        ],
    )
    node_score_options.blend(cohort, original, original_middle, original_relay)


def _apply_single(cohort, audit, graph, pose):
    views = audit["view_options"]
    ps = audit["choice_answer"]["probabilities"]
    weights = {str(i + 1): 0.0 for i in range(12)}
    seen = set()
    for i, view in enumerate(views):
        camera = view["camera_id"]
        if camera not in weights or camera in seen:
            raise ReviewPaused(
                "Invalid or duplicate reassessment camera options; duplicate votes are not allowed."
            )
        seen.add(camera)
        weights[camera] = ps[str(i + 1)]
    none_mass = None
    local = _local(
        graph,
        {"provider": audit["provider"]},
        pose,
        cohort["step"],
        all_nodes=True,
        evidence=(weights, "attached_camera_subset_choice_then_standard_projection"),
    )
    rows = {r["vp"]: r for r in local["nodes"]}
    ghosts = cohort["owned_ghosts"]
    raw = {g: (rows.get(g) or {}).get("raw_score") for g in ghosts}
    total = math.fsum((v or 0.0 for v in raw.values()))
    raw_camera_mass = math.fsum(weights.values())
    mass = cohort["observed_mass"]
    projected = {
        g: 0.0
        if mass == 0
        else None
        if mass is None or total <= 0 or raw[g] is None
        else mass * raw[g] / total
        for g in ghosts
    }
    non_ghost_raw = cohort["non_ghost_raw"]
    math.fsum(non_ghost_raw.values())
    non_ghost = dict(cohort["non_ghost_base"])
    cohort.update(
        observed=projected,
        observed_choice_distribution=copy.deepcopy(ps),
        observed_source_subtask=copy.deepcopy(audit.get("source_subtask")),
        observed_planning_context=copy.deepcopy(audit.get("planning_context")),
        observed_memory_reuse=copy.deepcopy(audit.get("memory_reuse")),
        observed_origin="attached_camera_projection_preserving_mass",
        observed_view_projection=local,
        observed_camera_weights=weights,
        raw_camera_probability_sum=raw_camera_mass,
        observed_ghost_mass=mass,
        observed_none_mass=none_mass,
        observed_non_ghost=non_ghost,
        none_unallocated_mass=0.0,
    )
    relay = copy.deepcopy(cohort["bfs_local"]) if cohort.get("bfs_local") else None
    if relay is not None:
        relay_mass = cohort["bfs_ghost_mass"]
        for row in relay["nodes"]:
            if row["vp"] in ghosts:
                row["score"] = (
                    0.0
                    if relay_mass == 0
                    else relay_mass * (raw[row["vp"]] or 0.0) / total
                    if total > 0
                    else None
                )
        relay["normalizer"] = 1.0 if any(((r["score"] or 0.0) > 0 for r in relay["nodes"])) else 0.0
        cohort["bfs_local"] = relay
    node_score_options.direct_reassessment(cohort, local, ps)
