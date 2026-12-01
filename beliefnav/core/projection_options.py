import copy, math
from .choice_probabilities import valid_choice_total
from ..common import ReviewPaused


def basis_total(local):
    if not local:
        return 0.0
    weights = local.get("camera_weights") or {}
    if set(weights) != {str(i) for i in range(1, 13)} or any(
        (
            type(x) not in (int, float) or not math.isfinite(x) or (not 0 <= x <= 1)
            for x in weights.values()
        )
    ):
        raise ReviewPaused("Direct projection requires a valid probability basis over 12 views.")
    total = math.fsum(weights.values())
    if not valid_choice_total(total):
        raise ReviewPaused("Direct projection requires a valid probability basis over 12 views.")
    return total


def blend(cohort, original, middle, relay):
    count = 1
    mode = "average"
    (original_weight, choice_weight) = (1.0 / (count + 1), count / (count + 1))

    def average(a, b):
        return None if a is None or b is None else original_weight * a + choice_weight * b

    proposed = copy.deepcopy(cohort["observed"])
    proposed_middle = copy.deepcopy(cohort["observed_non_ghost"])
    cohort["reassessment_blend"] = {
        "mode": mode,
        "original_weight": original_weight,
        "choice_weight": choice_weight,
        "choice_count": count,
        "each_choice_weight": original_weight,
        "original": original,
        "choice": proposed,
        "original_non_ghost": middle,
        "choice_non_ghost": proposed_middle,
        "choice_unallocated_mass": cohort["none_unallocated_mass"],
        "stage": "base scores before modulation and intermediate backflow",
    }
    cohort["observed"] = {g: average(original[g], p) for (g, p) in proposed.items()}
    cohort["observed_non_ghost"] = {
        v: average(middle.get(v, 0.0), proposed_middle.get(v, 0.0))
        for v in sorted(set(middle) | set(proposed_middle))
    }
    cohort["none_unallocated_mass"] *= choice_weight
    if relay is not None and cohort.get("bfs_local") is not None:
        by_vp = {r["vp"]: r for r in relay["nodes"]}
        for row in cohort["bfs_local"]["nodes"]:
            row["score"] = average(by_vp[row["vp"]]["score"], row["score"])
        cohort["bfs_local"]["normalizer"] = (
            1.0 if any(((r["score"] or 0.0) > 0 for r in cohort["bfs_local"]["nodes"])) else 0.0
        )


def direct_reassessment(cohort, local, probabilities):
    total = math.fsum(probabilities.values())
    if not valid_choice_total(total):
        raise ReviewPaused("Invalid reassessment probabilities over the view/NONE basis.")
    rows = {r["vp"]: r for r in local["nodes"]}
    cohort["observed"] = {
        g: rows[g]["raw_score"] / total if g in rows and rows[g]["raw_score"] is not None else None
        for g in cohort["owned_ghosts"]
    }
    cohort["observed_non_ghost"] = {
        v: (rows[v]["raw_score"] or 0.0) / total for v in cohort["non_ghost_raw"]
    }
    cohort["zero_displacement_non_ghosts"] = [
        v for v in cohort["non_ghost_raw"] if rows[v]["raw_score"] is None
    ]
    cohort["observed_origin"] = "attached_camera_projection_raw_basis"
    cohort["observed_basis_total"] = total
    cohort["observed_basis_semantics"] = (
        "sum camera probability * positive cosine / sum all Choice probabilities (including NONE); no neighbor normalization"
    )
