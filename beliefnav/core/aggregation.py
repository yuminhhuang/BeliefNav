import math


def combine(rows):
    selected = "single_weight"
    mass = math.fsum((r["step_weight"] for r in rows))
    missing = any((r["step_weight"] > 0 and r["base_score"] is None for r in rows))
    base = (
        None
        if missing
        else math.fsum((r["step_weight"] * (r["base_score"] or 0.0) for r in rows)) / mass
        if mass > 0
        else 0.0
    )
    score = None if missing else math.fsum((r["modulated_score"] or 0.0 for r in rows))
    return {
        "score": score,
        "base_score": base,
        "averaging_weight_sum": mass,
        "source_support_mass": mass,
        "source_aggregation": selected,
        "requested_source_aggregation": "single_weight",
        "aggregation": "single_weight_source_sum",
    }


def formula():
    return "score(g)=sum_H w(H)*base(H,g)=M(g)*E(g); M=sum_H w(H); E=sum_H w(H)*base(H,g)/M; over direct source steps only"
