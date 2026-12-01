from . import aggregation as aggregation_math
import copy, math
from ..common import ReviewPaused
from .choice_probabilities import valid_choice_total
from . import projection_options as node_score_options

PROTOCOL = "node-score-pipeline-v1"
MODE = "composable"


def owned_sources(graphs):
    live = {
        n["vp"] for n in graphs[-1]["nodes"] if n["kind"] == "frontier" and (not n.get("masked"))
    }
    (owners, seen) = ({}, {g: [] for g in live})
    for h, graph in enumerate(graphs):
        if not graph.get("geometry_verified"):
            raise ReviewPaused(
                f"H{h} lacks a verified historical topology; composite scores cannot be constructed."
            )
        for n in graph["nodes"]:
            if (
                n["vp"] in live
                and n["kind"] == "frontier"
                and (graph["current_vp"] in n.get("front_vps", []))
            ):
                owners[n["vp"]] = h
                seen[n["vp"]].append(h)
    if set(owners) != live:
        raise ReviewPaused(
            "Some live ghosts have no actual observation source in the executed history; ownership will not be inferred."
        )
    return (owners, seen)


def make_cohorts(graphs, locals_by_step):
    (owners, seen) = owned_sources(graphs)
    cohorts = []
    for h, graph in enumerate(graphs):
        owned = sorted(
            (g for (g, owner) in owners.items() if h in seen[g]),
            key=lambda g: next((n["index"] for n in graphs[-1]["nodes"] if n["vp"] == g)),
        )
        local = locals_by_step.get(h)
        rows = (local or {}).get("nodes", [])
        visited_ids = {
            n["vp"]
            for n in graph["nodes"]
            if n["kind"] == "visited" and n["vp"] != graph["current_vp"]
        }
        visited = {
            e["target"] if e["source"] == graph["current_vp"] else e["source"]
            for e in graph.get("edges", [])
            if graph["current_vp"] in (e["source"], e["target"])
        } & visited_ids
        math.fsum((r["raw_score"] or 0.0 for r in rows if r["kind"] == "frontier"))
        raw_all = math.fsum((r["raw_score"] or 0.0 for r in rows))
        by_id = {r["vp"]: r for r in rows}
        owned_sum = math.fsum(((by_id.get(g) or {}).get("raw_score") or 0.0 for g in owned))
        denominator = node_score_options.basis_total(local)
        observed_denominator = node_score_options.basis_total(local)
        (projected, observed) = ({}, {})
        for g in owned:
            raw = (by_id.get(g) or {}).get("raw_score")
            projected[g] = raw / denominator if raw is not None and denominator > 0 else None
            observed[g] = (
                raw / observed_denominator if raw is not None and observed_denominator > 0 else None
            )
        bases = {"S": "raw_projection", "T": "raw_projection"}
        degrees = dict.fromkeys(("S", "T"), len(owned) + len(visited))
        cohorts.append(
            {
                "step": h,
                "current_vp": graph["current_vp"],
                "owned_ghosts": owned,
                "degrees": degrees,
                "owned_count": len(owned),
                "visited_neighbors": len(visited),
                "projection_denominator": denominator,
                "owned_raw_sum": owned_sum,
                "observed_denominator": observed_denominator,
                "observed_mass": owned_sum / observed_denominator
                if observed_denominator > 0
                else None,
                "base_scopes": bases,
                "reassessment_mix": "average",
                "normalization_cohorts": {"S": [], "T": []},
                "projected": projected,
                "observed": observed,
                "observed_origin": "projection_with_selected_denominator",
                "camera_evidence": (local or {}).get("evidence_origin"),
                "ownership_rule": "legacy latest observation ownership",
            }
        )
        non_ghost_raw = {r["vp"]: r["raw_score"] or 0.0 for r in rows if r["kind"] == "visited"}
        cohorts[-1].update(
            aggregation="native_ghost_cross_step_average",
            ownership_rule="original merged ghost; every directly connected source H contributes once; attachments excluded from projection",
            non_ghost_raw=non_ghost_raw,
            projected_non_ghost={
                v: p / denominator if denominator > 0 else None for (v, p) in non_ghost_raw.items()
            },
            non_ghost_base={
                v: p / observed_denominator if observed_denominator > 0 else None
                for (v, p) in non_ghost_raw.items()
            },
            bfs_local=copy.deepcopy(local),
            bfs_ghost_mass=owned_sum / raw_all if raw_all > 0 else 0.0,
        )
    return (
        cohorts,
        {g: {"owner_step": owners[g], "observed_steps": seen[g]} for g in sorted(owners)},
    )


def bfs_coefficients(graphs, locals_by_step):
    incoming = [0.0] * len(graphs)
    incoming[-1] = 1.0
    (flows, losses) = ([], [])
    for h in reversed(range(len(graphs))):
        if not incoming[h]:
            continue
        local = locals_by_step.get(h)
        if not local or local["normalizer"] <= 0:
            losses.append({"step": h, "mass": incoming[h], "reason": "missing_or_zero_projection"})
            continue
        for row in local["nodes"]:
            if row["kind"] != "visited":
                continue
            amount = incoming[h] * (row["score"] or 0.0)
            earlier = [k for k in range(h) if graphs[k]["current_vp"] == row["vp"]]
            if earlier:
                to = earlier[-1]
                incoming[to] += amount
                flows.append({"from": h, "to": to, "coefficient": amount})
            elif amount:
                losses.append(
                    {"step": h, "mass": amount, "reason": "no_strictly_earlier_observation"}
                )
    return {
        "coefficients": incoming,
        "flows": flows,
        "losses": losses,
        "semantics": "causal all-neighbor BFS incoming mass, not final ghost probabilities",
    }


def fork_steps(cohorts):
    return [c["step"] for c in cohorts if c["owned_ghosts"]]


def fork_probabilities(answer, steps):
    ps = answer.get("probabilities", {})
    if (
        not steps
        or any((type(h) is not int or h < 0 for h in steps))
        or list(steps) != sorted(set(steps))
        or (set(ps) != {str(i + 1) for i in range(len(steps))})
    ):
        raise ReviewPaused(
            "Fork location options must correspond one-to-one to steps with live directly connected ghosts."
        )
    if any(
        (
            type(p) not in (int, float) or not math.isfinite(p) or (not 0 <= p <= 1)
            for p in ps.values()
        )
    ) or not valid_choice_total(math.fsum(ps.values())):
        raise ReviewPaused(
            "Invalid fork location probability distribution; location scores will not be fabricated or filled in."
        )
    return {h: ps[str(i + 1)] for (i, h) in enumerate(steps)}


def top_two(answer, steps):
    ps = fork_probabilities(answer, steps)
    return sorted(steps, key=lambda h: (-ps[h], -h))[:2]


def attach(snapshot, result):
    snapshot["node_score_pipeline"] = copy.deepcopy(result)
    if result.get("phase") != "complete":
        for n in snapshot["nodes"]:
            n.pop("view_selection", None)
            n.pop("observed_selection", None)
            n.pop("score_components", None)
        return
    for n in snapshot["nodes"]:
        n.pop("view_selection", None)
        n.pop("observed_selection", None)
        n.pop("score_components", None)
        if n["vp"] not in result["channels"]["S"]["scores"]:
            continue
        for channel, key in (("S", "view_selection"), ("T", "observed_selection")):
            r = result["channels"][channel]["scores"][n["vp"]]
            cohort = result["cohorts"][r["owner_step"]]
            n[key] = {
                **copy.deepcopy(r),
                "updated_step": result["decision_step"],
                "mode": MODE,
                "protocol": PROTOCOL,
                "provider": "composable_" + channel,
                "source_current_vp": snapshot["current_vp"],
                "score_role": "terminal",
                "raw_score": r["base_score"],
                "position_at_update": n["position"],
                "normalization_cohort": cohort["normalization_cohorts"][channel],
                "base_scope": cohort["base_scopes"][channel],
                "degree": cohort["degrees"][channel],
                "degree_prior": "uniform",
                "weight_semantics": "channel-specific optional neighbor prior times modulation; each ghost observation keeps its own source",
            }
        n["score_components"] = {
            "owner_step": r["owner_step"],
            "observed_steps": result["ownership"][n["vp"]]["observed_steps"],
            "projection_base": n["view_selection"]["base_score"],
            "observed_base": n["observed_selection"]["base_score"],
        }
        if r.get("source_steps"):
            n["score_components"].update(
                aggregation=r["aggregation"], source_steps=r["source_steps"]
            )
            for key in ("view_selection", "observed_selection"):
                n[key]["weight_semantics"] = (
                    "one merged ghost; sum of source mass times local evidence, using source weight once; attachments do not multiply votes"
                )
                n[key]["normalization_by_source"] = {
                    str(h): result["cohorts"][h]["normalization_cohorts"][
                        "S" if key == "view_selection" else "T"
                    ]
                    for h in r["source_steps"]
                }


def fork_modulate(cohorts, fork_answer, bfs, channel):
    mode = "fork"
    field = "projected" if channel == "S" else "observed"
    degrees = [c["degrees"][channel] for c in cohorts]
    prior = "uniform"
    factors = [float(d > 0) for d in degrees]
    ps = fork_probabilities(fork_answer, fork_steps(cohorts))
    coefficients = [ps.get(c["step"], 0.0) for c in cohorts]
    masses = [factor * coefficients[h] for (h, factor) in enumerate(factors)]
    total = math.fsum(masses)
    if total <= 0:
        raise ReviewPaused(
            f"{channel} modulation has no positive mass for eligible neighbors; no fallback scores are used."
        )
    weights = [v / total for v in masses]
    degree_sum = sum(factors)
    (steps, scores, intermediates, unallocated) = ([], {}, [], [])
    for h, c in enumerate(cohorts):
        steps.append(
            {
                "step": h,
                "owned_count": c["owned_count"],
                "degree": degrees[h],
                "degree_scope": c["base_scopes"][channel],
                "degree_prior": prior,
                "prior_factor": factors[h],
                "base_mass": factors[h] / degree_sum if degree_sum else 0.0,
                "coefficient": coefficients[h] if coefficients is not None else None,
                "weight": weights[h],
            }
        )
        middle = (
            c.get("projected_non_ghost", {})
            if channel == "S"
            else c.get("observed_non_ghost", c.get("non_ghost_base", {}))
        )
        intermediates.extend(
            (
                {
                    "source_step": h,
                    "source_vp": c["current_vp"],
                    "vp": vp,
                    "base_score": base,
                    "step_weight": weights[h],
                    "score": 0.0
                    if weights[h] == 0
                    else None
                    if base is None
                    else base * weights[h],
                }
                for (vp, base) in sorted(middle.items())
            )
        )
        reserved = c.get("none_unallocated_mass", 0.0) if channel == "T" else 0.0
        if reserved:
            unallocated.append(
                {
                    "source_step": h,
                    "source_vp": c["current_vp"],
                    "base_score": reserved,
                    "step_weight": weights[h],
                    "score": reserved * weights[h],
                }
            )
        for ghost in c["owned_ghosts"]:
            base = c[field][ghost]
            scores.setdefault(ghost, {"source_contributions": []})["source_contributions"].append(
                {
                    "step": h,
                    "base_score": base,
                    "step_weight": weights[h],
                    "modulated_score": None if base is None else base * weights[h],
                }
            )
            continue
    for ghost, result in scores.items():
        contributions = result["source_contributions"]
        result.update(aggregation_math.combine(contributions))
        result.update(
            owner_step=contributions[-1]["step"],
            source_steps=[r["step"] for r in contributions],
            step_weight=contributions[0]["step_weight"] if len(contributions) == 1 else None,
            modulation=mode,
        )
    return {
        "mode": mode,
        "steps": steps,
        "scores": scores,
        "intermediate_scores": intermediates,
        "unallocated_intermediate_scores": unallocated,
        "weight_formula": "w(H)=prior(H)*coefficient(H)/sum_h prior(h)*coefficient(h); prior=degree or indicator(degree>0)",
        "formula": aggregation_math.formula(),
        "terminal_mass": math.fsum((r["score"] or 0.0 for r in scores.values())),
    }


def bfs_modulate(cohorts, bfs, channel):
    mode = "history_bfs"
    field = "projected" if channel == "S" else "observed"
    degrees = [c["degrees"][channel] for c in cohorts]
    prior = "uniform"
    factors = [float(d > 0) for d in degrees]
    coefficients = bfs["coefficients"]
    masses = [factor * coefficients[h] for (h, factor) in enumerate(factors)]
    total = math.fsum(masses)
    if total <= 0:
        raise ReviewPaused(
            f"{channel} modulation has no positive mass for eligible neighbors; no fallback scores are used."
        )
    weights = [v / total for v in masses]
    degree_sum = sum(factors)
    (steps, scores, intermediates, unallocated) = ([], {}, [], [])
    for h, c in enumerate(cohorts):
        steps.append(
            {
                "step": h,
                "owned_count": c["owned_count"],
                "degree": degrees[h],
                "degree_scope": c["base_scopes"][channel],
                "degree_prior": prior,
                "prior_factor": factors[h],
                "base_mass": factors[h] / degree_sum if degree_sum else 0.0,
                "coefficient": coefficients[h] if coefficients is not None else None,
                "weight": weights[h],
            }
        )
        middle = (
            c.get("projected_non_ghost", {})
            if channel == "S"
            else c.get("observed_non_ghost", c.get("non_ghost_base", {}))
        )
        intermediates.extend(
            (
                {
                    "source_step": h,
                    "source_vp": c["current_vp"],
                    "vp": vp,
                    "base_score": base,
                    "step_weight": weights[h],
                    "score": 0.0
                    if weights[h] == 0
                    else None
                    if base is None
                    else base * weights[h],
                }
                for (vp, base) in sorted(middle.items())
            )
        )
        reserved = c.get("none_unallocated_mass", 0.0) if channel == "T" else 0.0
        if reserved:
            unallocated.append(
                {
                    "source_step": h,
                    "source_vp": c["current_vp"],
                    "base_score": reserved,
                    "step_weight": weights[h],
                    "score": reserved * weights[h],
                }
            )
        for ghost in c["owned_ghosts"]:
            base = c[field][ghost]
            scores.setdefault(ghost, {"source_contributions": []})["source_contributions"].append(
                {
                    "step": h,
                    "base_score": base,
                    "step_weight": weights[h],
                    "modulated_score": None if base is None else base * weights[h],
                }
            )
            continue
    for ghost, result in scores.items():
        contributions = result["source_contributions"]
        result.update(aggregation_math.combine(contributions))
        result.update(
            owner_step=contributions[-1]["step"],
            source_steps=[r["step"] for r in contributions],
            step_weight=contributions[0]["step_weight"] if len(contributions) == 1 else None,
            modulation=mode,
        )
    return {
        "mode": mode,
        "steps": steps,
        "scores": scores,
        "intermediate_scores": intermediates,
        "unallocated_intermediate_scores": unallocated,
        "weight_formula": "w(H)=prior(H)*coefficient(H)/sum_h prior(h)*coefficient(h); prior=degree or indicator(degree>0)",
        "formula": aggregation_math.formula(),
        "terminal_mass": math.fsum((r["score"] or 0.0 for r in scores.values())),
    }
