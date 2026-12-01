import copy
import math
from .common import ReviewPaused


def inputs(snapshot, h, budget_exhausted, no_frontier):
    nodes = snapshot["nodes"]
    rows = []
    for n in nodes:
        if n["kind"] != "frontier" or n.get("masked"):
            continue
        s = n.get("view_selection") or {}
        t = n.get("observed_selection") or {}
        rows.append(
            dict(
                vp=n["vp"],
                index=n["index"],
                p=n["probability"],
                s=s.get("score"),
                s_step=s.get("updated_step"),
                t=t.get("score"),
                t_step=t.get("updated_step"),
                eligible=False,
                score=None,
            )
        )
    audit = dict(
        protocol="candidate-selection-v1",
        request=dict(mode="observed", s_scope="latest", stop_rule="policy"),
        decision_step=h,
        policy_argmax_index=snapshot["policy_argmax_index"],
        policy_argmax_vp=snapshot["policy_argmax_vp"],
        candidates=rows,
    )
    if budget_exhausted or no_frontier or (not rows):
        return (audit, "max_high_level_steps" if budget_exhausted else "no_frontier")
    if snapshot["policy_argmax_index"] == 0:
        return (audit, "policy_stop")
    return (audit, None)


def finish(audit, index, reason):
    row = next((r for r in audit["candidates"] if r["index"] == index), None)
    return dict(
        audit,
        selected_index=index,
        selected_vp=row["vp"] if row else None,
        reason=reason,
        overridden=index != audit["policy_argmax_index"],
        stop=index == 0,
    )


def eligible(audit):
    h = audit["decision_step"]
    rows = [
        r
        for r in audit["candidates"]
        if type(r["t"]) in (float, int)
        and math.isfinite(r["t"])
        and (type(r["t_step"]) is int)
        and (0 <= r["t_step"] <= h)
    ]
    if not rows:
        raise ReviewPaused("No valid candidate utility")
    return rows


def choose_utility(snapshot, h, *, budget_exhausted=False, no_frontier=False):
    (audit, stop) = inputs(snapshot, h, budget_exhausted, no_frontier)
    if stop:
        return finish(audit, 0, stop)
    rows = eligible(audit)
    top = max((r["t"] for r in rows))
    masses = [math.exp(r["t"] - top) for r in rows]
    total = math.fsum(masses)
    for r, mass in zip(rows, masses):
        r.update(
            eligible=True,
            raw_score=r["t"],
            ranking_utility=r["t"],
            effective_t=r["t"],
            score=mass / total,
            log_score=None,
        )
    winner = max(rows, key=lambda r: (r["t"], -r["index"]))
    audit["score_semantics"] = (
        "signed full-posterior expected T utility; display-only softmax share"
    )
    return finish(audit, winner["index"], "observed_candidate")


def choose_positive(snapshot, h, *, budget_exhausted=False, no_frontier=False):
    (audit, stop) = inputs(snapshot, h, budget_exhausted, no_frontier)
    if stop:
        return finish(audit, 0, stop)
    rows = eligible(audit)
    if min((r["t"] for r in rows)) < 0 or max((r["t"] for r in rows)) <= 0:
        raise ReviewPaused("No positive candidate support")
    logs = [math.log(r["t"]) if r["t"] > 0 else -math.inf for r in rows]
    top = max(logs)
    masses = [math.exp(v - top) for v in logs]
    total = math.fsum(masses)
    for r, mass, value in zip(rows, masses, logs):
        r.update(
            eligible=True,
            raw_score=math.exp(value) if value > -745 else 0.0,
            effective_t=r["t"],
            score=mass / total,
            log_score=value if math.isfinite(value) else None,
        )
    winner = max(zip(rows, logs), key=lambda item: (item[1], -item[0]["index"]))[0]
    return finish(audit, winner["index"], "observed_candidate")


def attach(snapshot, result):
    snapshot["candidate_selection"] = result
    by_id = {r["vp"]: r for r in result["candidates"]}
    for n in snapshot["nodes"]:
        if n["vp"] in by_id:
            n["selection_score"] = copy.deepcopy(by_id[n["vp"]])
