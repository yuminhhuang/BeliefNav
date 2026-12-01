import copy, math
import numpy as np


def cdf(value):
    return 0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0)))


def from_local(local, roles=None):
    keys = local["keys"]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Invalid common support")
    variance = float(local["model"]["within_opinion_variance"])
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Invalid within-component variance")
    components = []
    for role, opinion in local["opinions"].items():
        if roles is not None and role not in roles:
            continue
        weight = float(opinion["participation"])
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("Invalid participation")
        if not weight:
            continue
        if not set(keys) <= set(opinion["scores"]):
            raise ValueError("Incomplete opinion support; no fabricated scores")
        mean = [float(opinion["scores"][g]) for g in keys]
        if not np.isfinite(mean).all():
            raise ValueError("Nonfinite opinion")
        components.append(
            {"role": role, "identity": opinion["identity"], "weight": weight, "mean": mean}
        )
    total = sum((c["weight"] for c in components))
    if total <= 0:
        raise ValueError("No active hypothesis")
    for c in components:
        c["weight"] /= total
    return {
        "keys": list(keys),
        "components": components,
        "variance": variance,
        "assimilated": [],
        "calibrated": False,
    }


def moments(model):
    values = np.asarray([c["mean"] for c in model["components"]])
    weights = np.asarray([c["weight"] for c in model["components"]])
    mean = weights @ values
    residual = values - mean
    covariance = np.eye(len(mean)) * model["variance"] + residual.T * weights @ residual
    return (mean, covariance)


def pair(model, first, second):
    if first == second:
        raise ValueError("Contrast must use different candidates")
    (i, j) = (model["keys"].index(first), model["keys"].index(second))
    (mean, covariance) = moments(model)
    variance = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
    std = math.sqrt(2 * model["variance"])
    components = []
    for c in model["components"]:
        delta = c["mean"][i] - c["mean"][j]
        components.append(
            {
                "role": c["role"],
                "weight": c["weight"],
                "difference_mean": delta,
                "p_first_gt_second": cdf(delta / std),
            }
        )
    return {
        "first": first,
        "second": second,
        "difference_mean": float(mean[i] - mean[j]),
        "difference_variance": float(variance),
        "component_difference_std": std,
        "single_gaussian_probability": cdf((mean[i] - mean[j]) / math.sqrt(variance)),
        "gmm_probability": sum((c["weight"] * c["p_first_gt_second"] for c in components)),
        "components": components,
    }


def conflict(model):
    (mean, _) = moments(model)
    leader = int(np.argmax(mean))
    values = np.asarray([c["mean"] for c in model["components"]])
    weights = np.asarray([c["weight"] for c in model["components"]])
    opportunity = weights @ np.maximum(values - values[:, leader, None], 0.0)
    challenger = int(np.argmax(opportunity))
    return {
        "leader": model["keys"][leader],
        "challenger": model["keys"][challenger] if opportunity[challenger] > 1e-12 else None,
        "expected_positive_advantage": float(opportunity[challenger]),
        "component_identity_evpi": float(weights @ values.max(axis=1) - mean[leader]),
        "component_leaders": {
            c["role"]: model["keys"][int(np.argmax(c["mean"]))] for c in model["components"]
        },
    }


def reweight(model, first, second, probabilities, evidence_id):
    out = copy.deepcopy(model)
    if evidence_id in out["assimilated"]:
        return out
    q = np.asarray(probabilities, dtype=float)
    if q.shape != (3,) or not np.isfinite(q).all() or (q < 0).any() or (q.sum() <= 0):
        raise ValueError("Expected A/B/UNRESOLVED probabilities")
    q = q / q.sum()
    stats = pair(model, first, second)
    likelihoods = [
        q[0] * c["p_first_gt_second"] + q[1] * (1 - c["p_first_gt_second"]) + q[2]
        for c in stats["components"]
    ]
    posterior = np.asarray([c["weight"] for c in out["components"]]) * likelihoods
    if posterior.sum() <= 0:
        raise ValueError("Incompatible evidence")
    posterior /= posterior.sum()
    for c, weight in zip(out["components"], posterior):
        c["weight"] = float(weight)
    out["assimilated"].append(evidence_id)
    out["update"] = {
        "probabilities": q.tolist(),
        "likelihoods": list(map(float, likelihoods)),
        "first": first,
        "second": second,
        "evidence_id": evidence_id,
        "semantics": "one soft-compatibility factor; uncalibrated, correlated rereading",
    }
    return out
