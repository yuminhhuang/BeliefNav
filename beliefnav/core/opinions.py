import copy
import numpy as np

PROTOCOL = "qj-local-opinion-moments-v2"
ROLES = ("original", "reassessment")
MODEL = {
    "within_opinion_variance": 1.0 / 12.0,
    "calibrated": False,
    "role_prior": "equal; explicit UNRESOLVED discounts participation",
    "retention": "latest distinct opinion per role; original counted once",
    "parameter_policy": "one representative noise model; no ratio sweep",
}


def _scores(scores):
    out = {str(k): float(v) for (k, v) in scores.items()}
    if not out or not all((np.isfinite(v) and -1e-08 <= v <= 1 + 1e-08 for v in out.values())):
        raise ValueError("Local opinions require finite projected utilities in [0,1]")
    return {k: min(1.0, max(0.0, v)) for (k, v) in out.items()}


def update(previous, keys, base, identity, measurements):
    keys = list(map(str, keys))
    if not keys or len(keys) != len(set(keys)) or (not set(keys) <= set(base)):
        raise ValueError("Invalid local belief support")
    compatible = (
        previous and previous.get("protocol") == PROTOCOL and (previous.get("identity") == identity)
    )
    opinions = copy.deepcopy(previous["opinions"]) if compatible else {}
    seen = set(previous["measurements"]) if compatible else set()
    opinions["original"] = {
        "identity": identity + ":original",
        "role": "original",
        "scores": _scores({g: base[g] for g in keys}),
        "participation": 1.0,
        "unresolved": 0.0,
        "provider": "original_camera_choice",
    }
    updates = []
    for item in measurements:
        role = item.get("role", "reassessment")
        if role not in ROLES[1:]:
            raise ValueError("Invalid opinion role")
        token = item["identity"]
        if not item.get("learned", True):
            updates.append({"identity": token, "role": role, "kind": "unlearned_no_update"})
            continue
        values = _scores(item["scores"])
        uncertainty = float(item.get("unresolved", 0.0))
        if not np.isfinite(uncertainty) or not 0 <= uncertainty <= 1:
            raise ValueError("Invalid UNRESOLVED probability")
        if token in seen:
            current = opinions.get(role)
            if current and current["identity"] == token:
                for g, value in values.items():
                    current["scores"].setdefault(g, value)
            updates.append({"identity": token, "role": role, "kind": "no_new_evidence"})
            continue
        old = opinions.get(role)
        opinions[role] = {
            "identity": token,
            "role": role,
            "scores": values,
            "participation": 1 - uncertainty,
            "unresolved": uncertainty,
            "provider": item.get("provider"),
            "request_hash": item.get("request_hash"),
        }
        seen.add(token)
        updates.append(
            {
                "identity": token,
                "role": role,
                "kind": "opinion_replaced" if old else "opinion_added",
                "replaced_identity": old["identity"] if old else None,
                "unresolved": uncertainty,
                "participation": 1 - uncertainty,
            }
        )
    roles = [r for r in ROLES if r in opinions]
    values = np.zeros((len(roles), len(keys)))
    weights = np.zeros_like(values)
    for i, role in enumerate(roles):
        opinion = opinions[role]
        for j, g in enumerate(keys):
            if g in opinion["scores"]:
                values[i, j] = opinion["scores"][g]
                weights[i, j] = opinion["participation"]
    weights /= weights.sum(axis=0, keepdims=True)
    mean = (weights * values).sum(axis=0)
    residuals = np.sqrt(weights) * (values - mean)
    disagreement = residuals.T @ residuals
    within = np.eye(len(keys)) * MODEL["within_opinion_variance"]
    covariance = within + disagreement
    return {
        "protocol": PROTOCOL,
        "identity": identity,
        "keys": keys,
        "mean": mean.tolist(),
        "covariance": covariance.tolist(),
        "opinions": opinions,
        "measurements": sorted(seen),
        "updates": updates,
        "role_weights": {r: dict(zip(keys, weights[i].tolist())) for (i, r) in enumerate(roles)},
        "disagreement_covariance": disagreement.tolist(),
        "model": copy.deepcopy(MODEL),
        "sampling": "latent_gaussian_unclipped",
        "semantics": "moment-matched opinion mixture, not independent evidence or calibrated success probability; partial support uses masked PSD moments; score-error intervals may exceed [0,1]",
    }
