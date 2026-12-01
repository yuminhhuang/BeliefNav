import copy
import numpy as np
from . import opinions
from . import mixture as gmm
from . import posterior
from ..common import digest

PROTOCOL = "qj-local-explicit-gmm-v3"
MODE = "gmm_disambiguation"
MODEL = dict(
    opinions.MODEL,
    contrast_retention="latest factor; not a product of rereadings",
    hypothesis_retention="posterior retained only across identical opinion identities",
    missing_support="incomplete joint opinion excluded and recorded; no fabricated scores",
)


def summarize(state):
    model = state["mixture"]
    (mean, covariance) = gmm.moments(model)
    disagreement = covariance - np.eye(len(mean)) * model["variance"]
    if state.get("full_posterior"):
        stats = posterior.moments(full_spec(state))
        indices = [state["full_posterior"]["prior"]["keys"].index(g) for g in state["keys"]]
        mean = stats["mean"][indices]
        covariance = stats["covariance"][np.ix_(indices, indices)]
        disagreement = stats["disagreement_covariance"][np.ix_(indices, indices)]
        for c, weight in zip(model["components"], stats["component_weights"]):
            c["weight"] = float(weight)
        state["hidden_pair_variables"] = [
            g for g in state["full_posterior"]["prior"]["keys"] if g not in state["keys"]
        ]
    state.update(
        mean=mean.tolist(),
        covariance=covariance.tolist(),
        role_weights={
            c["role"]: dict.fromkeys(state["keys"], c["weight"]) for c in model["components"]
        },
        disagreement_covariance=disagreement.tolist(),
        sampling="explicit_gmm_unclipped",
        model=copy.deepcopy(MODEL),
        semantics="uncalibrated joint utility mixture; same-image contrast is one replaceable factor",
    )
    return state


def update(previous, keys, base, identity, measurements):
    update_mode = "full_posterior"
    if any((m.get("role", "reassessment") != "reassessment" for m in measurements)):
        raise ValueError("GMM disambiguation cannot become a third score opinion")
    compatible = (
        previous
        and previous.get("protocol") == PROTOCOL
        and (previous.get("identity") == identity)
        and (previous.get("update_mode", "weights_only") == update_mode)
    )
    old = previous if compatible else None
    local = opinions.update(
        old.get("opinion_state") if old else None, keys, base, identity, measurements
    )
    supported = copy.deepcopy(local)
    excluded = {
        role: "incomplete_live_support"
        for (role, opinion) in local["opinions"].items()
        if not set(local["keys"]) <= set(opinion["scores"])
    }
    supported["opinions"] = {
        role: opinion for (role, opinion) in supported["opinions"].items() if role not in excluded
    }
    model = gmm.from_local(supported, ("original", "reassessment"))
    basis = digest(
        [
            (c["role"], c["identity"], local["opinions"][c["role"]]["participation"])
            for c in model["components"]
        ]
    )
    retained = bool(old and old["basis_identity"] == basis)
    if retained:
        weights = {c["role"]: c["weight"] for c in old["mixture"]["components"]}
        for component in model["components"]:
            component["weight"] = weights[component["role"]]
        model["assimilated"] = list(old["mixture"].get("assimilated", []))
    state = {
        "protocol": PROTOCOL,
        "identity": identity,
        "keys": list(local["keys"]),
        "opinions": copy.deepcopy(local["opinions"]),
        "opinion_state": local,
        "measurements": list(local["measurements"]),
        "updates": list(local["updates"]),
        "mixture": model,
        "basis_identity": basis,
        "excluded_opinions": excluded,
        "contrast_seen": list(old["contrast_seen"]) if old else [],
        "contrast": copy.deepcopy(old.get("contrast")) if retained else None,
        "posterior_retention": "same_hypotheses" if retained else "new_hypotheses_equal_prior",
    }
    state["update_mode"] = update_mode
    if retained and old.get("full_posterior"):
        factor = copy.deepcopy(old["full_posterior"])
        prior = role_prior(state)
        archived = factor["prior"]
        missing = [g for g in (factor["first"], factor["second"]) if g not in prior["keys"]]
        for c in prior["components"]:
            saved = next(
                (
                    x
                    for x in archived["components"]
                    if x["role"] == c["role"] and x["identity"] == c["identity"]
                )
            )
            c["mean"].extend((saved["mean"][archived["keys"].index(g)] for g in missing))
        prior["keys"].extend(missing)
        factor["prior"] = prior
        state["full_posterior"] = factor
    return summarize(state)


def role_prior(state):
    base = copy.deepcopy(state["mixture"])
    total = sum((state["opinions"][c["role"]]["participation"] for c in base["components"]))
    for c in base["components"]:
        c["weight"] = state["opinions"][c["role"]]["participation"] / total
    base["assimilated"] = []
    base.pop("update", None)
    return base


def full_spec(state):
    factor = state["full_posterior"]
    return posterior.prepare(
        factor["prior"], factor["first"], factor["second"], factor["probabilities"]
    )


def assimilate(state, first, second, probabilities, evidence_id, request_hash):
    out = copy.deepcopy(state)
    if evidence_id in out["contrast_seen"]:
        out["updates"].append({"identity": evidence_id, "kind": "contrast_already_seen_no_update"})
        return out
    base = role_prior(out)
    out["mixture"] = gmm.reweight(base, first, second, probabilities, evidence_id)
    out["contrast_seen"].append(evidence_id)
    out["contrast"] = dict(
        out["mixture"]["update"],
        request_hash=request_hash,
        pair_after=gmm.pair(out["mixture"], first, second),
    )
    out["full_posterior"] = dict(
        prior=base, first=first, second=second, probabilities=out["contrast"]["probabilities"]
    )
    out["contrast"]["semantics"] = (
        "full joint sign likelihood; one replacement factor, including within-component conditioning"
    )
    out["contrast"]["pair_after"] = pair(out, first, second)
    out["updates"].append(
        {
            "identity": evidence_id,
            "kind": "contrast_factor_replaced",
            "previous_identity": (state.get("contrast") or {}).get("evidence_id"),
        }
    )
    return summarize(out)


def conflict(state):
    if state.get("full_posterior"):
        stats = posterior.moments(full_spec(state))
        proxy = copy.deepcopy(state["mixture"])
        indices = [state["full_posterior"]["prior"]["keys"].index(g) for g in state["keys"]]
        for c, mu, w in zip(
            proxy["components"], stats["component_means"], stats["component_weights"]
        ):
            c.update(mean=mu[indices].tolist(), weight=float(w))
        return gmm.conflict(proxy)
    return gmm.conflict(state["mixture"])


def pair(state, first, second):
    if not state.get("full_posterior"):
        return gmm.pair(state["mixture"], first, second)
    spec = full_spec(state)
    stats = posterior.moments(spec)
    (i, j) = (spec["keys"].index(first), spec["keys"].index(second))
    variance = stats["covariance"][i, i] + stats["covariance"][j, j] - 2 * stats["covariance"][i, j]
    p = stats["pair_probability"]
    result = dict(
        first=first,
        second=second,
        difference_mean=float(stats["mean"][i] - stats["mean"][j]),
        difference_variance=float(variance),
        update="full_sign_likelihood",
    )
    if (i, j) == (spec["j"], spec["i"]):
        p = 1 - p
    elif (i, j) != (spec["i"], spec["j"]):
        draws = posterior.samples(spec, np.random.default_rng(20261019), 65536)
        p = float(np.mean(draws[:, i] > draws[:, j]))
        result["probability_samples"] = len(draws)
    result["gmm_probability"] = p
    return result


def samples(state, seed, count):
    model = state["mixture"]
    rng = np.random.default_rng(int(digest(seed)[:16], 16))
    if state.get("full_posterior"):
        spec = full_spec(state)
        return posterior.samples(spec, rng, count)[
            :, [spec["keys"].index(g) for g in state["keys"]]
        ]
    components = model["components"]
    index = rng.choice(len(components), size=count, p=[c["weight"] for c in components])
    values = np.asarray([c["mean"] for c in components])
    return values[index] + rng.standard_normal((count, len(state["keys"]))) * np.sqrt(
        model["variance"]
    )
