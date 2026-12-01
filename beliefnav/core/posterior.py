import math
import numpy as np
from scipy.special import ndtr, ndtri


def prepare(model, first, second, probabilities):
    keys = model["keys"]
    (i, j) = (keys.index(first), keys.index(second))
    q = np.asarray(probabilities, dtype=float)
    w = np.asarray([c["weight"] for c in model["components"]], dtype=float)
    mu = np.asarray([c["mean"] for c in model["components"]], dtype=float)
    var = float(model["variance"])
    if (
        i == j
        or len(set(keys)) != len(keys)
        or q.shape != (3,)
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (q.sum() <= 0)
        or (not np.isfinite(w).all())
        or (w < 0).any()
        or (abs(w.sum() - 1) > 1e-10)
        or (mu.shape != (len(w), len(keys)))
        or (not np.isfinite(mu).all())
        or (not np.isfinite(var))
        or (var <= 0)
    ):
        raise ValueError("Invalid sign-likelihood GMM")
    q = q / q.sum()
    z = (mu[:, i] - mu[:, j]) / math.sqrt(2 * var)
    (p, n) = (ndtr(z), ndtr(-z))
    likelihood = np.array([q[0] + q[2], q[1] + q[2]])
    masses = w[:, None] * np.stack([p, n], axis=1) * likelihood
    normalizer = masses.sum()
    if normalizer <= 0:
        raise ValueError("Sign mass underflow")
    return dict(
        keys=keys,
        i=i,
        j=j,
        q=q,
        w=w,
        mu=mu,
        var=var,
        z=z,
        p=p,
        n=n,
        likelihood=likelihood,
        masses=masses / normalizer,
        normalizer=normalizer,
    )


def moments(spec):
    (mu, w, var) = (spec["mu"], spec["w"], spec["var"])
    v = np.zeros(mu.shape[1])
    (v[spec["i"]], v[spec["j"]]) = (math.sqrt(var / 2), -math.sqrt(var / 2))
    phi = np.exp(-(spec["z"] ** 2) / 2) / math.sqrt(2 * math.pi)
    (pos, neg) = spec["likelihood"]
    mass = pos * spec["p"] + neg * spec["n"]
    first = mass[:, None] * mu + (pos - neg) * phi[:, None] * v
    raw = np.eye(len(v)) * var + mu[:, :, None] * mu[:, None, :]
    shift = (
        mu[:, :, None] * v[None, None, :]
        + v[None, :, None] * mu[:, None, :]
        - spec["z"][:, None, None] * np.outer(v, v)
    )
    second = mass[:, None, None] * raw + (pos - neg) * phi[:, None, None] * shift
    mean = w @ first / spec["normalizer"]
    covariance = np.einsum("k,kij->ij", w, second) / spec["normalizer"] - np.outer(mean, mean)
    component_means = np.divide(first, mass[:, None], out=mu.copy(), where=mass[:, None] > 0)
    component_weights = spec["masses"].sum(axis=1)
    residual = component_means - mean
    return dict(
        mean=mean,
        covariance=(covariance + covariance.T) / 2,
        component_weights=component_weights,
        component_means=component_means,
        disagreement_covariance=residual.T * component_weights @ residual,
        pair_probability=float(spec["masses"][:, 0].sum()),
    )


def samples(spec, rng, count):
    cell = rng.choice(len(spec["w"]) * 2, size=count, p=spec["masses"].ravel())
    (component, positive) = (cell // 2, cell % 2 == 0)
    mu = spec["mu"][component]
    out = mu + rng.standard_normal(mu.shape) * math.sqrt(spec["var"])
    u = rng.random(count)
    tail = u * np.where(positive, spec["p"][component], spec["n"][component])
    tail = np.clip(tail, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    scalar_noise = np.where(positive, -ndtri(tail), ndtri(tail)) * math.sqrt(spec["var"])
    (i, j) = (spec["i"], spec["j"])
    current_noise = (out[:, i] - mu[:, i] - (out[:, j] - mu[:, j])) / math.sqrt(2)
    correction = (scalar_noise - current_noise) / math.sqrt(2)
    out[:, i] += correction
    out[:, j] -= correction
    return out
