"""Bounded offline experiments. Predictions can select trials but never replace observations."""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from . import naval_arch as na

# Input axes, objective axes and their signs (minimise = +1).
STUDIES = {
    "resistance": (("Speed · m/s", "Draft · m"), ("Resistance · N", "Displacement · t"), (1, -1)),
    "form": (("Length factor", "Beam factor"), ("Effective power · W", "KMT · m"), (1, -1)),
    "design": (("Pitch ratio", "Area ratio"), ("Efficiency", "KT"), (-1, -1)),
    "rating": (("Advance · m/s", "Shaft · rpm"), ("Torque · N m", "Thrust · N"), (1, -1)),
    "coupling": (("Wake fraction", "Thrust deduction"), ("Delivered power · W", "Shaft · rpm"), (1, 1)),
    "waves": (
        ("Significant height · m", "Peak period · s"),
        ("Elevation RMS · m", "Zero-crossing period · s"),
        (1, -1),
    ),
}


class GaussianProcess:
    """Standardized Matérn 5/2 GP. Valid only inside the sampled support of one experiment."""

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if (
            self.x.ndim != 2
            or y.shape != (len(self.x),)
            or len(y) < 2
            or not np.isfinite(self.x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("A model requires paired, finite training data.")
        self.mean, self.scale = np.mean(y), max(np.std(y), 1e-12)
        self.factor = cho_factor(self.kernel(x) + np.eye(len(x)) * 1e-7)
        self.weights = cho_solve(self.factor, (y - self.mean) / self.scale)

    def kernel(self, x):
        r = cdist(x, self.x) * math.sqrt(5) / 0.4
        return (1 + r + r * r / 3) * np.exp(-r)

    def predict(self, x):
        k = self.kernel(x)
        m = k @ self.weights
        var = np.maximum(0, 1 - np.sum(k * cho_solve(self.factor, k.T).T, axis=1))
        return self.mean + self.scale * m, self.scale * np.sqrt(var)


def sample(method, n, seed):
    from scipy.stats import qmc

    if method == "factorial":
        return np.array(list(itertools.product(np.linspace(0, 1, math.isqrt(n)), repeat=2)))
    if method == "sobol":
        return qmc.Sobol(2, seed=seed).random_base2(int(math.log2(n)))
    if method == "sensitivity":
        # Jansen estimators using paired independent dimensions, not marginal correlations.
        ab = qmc.Sobol(4, seed=seed).random_base2(int(math.log2(n // 4)))
        return np.vstack([ab[:, :2], ab[:, 2:], ab[:, [2, 1]], ab[:, [0, 3]]])
    if method == "morris":
        rng = np.random.default_rng(seed)
        result = []
        for _ in range(n // 3):
            base = rng.integers(0, 3, size=2) / 5
            delta = np.where(rng.integers(0, 2, size=2), 0.6, -0.6)
            base += np.maximum(-delta, 0)
            result.extend([base, base + [delta[0], 0], base + delta])
        return np.clip(result, 0, 1)
    if method in ("lhs", "adaptive"):
        return qmc.LatinHypercube(2, seed=seed).random(n if method == "lhs" else max(6, n * 2 // 3))
    raise ValueError("Unknown sampling strategy")


def _roles(method, count, seed):
    """Reserve validation responses before choosing a single adaptive trial."""
    roles = np.full(count, "fit", dtype=object)
    if method not in ("morris", "sensitivity") and count >= 10:
        order = np.random.default_rng(seed).permutation(count)
        n_test = max(3, count // 5)
        roles[order[:n_test]] = "holdout"
        # A finite 90% order statistic needs at least 9 calibration examples.
        # Preserve at least 15 initial training points after both splits.
        if count >= 30:
            n_cal = max(9, count // 4)
            roles[order[n_test : n_test + n_cal]] = "calibration"
    return roles.tolist()


def _choose(x, rows, sign, low, high, rng):
    """Propose a trial in the requested box using only fit-set responses."""
    pool = rng.random((512, 2))
    distance = cdist(pool, x).min(axis=1)
    keep = distance >= 0.025
    pool, distance = pool[keep], distance[keep]
    if len(pool) == 0:
        raise ValueError("No distinct trials remain in the candidate pool.")
    fit = [i for i, r in enumerate(rows) if r["role"] == "fit"]
    feasible = [rows[i]["y"] * sign for i in fit if rows[i]["eligible"]]
    if len(fit) >= 5:
        values = np.array([rows[i]["y"] for i in fit]) * sign
        p_feasible = np.ones(len(pool))
        constrained = low is not None or high is not None
        if constrained:
            second = np.array([rows[i]["z"] for i in fit])
            z, spread = GaussianProcess(x[fit], second).predict(pool)
            spread = np.maximum(spread, 1.0e-12)
            p_feasible = (ndtr((high - z) / spread) if high is not None else 1.0) - (
                ndtr((low - z) / spread) if low is not None else 0.0
            )
        if feasible and np.ptp(values) > 1.0e-12:
            mu, spread = GaussianProcess(x[fit], values).predict(pool)
            gain = min(feasible) - mu
            z = gain / np.maximum(spread, 1.0e-12)
            ei = gain * ndtr(z) + spread * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
            scores = ei * p_feasible
            if np.max(scores) > 1.0e-12 * np.ptp(values):
                reason = (
                    "Highest expected improvement weighted by the chance of meeting the secondary limits."
                    if constrained
                    else "Highest expected improvement among the screened candidates."
                )
                return pool[np.argmax(scores)], reason
        if constrained and np.max(p_feasible) > 1.0e-6:
            return pool[
                np.argmax(distance * p_feasible)
            ], "Test an unsampled region likely to meet the secondary limits."
    return pool[np.argmax(distance)], "Check an unsampled part of the requested range."


# Equal-tailed 90% posterior interval under a Gaussian response.
_NOMINAL = 1.6448536269514722


def _audit(x, rows):
    """Fit only on the declared training set. Evaluate once on untouched responses."""

    def partition(role):
        ids = [i for i, r in enumerate(rows) if r["role"] == role]
        return x[ids], np.asarray([rows[i]["y"] for i in ids], dtype=float)

    train, response = partition("fit")
    hold, target = partition("holdout")
    cal, truth = partition("calibration")
    if len(response) < 5 or len(target) < 3 or (len(truth) and len(truth) < 9):
        raise ValueError("Use a complete study with at least three holdout points.")
    model = GaussianProcess(train, response)
    scale = float(np.ptp(response))
    # Keep the nominal spread as a floor. Space-filling designs are not iid,
    # so empirical calibration here does not give a distribution-free guarantee.
    factor = _NOMINAL
    if len(truth):
        m, s = model.predict(cal)
        scores = np.abs(m - truth) / np.maximum(s, 1.0e-12)
        rank = math.ceil(0.90 * (len(truth) + 1))
        factor = max(_NOMINAL, float(np.sort(scores)[rank - 1]))
    pred, sigma = model.predict(hold)
    residual = abs(pred - target)
    rmse = float(np.sqrt(np.mean(residual**2)))
    reason = ""
    if scale <= 1.0e-12 or not math.isfinite(factor) or rmse > 0.10 * scale:
        reason = "Holdout RMSE exceeded 10% of the training range or the response is constant."
    elif any(r.get("warnings") for r in rows):
        reason = "Model disabled because trial inputs exceeded a physics validity limit."
    empirical = float(np.mean(residual <= factor * sigma))
    audit = dict(
        model="Matérn 5/2",
        fit=len(train),
        holdout=len(hold),
        calibration=len(cal),
        interval_method="Split residual calibration" if len(cal) else "Nominal Gaussian posterior",
        interval_factor=factor,
        level=0.90,
        coverage=empirical,
        rmse=rmse,
        mae=float(np.mean(residual)),
        mean_sigma=float(sigma.mean()),
        rmse_fraction=rmse / scale if scale > 1.0e-12 else None,
        training_range=scale,
        reason=reason,
        prediction_enabled=not reason,
        scope="Screening model only. Holdout coverage describes these trials, not CFD or another hull.",
    )
    return model, audit


def run_experiment(kind, method, n, seed, lower, upper, evaluator, *, secondary_min=None, secondary_max=None):
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (
        kind not in STUDIES
        or not 8 <= n <= 128
        or lower.shape != (2,)
        or upper.shape != (2,)
        or not np.all(np.isfinite([lower, upper]))
        or not np.all(upper > lower)
    ):
        raise ValueError("Use two finite increasing bounds and a budget of 8–128.")
    if any(not math.isfinite(a) for a in (secondary_min, secondary_max) if a is not None) or (
        secondary_min is not None and secondary_max is not None and secondary_min > secondary_max
    ):
        raise ValueError("Secondary limits must be finite and the minimum cannot exceed the maximum.")
    x = sample(method, n, seed)
    sign = np.asarray(STUDIES[kind][2])
    rows = []
    initial = len(x)
    split = _roles(method, initial, seed)

    def observe(u, role, reason=""):
        a, b = lower + (upper - lower) * u
        try:
            y, z, details, warnings = evaluator(float(a), float(b))
            if not np.isfinite([y, z]).all():
                raise ValueError("Non-finite objective")
            row = dict(y=float(y), z=float(z), details=details, warnings=warnings)
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            row = dict(y=None, z=None, details={}, warnings=[str(exc)])
        if row["y"] is None or row["warnings"]:
            role = "excluded"
        eligible = (
            role != "excluded"
            and (secondary_min is None or row["z"] >= secondary_min)
            and (secondary_max is None or row["z"] <= secondary_max)
        )
        rows.append(
            dict(
                row,
                a=float(a),
                b=float(b),
                pareto=False,
                eligible=bool(eligible),
                phase="adaptive" if reason else "initial",
                role=role,
                acquisition=reason,
            )
        )

    for u, role in zip(x, split, strict=True):
        observe(u, role)
    rng = np.random.default_rng(seed + 1)
    if method == "adaptive":
        while len(x) < n:
            u, reason = _choose(x, rows, sign[0], secondary_min, secondary_max, rng)
            observe(u, "fit", reason)
            x = np.vstack([x, u])
    valid = [i for i, r in enumerate(rows) if r["eligible"]]
    costs = np.array([[rows[i]["y"], rows[i]["z"]] for i in valid]) * sign if valid else np.empty((0, 2))
    for i, cost in zip(valid, costs):
        rows[i]["pareto"] = not bool(np.any((costs <= cost).all(axis=1) & (costs < cost).any(axis=1)))
    best = min(valid, key=lambda i: (rows[i]["y"] * sign[0], rows[i]["z"] * sign[1])) if valid else None
    sensitivity = {}
    failed = sum(r["y"] is None for r in rows)
    excluded = sum(r["role"] == "excluded" for r in rows)
    gp = None
    if not excluded:
        y = np.array([r["y"] for r in rows])
        if method == "sensitivity" and np.var(y) > 1.0e-15:
            a, b, c, d = np.split(y, 4)
            v = np.var(np.r_[a, b], ddof=1)
            if v > 1.0e-15:
                sensitivity = dict(
                    first=[float(1 - np.mean((b - i) ** 2) / (2 * v)) for i in (c, d)],
                    total=[float(np.mean((a - i) ** 2) / (2 * v)) for i in (c, d)],
                )
        if method == "morris":
            sensitivity = dict(mu_star=np.mean(abs(np.diff(y.reshape(-1, 3), axis=1)) / 0.6, axis=0).tolist())
        if "holdout" in split:
            _, gp = _audit(x, rows)
    warnings = []
    if excluded:
        warnings.append(
            f"{excluded} failed or out-of-scope trials excluded. Resolve warnings before predicting."
        )
    elif gp and gp["reason"]:
        warnings.append(gp["reason"])
    elif gp:
        if not gp["calibration"]:
            warnings.append("Nominal interval only. Use at least 30 initial points for residual calibration.")
        if gp["coverage"] < 0.9:
            warnings.append("Holdout interval coverage below 90%. Verify with additional calculations.")
    elif method not in ("sensitivity", "morris"):
        warnings.append("At least ten initial trials are needed for a model check.")
    proposal = None
    if any(r["role"] == "fit" for r in rows) and method not in ("morris", "sensitivity"):
        u, reason = _choose(x, rows, sign[0], secondary_min, secondary_max, rng)
        a, b = lower + (upper - lower) * u
        proposal = dict(a=float(a), b=float(b), reason=reason)
    message = (
        "Verify this evaluated candidate at the required duty before changing the design."
        if best is not None
        else "No eligible operating point. Check the secondary limits and valid operating range."
    )
    return dict(
        rows=rows,
        sensitivity=sensitivity,
        gp=gp,
        failed=failed,
        advice=dict(eligible=len(valid), best_index=best, next=proposal, message=message, warnings=warnings),
    )


def interpolate(study, a, b):
    """Refit the identical audited training set, with no calibration or holdout leakage."""
    from scipy.spatial import Delaunay, QhullError

    rows = study["rows"]
    if not study.get("gp") or study.get("failed") or not 10 <= len(rows) <= 128:
        raise ValueError("Use a complete study with at least three holdout points.")
    if any(r.get("warnings") for r in rows):
        raise ValueError("Model disabled because trial inputs exceeded a physics validity limit.")
    if any(r.get("role") not in {"fit", "holdout", "calibration"} for r in rows):
        raise ValueError("Regenerate this study to record training, calibration and holdout roles.")
    low = np.array(study["request"]["lower"])
    high = np.array(study["request"]["upper"])
    x = np.array([(r["a"], r["b"]) for r in rows])
    y = np.array([r["y"] for r in rows], dtype=float)
    if (
        not np.isfinite(y).all()
        or not np.isfinite(x).all()
        or not np.isfinite([a, b]).all()
        or not np.isfinite([low, high]).all()
        or not np.all(high > low)
    ):
        raise ValueError("Invalid study data")
    x = (x - low) / (high - low)
    if (x < -1.0e-10).any() or (x > 1 + 1.0e-10).any():
        raise ValueError("Saved points outside the study bounds.")
    target = (np.array([[a, b]]) - low) / (high - low)
    model, gp = _audit(x, rows)
    if not gp["prediction_enabled"]:
        raise ValueError(gp["reason"])
    try:
        if Delaunay(model.x).find_simplex(target)[0] < 0:
            raise ValueError("Point outside the convex hull of the training inputs.")
    except QhullError as exc:
        raise ValueError("Training points do not span both axes.") from exc
    yhat, sigma = model.predict(target)
    half = float(gp["interval_factor"] * sigma[0])
    if half > _NOMINAL * 0.10 * gp["training_range"] or not np.isfinite([yhat[0], sigma[0], half]).all():
        raise ValueError("Local uncertainty too high. Add evaluations near this point.")
    estimate = float(yhat[0])
    kind = study["request"].get("kind")
    if (kind == "design" and estimate > 1) or (kind and estimate <= 0):
        raise ValueError("Estimate outside the physical operating range. Evaluate this point directly.")
    return dict(
        estimate=estimate,
        sigma=float(sigma[0]),
        lower=estimate - half,
        upper=estimate + half,
        level=gp["level"],
        interval_method=gp["interval_method"],
        calibrated=bool(gp["calibration"]),
        metric=study["axes"][1][0],
        source="Within-study GP interpolation. Verify with physics.",
        fingerprint=study["fingerprint"],
    )


def evaluator(kind, full, cfg, rho, mu, g, speed, draft, settings, fixed_curve=None):
    """Create a study-local evaluator. No mutation of the CAD project or its solver caches."""
    from scipy.integrate import trapezoid

    from . import features, hydrostatics, propeller, waves
    from .propeller import bseries, thrust_for

    def curve():
        if fixed_curve is not None:
            return fixed_curve
        return bseries(settings.blades, settings.area, settings.pitch)

    @lru_cache(maxsize=64)
    def wetted(t, lx=1.0, by=1.0):
        if full is None:
            raise ValueError("Load a hull first.")
        mesh = full
        if lx != 1.0 or by != 1.0:
            # Constant-volume affine transformation about the active waterplane.
            mesh = full.copy()
            z0 = float(full.bounds[0, 2]) + t
            mesh.vertices = (mesh.vertices - [0, 0, z0]) * [lx, by, 1 / (lx * by)] + [0, 0, z0]
        else:
            z0 = float(full.bounds[0, 2]) + t
        if not mesh.bounds[0, 2] < z0 < mesh.bounds[1, 2]:
            raise ValueError("Waterline outside the hull.")
        h = hydrostatics.hydrostatics_at(mesh, z0, rho, g)
        feat = features.hull_features(mesh, V=speed, nu=mu / rho, g=g, z_wl=z0)
        return h, feat, na.holtrop_input(h, feat, cfg.get("holtrop"), rho, mu, g)

    def resistance(v, t, lx=1.0, by=1.0):
        h, feat, inp = wetted(t, lx, by)
        result = na.empirical_resistance(
            inp,
            v,
            hyd=asdict(h),
            feats=feat,
            cfg=cfg,
            include_correlation_allowance=bool(
                (cfg.get("holtrop") or {}).get("include_correlation_allowance", True)
            ),
        )
        warn = [
            k[6:].replace("_", " ") + " outside regression range"
            for k, s in result.notes.items()
            if k.startswith("valid_") and not s
        ]
        if result.notes.get("warning"):
            warn.append(str(result.notes["warning"]))
        if result.R_T <= 0:
            raise ValueError("Non-positive resistance")
        return h, result, warn

    def run(a, b):
        if kind == "waves":
            w = np.geomspace(0.05, 12, 1024) * 2 * np.pi / b
            spectrum = waves.jonswap_spectrum(w, a, b, settings.gamma, g)
            m0, m2 = trapezoid(spectrum, w), trapezoid(spectrum * w * w, w)
            return math.sqrt(m0), 2 * math.pi * math.sqrt(m0 / m2), {"m0_m2": m0}, []
        if kind == "design":
            ow = bseries(settings.blades, b, a)
            j = settings.advance
            if j >= ow.j_zero_thrust() or ow.kq(j) <= 0 or ow.kt(j) <= 0:
                raise ValueError("Outside positive-thrust operating range")
            if not 0 <= ow.eta0(j) <= 1:
                raise ValueError("Open-water efficiency outside its physical range")
            return ow.eta0(j), ow.kt(j), {"J": j, "KQ": ow.kq(j)}, []
        if kind in ("rating", "coupling"):
            ow = curve()
            d = settings.diameter
            warn = []
            if kind == "coupling":
                _, rt, warn = resistance(speed, draft)
                va = speed * (1 - a)
                required = rt.R_T / ((1 - b) * settings.screws)
                n = propeller.n_for_thrust(required, va, d, rho, ow)
            else:
                va, n = a, b / 60
            thrust, q, j = thrust_for(n, va, d, rho, ow)
            if j < min(ow.J) or j > max(ow.J) or q <= 0 or thrust <= 0:
                raise ValueError("Outside positive open-water curve")
            extra = {"J": j, "eta0": ow.eta0(j), "shaft_W": q * n * 2 * math.pi}
            if kind == "rating":
                return q, thrust, extra, warn
            if not math.isclose(thrust, required, rel_tol=1e-5):
                raise ValueError("No thrust balance")
            return (
                extra["shaft_W"] * settings.screws / settings.eta_r,
                n * 60,
                dict(extra, per_screw_N=thrust),
                warn,
            )
        if kind == "form":
            h, r, warn = resistance(speed, draft, a, b)
            return r.P_E, h.KMT, {"volume_m3": h.VOLM, "wetted_m2": h.WSA, "draft_m": h.T}, warn
        h, r, warn = resistance(a, b)
        return r.R_T, h.VOLM * rho / 1000, {"Fn": r.fn, "effective_W": r.P_E, "wetted_m2": h.WSA}, warn

    return run
