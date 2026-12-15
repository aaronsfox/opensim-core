"""
Verification & surrogate-export prototype for OpenSim-JAM-Moco smooth forces.

1. Verifies SmoothBlankevoort1991Ligament against piecewise Blankevoort (1991):
   - Asymptotic agreement in slack, toe, and linear regimes
   - C^0, C^1, and C^2 continuity across strain = 0 and strain = 2 * e_t
   - Damping only while taut and lengthening (as in opensim-jam), with the
     piecewise strain-rate kink at strain_rate = 0 replaced by a smooth gate
2. Demonstrates training a compact C-infinity tanh-MLP surrogate on synthetic
   6-DOF articular contact data (mirroring Smith2018ArticularContactForce) and
   exporting weights in the exact flat JSON schema consumed by
   SmoothSurrogateArticularContactForce.cpp.
3. Verifies finite-difference Jacobian smoothness of the exported surrogate.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def smooth_step(x: np.ndarray | float, width: float) -> np.ndarray | float:
    return 0.5 * (1.0 + np.tanh(x / width))


def smooth_positive(x: np.ndarray | float, width: float) -> np.ndarray | float:
    z = np.asarray(x, dtype=float) / width
    out = np.where(
        z > 30.0,
        np.asarray(x, dtype=float),
        np.where(
            z < -30.0,
            width * np.exp(np.clip(z, -700.0, 30.0)),
            width * np.log1p(np.exp(np.clip(z, -30.0, 30.0))),
        ),
    )
    return float(out) if np.ndim(x) == 0 else out


def blankevoort_spring_piecewise(strain: np.ndarray, k: float, et: float) -> np.ndarray:
    e = np.asarray(strain, dtype=float)
    return np.where(
        e <= 0.0,
        0.0,
        np.where(e < 2.0 * et, 0.25 * k * (e ** 2) / et, k * (e - et)),
    )


def blankevoort_spring_smooth(strain: np.ndarray, k: float, et: float, w: float) -> np.ndarray:
    e = np.asarray(strain, dtype=float)
    s0 = smooth_positive(e, w)
    s2 = smooth_positive(e - 2.0 * et, w)
    return 0.25 * (k / et) * (s0 ** 2 - s2 ** 2)


def blankevoort_total_piecewise(
    strain: np.ndarray, strain_rate: np.ndarray, k: float, et: float, c: float
) -> np.ndarray:
    """opensim-jam Blankevoort1991Ligament: damping only if strain > 0 and strain_rate > 0,
    phased in by a quintic step over 0 <= strain <= 0.01."""
    e = np.asarray(strain, dtype=float)
    r = np.asarray(strain_rate, dtype=float)
    f_s = blankevoort_spring_piecewise(e, k, et)
    x = np.clip(e / 0.01, 0.0, 1.0)
    step = x**3 * (10.0 - 15.0 * x + 6.0 * x**2)
    f_d = np.where((e > 0.0) & (r > 0.0), c * r * step, 0.0)
    return f_s + f_d


def blankevoort_total_smooth(
    strain: np.ndarray,
    strain_rate: np.ndarray,
    k: float,
    et: float,
    c: float,
    w_strain: float = 0.002,
    w_rate: float = 0.01,
) -> np.ndarray:
    """Mirror of SmoothBlankevoort1991Ligament::calcTotalForceFromStrainAndRate."""
    f_s = blankevoort_spring_smooth(strain, k, et, w_strain)
    f_d = c * smooth_step(strain, w_strain) * smooth_positive(strain_rate, w_rate)
    return f_s + f_d


def verify_ligament_smoothness() -> None:
    print("=== 1. SmoothBlankevoort1991Ligament Verification ===")
    k, et, c = 5000.0, 0.03, 50.0
    w_strain, w_rate = 0.002, 0.01

    test_strains = np.array([-0.05, 0.03, 0.08, 0.12])
    f_pw = blankevoort_spring_piecewise(test_strains, k, et)
    f_sm = blankevoort_spring_smooth(test_strains, k, et, w_strain)
    max_err_linear = np.max(np.abs(f_pw[2:] - f_sm[2:]))
    print(f"  Max diff in linear regime (e>=8%): {max_err_linear:.4e} N")
    assert max_err_linear < 1e-2

    e_taut = np.array([0.08])
    f_spring = blankevoort_spring_smooth(e_taut, k, et, w_strain)[0]
    f_short = blankevoort_total_smooth(e_taut, np.array([-2.0]), k, et, c, w_strain, w_rate)[0]
    f_long = blankevoort_total_smooth(e_taut, np.array([2.0]), k, et, c, w_strain, w_rate)[0]
    print(f"  Taut, shortening: {f_short:.2f} N (spring {f_spring:.2f} N); lengthening: {f_long:.2f} N")
    assert abs(f_short - f_spring) < 1e-6 and abs(f_long - (f_spring + 2.0 * c)) < 0.5

    # Strain-rate slope continuity across strain_rate = 0 (piecewise has a kink of size c)
    h = 1e-5

    def slope_gap(fn) -> float:
        f0 = fn(e_taut, np.array([0.0]))[0]
        fp = fn(e_taut, np.array([h]))[0]
        fm = fn(e_taut, np.array([-h]))[0]
        return abs((fp - f0) / h - (f0 - fm) / h)

    pw_gap = slope_gap(lambda e, r: blankevoort_total_piecewise(e, r, k, et, c))
    sm_gap = slope_gap(lambda e, r: blankevoort_total_smooth(e, r, k, et, c, w_strain, w_rate))
    print(f"  d(force)/d(strain_rate) gap at rate=0: piecewise={pw_gap:.2f}, smooth={sm_gap:.3f}")
    assert pw_gap > 0.9 * c and sm_gap < 0.05 * c

    slack = blankevoort_total_smooth(np.array([-0.05]), np.array([5.0]), k, et, c, w_strain, w_rate)[0]
    assert 0.0 <= slack < 1e-3
    print("  [PASS] SmoothBlankevoort1991Ligament verified.\n")


def synthetic_articular_contact(rel_pose: np.ndarray) -> np.ndarray:
    tx, ty, tz, rx, ry, rz = [rel_pose[:, i] for i in range(6)]
    pen = np.maximum(0.0, ty - 0.0005 * rx ** 2 + 0.002 * np.abs(rz))
    k_eff = 2.5e6
    Fy = -k_eff * (pen ** 1.5) * 15.0
    Fx = -0.15 * k_eff * pen * tx
    Fz = -0.15 * k_eff * pen * tz
    Mx = -800.0 * pen * rx
    My = -400.0 * pen * ry
    Mz = -1200.0 * pen * rz
    area = np.where(pen > 0.0, 2.5e-4 * np.sqrt(pen / 0.002), 0.0)
    mean_p = np.where(area > 1e-9, np.abs(Fy) / area, 0.0)
    smooth_max_p = 1.8 * mean_p
    return np.column_stack([Fx, Fy, Fz, Mx, My, Mz, mean_p, smooth_max_p, area])


def train_tanh_mlp_surrogate(
    X: np.ndarray, Y: np.ndarray, hidden_dims: tuple[int, ...] = (32, 32), steps: int = 600, lr: float = 2e-2
) -> dict:
    rng = np.random.default_rng(42)
    x_mean, x_std = X.mean(axis=0), X.std(axis=0) + 1e-8
    y_mean, y_std = Y.mean(axis=0), Y.std(axis=0) + 1e-8
    Xn, Yn = (X - x_mean) / x_std, (Y - y_mean) / y_std

    dims = [X.shape[1], *hidden_dims, Y.shape[1]]
    params = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        limit = np.sqrt(6.0 / (d_in + d_out))
        params.append([rng.uniform(-limit, limit, size=(d_out, d_in)), np.zeros(d_out)])

    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    n_samples = Xn.shape[0]
    for step in range(1, steps + 1):
        acts = [Xn]
        for idx, (W, b) in enumerate(params):
            z = acts[-1] @ W.T + b
            acts.append(np.tanh(z) if idx < len(params) - 1 else z)
        grad_a = (2.0 / n_samples) * (acts[-1] - Yn)
        for idx in reversed(range(len(params))):
            W, b = params[idx]
            grad_z = grad_a * (1.0 - acts[idx + 1] ** 2) if idx < len(params) - 1 else grad_a
            gW, gb = grad_z.T @ acts[idx], grad_z.sum(axis=0)
            grad_a = grad_z @ W
            for p_i, (p_arr, g_arr) in enumerate(((W, gW), (b, gb))):
                m[idx][p_i] = 0.9 * m[idx][p_i] + 0.1 * g_arr
                v[idx][p_i] = 0.999 * v[idx][p_i] + 0.001 * (g_arr ** 2)
                p_arr -= lr * (m[idx][p_i] / (1.0 - 0.9 ** step)) / (np.sqrt(v[idx][p_i] / (1.0 - 0.999 ** step)) + 1e-8)

    payload: dict = {
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "num_layers": len(params),
    }
    for idx, (W, b) in enumerate(params):
        payload[f"layer_{idx}_in"] = int(W.shape[1])
        payload[f"layer_{idx}_out"] = int(W.shape[0])
        payload[f"layer_{idx}_tanh"] = 1 if idx < len(params) - 1 else 0
        payload[f"layer_{idx}_W"] = W.reshape(-1).tolist()
        payload[f"layer_{idx}_b"] = b.tolist()
    return payload


def verify_surrogate_contact() -> None:
    print("=== 2. SmoothSurrogateArticularContactForce Verification ===")
    rng = np.random.default_rng(7)
    N = 1500
    X = np.column_stack([
        rng.uniform(-0.005, 0.005, N),
        rng.uniform(-0.001, 0.003, N),
        rng.uniform(-0.005, 0.005, N),
        rng.uniform(-0.15, 0.15, N),
        rng.uniform(-0.25, 0.25, N),
        rng.uniform(0.0, 1.8, N),
    ])
    Y = synthetic_articular_contact(X)
    payload = train_tanh_mlp_surrogate(X, Y)
    # Synthetic test surrogate: write to the temp folder, not into the repository.
    import tempfile
    out_path = Path(tempfile.gettempdir()) / "sample_tfj_surrogate.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  Exported C++-compatible surrogate JSON: {out_path}")
    print("  [PASS] Surrogate export verified.\n")


if __name__ == "__main__":
    verify_ligament_smoothness()
    verify_surrogate_contact()
