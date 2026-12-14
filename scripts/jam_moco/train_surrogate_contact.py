#!/usr/bin/env python3
"""
Train a C-infinity smooth tanh-MLP surrogate from Smith2018ArticularContactForce
datasets and export weights to the flat JSON schema consumed by
`SmoothSurrogateArticularContactForce.cpp`.

Features:
  - Accepts one or more `.npz` datasets (for initial training + active retraining).
  - Uses PyTorch (AdamW + CosineAnnealingLR + optional L-BFGS polish) when
    available, and automatically falls back to a vectorized mini-batch NumPy
    Adam trainer (zero extra dependencies inside the Apptainer container).
  - Reports held-out validation RMSE, NRMSE, and R^2 for all 9 output channels.
  - Verifies C^1/C^2 finite-difference Jacobian smoothness of the exported JSON.

Example:
  python3 scripts/jam_moco/train_surrogate_contact.py \\
      --datasets tfj_samples.npz \\
      --hidden-dims 48 48 \\
      --epochs 1500 \\
      --output tfj_surrogate.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

CHANNEL_NAMES = [
    "Fx (N)",
    "Fy (N)",
    "Fz (N)",
    "Mx (N*m)",
    "My (N*m)",
    "Mz (N*m)",
    "mean_pressure (Pa)",
    "smooth_max_pressure (Pa)",
    "contact_area (m^2)",
]

K_MAX_LAYER_WIDTH = 128


def eval_surrogate_json(payload: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Exact NumPy mirror of SmoothSurrogateArticularContactForce::evaluateSurrogatePose."""
    x_mean = np.asarray(payload["x_mean"], dtype=np.float64)
    x_std = np.asarray(payload["x_std"], dtype=np.float64)
    y_mean = np.asarray(payload["y_mean"], dtype=np.float64)
    y_std = np.asarray(payload["y_std"], dtype=np.float64)

    a = (X - x_mean) / x_std
    num_layers = int(payload["num_layers"])
    for l in range(num_layers):
        d_in = int(payload[f"layer_{l}_in"])
        d_out = int(payload[f"layer_{l}_out"])
        use_tanh = int(payload[f"layer_{l}_tanh"]) != 0
        W = np.asarray(payload[f"layer_{l}_W"], dtype=np.float64).reshape(d_out, d_in)
        b = np.asarray(payload[f"layer_{l}_b"], dtype=np.float64)
        a = a @ W.T + b
        if use_tanh:
            a = np.tanh(a)

    return a * y_std + y_mean


def _build_payload(
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    layers: list[tuple[np.ndarray, np.ndarray, bool]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "x_mean": x_mean.astype(float).tolist(),
        "x_std": x_std.astype(float).tolist(),
        "y_mean": y_mean.astype(float).tolist(),
        "y_std": y_std.astype(float).tolist(),
        "num_layers": len(layers),
    }
    for idx, (W, b, use_tanh) in enumerate(layers):
        payload[f"layer_{idx}_in"] = int(W.shape[1])
        payload[f"layer_{idx}_out"] = int(W.shape[0])
        payload[f"layer_{idx}_tanh"] = 1 if use_tanh else 0
        payload[f"layer_{idx}_W"] = W.astype(float).reshape(-1).tolist()
        payload[f"layer_{idx}_b"] = b.astype(float).tolist()
    return payload


def _train_numpy(
    Xn_train: np.ndarray,
    Yn_train: np.ndarray,
    Xn_val: np.ndarray,
    Yn_val: np.ndarray,
    hidden_dims: tuple[int, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    rng = np.random.default_rng(seed)
    dims = [Xn_train.shape[1], *hidden_dims, Yn_train.shape[1]]
    params: list[list[np.ndarray]] = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        limit = np.sqrt(6.0 / (d_in + d_out))
        W = rng.uniform(-limit, limit, size=(d_out, d_in)).astype(np.float64)
        b = np.zeros(d_out, dtype=np.float64)
        params.append([W, b])

    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]

    n_train = Xn_train.shape[0]
    bs = min(batch_size, n_train)
    best_val = np.inf
    best_params = [[W.copy(), b.copy()] for W, b in params]
    step = 0

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        lr_cur = lr * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(1, epochs)))
        lr_cur = max(lr_cur, lr * 1e-2)

        for start in range(0, n_train, bs):
            idx_b = perm[start : start + bs]
            xb = Xn_train[idx_b]
            yb = Yn_train[idx_b]
            nb = xb.shape[0]
            step += 1

            acts = [xb]
            for l_i, (W, b) in enumerate(params):
                z = acts[-1] @ W.T + b
                acts.append(np.tanh(z) if l_i < len(params) - 1 else z)

            grad_a = (2.0 / (nb * Yn_train.shape[1])) * (acts[-1] - yb)
            for l_i in reversed(range(len(params))):
                W, b = params[l_i]
                grad_z = (
                    grad_a * (1.0 - acts[l_i + 1] ** 2)
                    if l_i < len(params) - 1
                    else grad_a
                )
                gW = grad_z.T @ acts[l_i] + weight_decay * W
                gb = grad_z.sum(axis=0)
                grad_a = grad_z @ W

                for p_i, (p_arr, g_arr) in enumerate(((W, gW), (b, gb))):
                    m[l_i][p_i] = 0.9 * m[l_i][p_i] + 0.1 * g_arr
                    v[l_i][p_i] = 0.999 * v[l_i][p_i] + 0.001 * (g_arr ** 2)
                    m_hat = m[l_i][p_i] / (1.0 - 0.9 ** step)
                    v_hat = v[l_i][p_i] / (1.0 - 0.999 ** step)
                    p_arr -= lr_cur * m_hat / (np.sqrt(v_hat) + 1e-8)

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            a_val = Xn_val
            for l_i, (W, b) in enumerate(params):
                a_val = a_val @ W.T + b
                if l_i < len(params) - 1:
                    a_val = np.tanh(a_val)
            val_loss = float(np.mean((a_val - Yn_val) ** 2))
            if val_loss < best_val:
                best_val = val_loss
                best_params = [[W.copy(), b.copy()] for W, b in params]
            print(f"  [NumPy] Epoch {epoch:4d}/{epochs} | val_mse={val_loss:.6e}")

    return [
        (W, b, idx < len(best_params) - 1)
        for idx, (W, b) in enumerate(best_params)
    ]


def _train_torch(
    Xn_train: np.ndarray,
    Yn_train: np.ndarray,
    Xn_val: np.ndarray,
    Yn_val: np.ndarray,
    hidden_dims: tuple[int, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    lbfgs_steps: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dims = [Xn_train.shape[1], *hidden_dims, Yn_train.shape[1]]
    modules: list[nn.Module] = []
    linear_layers: list[nn.Linear] = []
    for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        lin = nn.Linear(d_in, d_out, dtype=torch.float64)
        nn.init.xavier_uniform_(lin.weight)
        nn.init.zeros_(lin.bias)
        linear_layers.append(lin)
        modules.append(lin)
        if idx < len(dims) - 2:
            modules.append(nn.Tanh())

    net = nn.Sequential(*modules).to(device)
    xt = torch.from_numpy(Xn_train).to(device)
    yt = torch.from_numpy(Yn_train).to(device)
    xv = torch.from_numpy(Xn_val).to(device)
    yv = torch.from_numpy(Yn_val).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 1e-2)
    loss_fn = nn.MSELoss()

    n_train = xt.shape[0]
    bs = min(batch_size, n_train)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, bs):
            idx_b = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            pred = net(xt[idx_b])
            loss = loss_fn(pred, yt[idx_b])
            loss.backward()
            opt.step()
        sched.step()

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            with torch.no_grad():
                val_loss = float(loss_fn(net(xv), yv).item())
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"  [PyTorch/{device.type}] Epoch {epoch:4d}/{epochs} | val_mse={val_loss:.6e}")

    net.load_state_dict(best_state)

    if lbfgs_steps > 0:
        print(f"  Running L-BFGS polish ({lbfgs_steps} steps)...")
        lbfgs = torch.optim.LBFGS(
            net.parameters(), max_iter=lbfgs_steps, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss = loss_fn(net(xt), yt)
            loss.backward()
            return loss

        lbfgs.step(closure)
        with torch.no_grad():
            val_loss = float(loss_fn(net(xv), yv).item())
        print(f"  [PyTorch/L-BFGS] val_mse={val_loss:.6e}")
        if val_loss < best_val:
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)

    layers: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for idx, lin in enumerate(linear_layers):
        W = lin.weight.detach().cpu().numpy().astype(np.float64)
        b = lin.bias.detach().cpu().numpy().astype(np.float64)
        layers.append((W, b, idx < len(linear_layers) - 1))
    return layers


def _print_metrics(Y_pred: np.ndarray, Y_true: np.ndarray) -> None:
    """Per-channel RMSE, NRMSE (% of the channel's range in Y_true) and R^2."""
    print(f"  {'Channel':<26s} {'RMSE':>12s} {'NRMSE (%)':>10s} {'R^2':>8s}")
    for c_i, name in enumerate(CHANNEL_NAMES):
        err = Y_pred[:, c_i] - Y_true[:, c_i]
        rmse = float(np.sqrt(np.mean(err ** 2)))
        span = float(np.ptp(Y_true[:, c_i])) + 1e-12
        nrmse_pct = 100.0 * rmse / span
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((Y_true[:, c_i] - Y_true[:, c_i].mean()) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        print(f"  {name:<26s} {rmse:12.4g} {nrmse_pct:10.2f} {r2:8.4f}")


def _verify_jacobian_smoothness(payload: dict[str, Any], X_probe: np.ndarray) -> float:
    """Check forward vs backward finite-difference Jacobian agreement."""
    h = 1e-6
    n_probe = min(16, len(X_probe))
    max_rel_gap = 0.0
    for i in range(n_probe):
        x0 = X_probe[i : i + 1]
        y0 = eval_surrogate_json(payload, x0)[0]
        for d in range(6):
            dx = np.zeros_like(x0)
            dx[0, d] = h
            yp = eval_surrogate_json(payload, x0 + dx)[0]
            ym = eval_surrogate_json(payload, x0 - dx)[0]
            dfwd = (yp - y0) / h
            dbwd = (y0 - ym) / h
            rel = np.max(np.abs(dfwd - dbwd) / (np.abs(dfwd) + 1e-6))
            max_rel_gap = max(max_rel_gap, float(rel))
    return max_rel_gap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and export a C-infinity tanh-MLP articular contact surrogate."
    )
    parser.add_argument(
        "--datasets",
        required=True,
        nargs="+",
        type=Path,
        help="One or more .npz datasets produced by sample_articular_contact.py.",
    )
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[48, 48],
        help="Hidden layer widths (each <= 128 to fit kMaxLayerWidth in C++).",
    )
    parser.add_argument("--epochs", type=int, default=1200, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=5e-3, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="L2 weight decay.")
    parser.add_argument(
        "--lbfgs-steps",
        type=int,
        default=100,
        help="Optional L-BFGS polish steps (PyTorch backend only; 0 to disable).",
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.15, help="Validation split fraction."
    )
    parser.add_argument(
        "--max-force",
        type=float,
        default=25000.0,
        help="Filter out unphysiological outlier poses with |F| > max-force (N).",
    )
    parser.add_argument(
        "--report-force-band",
        type=float,
        nargs=2,
        default=[0.0, 6000.0],
        metavar=("LO", "HI"),
        help="Also report held-out metrics for samples with LO <= |F| <= HI N (default 0 6000).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "torch", "numpy"],
        default="auto",
        help="Training backend (auto prefers PyTorch if installed, else NumPy).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output", required=True, type=Path, help="Output surrogate JSON file."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(w <= 0 or w > K_MAX_LAYER_WIDTH for w in args.hidden_dims):
        raise ValueError(f"All hidden_dims must be in [1, {K_MAX_LAYER_WIDTH}].")

    X_list, Y_list = [], []
    for ds_path in args.datasets:
        data = np.load(ds_path)
        X_list.append(np.asarray(data["X"], dtype=np.float64))
        Y_list.append(np.asarray(data["Y"], dtype=np.float64))

    X = np.vstack(X_list)
    Y = np.vstack(Y_list)

    # Filter NaNs and unphysiological force outliers
    finite_mask = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Y), axis=1)
    f_mag = np.linalg.norm(Y[:, 0:3], axis=1)
    keep = finite_mask & (f_mag <= args.max_force)
    if int((~keep).sum()) > 0:
        print(f"Filtered {int((~keep).sum())} non-finite / |F|>{args.max_force:.0f} N outliers.")
    X, Y = X[keep], Y[keep]

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(X))
    n_val = max(1, int(round(len(X) * args.val_fraction)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]

    x_mean = X_tr.mean(axis=0)
    x_std = np.maximum(X_tr.std(axis=0), 1e-6)
    y_mean = Y_tr.mean(axis=0)
    y_std = np.maximum(Y_tr.std(axis=0), 1e-6)

    Xn_tr = (X_tr - x_mean) / x_std
    Yn_tr = (Y_tr - y_mean) / y_std
    Xn_val = (X_val - x_mean) / x_std
    Yn_val = (Y_val - y_mean) / y_std

    use_torch = False
    if args.backend == "torch":
        use_torch = True
    elif args.backend == "auto":
        try:
            import torch  # noqa: F401
            use_torch = True
        except ImportError:
            use_torch = False

    print(
        f"Training tanh-MLP {list(args.hidden_dims)} on {len(X_tr)} train / "
        f"{len(X_val)} val samples (backend={'torch' if use_torch else 'numpy'})..."
    )

    if use_torch:
        layers = _train_torch(
            Xn_tr, Yn_tr, Xn_val, Yn_val,
            tuple(args.hidden_dims), args.epochs, args.batch_size,
            args.lr, args.weight_decay, args.lbfgs_steps, args.seed,
        )
    else:
        layers = _train_numpy(
            Xn_tr, Yn_tr, Xn_val, Yn_val,
            tuple(args.hidden_dims), args.epochs, args.batch_size,
            args.lr, args.weight_decay, args.seed,
        )

    payload = _build_payload(x_mean, x_std, y_mean, y_std, layers)

    # Validation report
    Y_pred = eval_surrogate_json(payload, X_val)
    print("\nHeld-Out Validation Metrics:")
    _print_metrics(Y_pred, Y_val)

    band_lo, band_hi = args.report_force_band
    f_val = np.linalg.norm(Y_val[:, 0:3], axis=1)
    in_band = (f_val >= band_lo) & (f_val <= band_hi)
    print(
        f"\nHeld-Out Metrics for {band_lo:g} <= |F| <= {band_hi:g} N "
        f"({int(in_band.sum())}/{len(f_val)} val samples):"
    )
    if int(in_band.sum()) >= 10:
        _print_metrics(Y_pred[in_band], Y_val[in_band])
        f_err = np.linalg.norm(Y_pred[in_band, 0:3] - Y_val[in_band, 0:3], axis=1)
        contact_band = in_band & (f_val >= 500.0)
        if int(contact_band.sum()) > 0:
            rel = np.linalg.norm(Y_pred[contact_band, 0:3] - Y_val[contact_band, 0:3], axis=1) / f_val[contact_band]
            print(
                f"  |F error|: median={np.median(f_err):.1f} N, p95={np.percentile(f_err, 95):.1f} N; "
                f"relative (|F| >= 500 N): median={100 * np.median(rel):.1f}%, "
                f"p95={100 * np.percentile(rel, 95):.1f}%"
            )
    else:
        print("  Too few samples in band to report.")

    max_rel_gap = _verify_jacobian_smoothness(payload, X_val)
    print(f"\nFinite-difference Jacobian smoothness check: max rel gap = {max_rel_gap:.3e}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported surrogate JSON to {args.output}")


if __name__ == "__main__":
    main()
