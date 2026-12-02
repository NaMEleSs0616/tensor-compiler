"""Fit a manufactured, forced, steady 2D scalar Burgers equation."""
import argparse
from math import sqrt
from random import Random
from time import perf_counter

from tensor_compiler import Tensor, grad, metal_available
from tensor_compiler.nn import AdamW, Linear, MSELoss


VISCOSITY = 0.05


def coordinates(n):
    # Sample midpoints on the open unit square.
    grid = [(x+.5)/n for x in range(n)]
    return tuple(Tensor(data, shape=(n*n, 1), requires_grad=True)
                 for data in ([x for x in grid for _ in grid], grid*n))


def train(steps, grid, width, backend):
    x, y = coordinates(grid)
    xd, yd = x.detach(), y.detach()
    px, py = xd*(1-xd), yd*(1-yd)
    exact = px*py
    # u_exact = x(1-x)y(1-y). The forcing is its Burgers residual.
    forcing = (exact*((1-2*xd)*py + px*(1-2*yd)) + 2*VISCOSITY*(px+py)).detach()
    rng = Random(447)
    ax, ay = Linear(1, width, rng=rng), Linear(1, width, rng=rng, bias=False)
    readout = Linear(width, 1, rng=rng)
    optimizer = AdamW(lr=0.035, weight_decay=0)
    loss_fn = MSELoss()
    initial = None
    for step in range(steps):
        start = perf_counter()
        params = (*ax.parameters(), *ay.parameters(), *readout.parameters())
        u = x*(1-x)*y*(1-y)*readout((ax(x) + ay(y)).tanh())
        ux, uy = grad(u.sum(), (x, y))
        uxx = grad(ux.sum(), x)
        uyy = grad(uy.sum(), y)
        residual = u*(ux+uy) - VISCOSITY*(uxx+uyy) - forcing
        loss = residual.square().mean()
        error = loss_fn(u, exact)
        updated, result = optimizer.step(params, grad(loss, params), backend=backend, observe=(loss, error))
        ax.weight, ax.bias, ay.weight, readout.weight, readout.bias = updated
        residual_mse, field_mse = (float(v[0]) for v in result.values[-2:])
        initial = residual_mse if initial is None else initial
        if step == 0 or (step+1) % 10 == 0 or step+1 == steps:
            print(f"{backend} step={step+1:03d} residual_mse={residual_mse:.6g} "
                  f"field_rmse={sqrt(field_mse):.6g} "
                  f"step_ms={1000*(perf_counter()-start):.2f} "
                  f"arena_KiB={result.stats.arena_bytes/1024:.2f} "
                  f"launches={result.stats.launches}", flush=True)
    if steps >= 10 and not residual_mse < initial:
        raise RuntimeError("training did not reduce the residual")
    return residual_mse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--grid", type=int, default=6)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--backend", choices=("cpu", "metal"))
    args = parser.parse_args()
    if min(args.steps, args.grid, args.width) < 1:
        parser.error("steps, grid, and width must be positive")
    train(args.steps, args.grid, args.width, args.backend or ("metal" if metal_available() else "cpu"))


if __name__ == "__main__":
    main()
