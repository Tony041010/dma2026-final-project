"""M0/M1 and the distinct fixed-source endpoint-reinterpolation family."""
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol, Callable
import numpy as np
from .accounting import Cost
from .constraints import Affine, Array


class Velocity(Protocol):
    def velocity(self, x: Array, t: float) -> Array: ...


@dataclass
class SampleResult:
    samples: Array
    cost: Cost
    trace: dict[str, Array]


def validate(source: Array, steps: int, batch: int) -> None:
    if source.ndim != 2 or len(source) == 0 or source.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('source must be a nonempty floating (n,d) array')
    if steps < 1 or batch < 1:
        raise ValueError('steps and batch must be positive')


def evaluate(oracle: Velocity, x: Array, t: float, batch: int, cost: Cost) -> Array:
    out = np.empty_like(x)
    for start in range(0, len(x), batch):
        part = x[start:start+batch]
        if getattr(oracle,'evaluation_kind','oracle') == 'learned':
            cost.model_calls += 1
            cost.model_examples += len(part)
        else:
            cost.oracle_calls += 1
            cost.oracle_examples += len(part)
            cost.oracle_linear_solves += 1  # selected Gaussian oracle: one solve/call
        try:
            with np.errstate(all='ignore'):
                out[start:start+batch] = oracle.velocity(part, t)
        except np.linalg.LinAlgError:
            cost.failed_solves += 1
            out[start:start+batch] = np.nan
    return out


def project(c: Affine, x: Array, batch: int, cost: Cost) -> Array:
    out = np.empty_like(x)
    for start in range(0, len(x), batch):
        part = x[start:start+batch]
        cost.projection_calls += 1
        cost.projection_examples += len(part)
        cost.projection_linear_solves += 1
        try:
            with np.errstate(all='ignore'):
                out[start:start+batch] = c.project(part)
        except np.linalg.LinAlgError:
            cost.failed_solves += 1
            out[start:start+batch] = np.nan
    return out


class Trace:
    """First indices, never selected by success. No extra oracle queries."""
    def __init__(self, source: Array, constraint: Affine | None, count: int):
        self.indices = np.arange(min(count, len(source)))
        self.constraint = constraint
        self.rows: list[dict] = []
        self.initial = source[self.indices].copy()

    def add(self, t: float, x: Array, d: Array | None = None, z: Array | None = None, query_time: float | None = None) -> None:
        row = {'time': t, 'query_time': query_time if query_time is not None else t, 'state': x[self.indices].copy(),
               'nonfinite': int((~np.isfinite(x).all(axis=1)).sum())}
        for name, values in [('raw_endpoint', d), ('corrected_endpoint', z)]:
            if values is not None:
                row[name] = values[self.indices].copy()
        if self.constraint is not None:
            for name, values in [('state', x), ('raw_endpoint', d), ('corrected_endpoint', z)]:
                if values is not None:
                    finite = np.isfinite(values).all(axis=1)
                    residual = np.linalg.norm(self.constraint.residual(values[finite]), axis=1)
                    row[name+'_residual_mean'] = float(residual.mean()) if len(residual) else np.nan
                    row[name+'_evaluable'] = int(finite.sum())
        self.rows.append(row)

    def arrays(self) -> dict[str, Array]:
        return {'indices': self.indices, 'initial': self.initial,
                **{key: np.asarray([r[key] for r in self.rows]) for key in self.rows[0]}}


def ode(oracle: Velocity, source: Array, steps: int, batch: int,
        constraint: Affine | None = None, trace_count: int = 8) -> SampleResult:
    """M0: genuine explicit Euler integration on [0,1]."""
    validate(source, steps, batch)
    cost = Cost(steps=steps)
    start = perf_counter()
    x = source.copy()
    trace = Trace(source, constraint, trace_count)
    for i in range(steps):
        t, s = i/steps, (i+1)/steps
        x = x + (s-t)*evaluate(oracle, x, t, batch, cost)
        trace.add(s, x, query_time=t)
    cost.wall_seconds = perf_counter()-start
    return SampleResult(x, cost, trace.arrays())


def terminal(raw: Array, constraint: Affine, batch: int) -> SampleResult:
    """M1 incremental cost; preceding M0 work is shared, not repeated."""
    if batch < 1:
        raise ValueError('batch must be positive')
    cost = Cost()
    start = perf_counter()
    x = project(constraint, raw, batch, cost)
    cost.wall_seconds = perf_counter()-start
    return SampleResult(x, cost, {})


def reinterpolate(oracle: Velocity, source: Array, steps: int, batch: int,
                  constraint: Affine | None, trace_count: int = 8, *,
                  families: tuple[Affine, ...] | None = None, sweeps: int = 1,
                  correction: Callable[[Array, int, Cost], Array] | None = None) -> SampleResult:
    """M3-base if constrained, identity if None; M5 with finite families. Not Euler."""
    validate(source, steps, batch)
    if families is not None and correction is not None:
        raise ValueError('choose families or correction')
    if families is not None and (not families or constraint is None or type(sweeps) is not int or sweeps < 1):
        raise ValueError("split correction requires families, constraint and positive integer sweeps")
    cost = Cost(steps=steps)
    start = perf_counter()
    x = source.copy()
    trace = Trace(source, constraint, trace_count)
    for i in range(steps):
        t, s = i/steps, (i+1)/steps
        d = x + (1-t)*evaluate(oracle, x, t, batch, cost)
        if correction is not None:
            z = correction(d,batch,cost)
        elif families is None:
            z = project(constraint, d, batch, cost) if constraint is not None else d
        else:
            z = split_project(d, families, sweeps, batch, cost)
        x = (1-s)*source + s*z
        trace.add(s, x, d, z, query_time=t)
    cost.wall_seconds = perf_counter()-start
    return SampleResult(x, cost, trace.arrays())


def split_project(x: Array, families: tuple[Affine, ...], sweeps: int, batch: int, cost: Cost) -> Array:
    """Fresh finite Euclidean sweeps; no persistent state or terminal joint solve.

    sweeps counts population sweeps; projection_calls counts batched family solves.
    """
    if not families or type(sweeps) is not int or sweeps < 1 or batch < 1:
        raise ValueError('require families and positive sweeps/batch')
    z = x.copy()
    for _ in range(sweeps):
        for family in families:
            z = project(family, z, batch, cost)
            cost.family_projection_calls += (len(x)+batch-1)//batch
            cost.family_projection_examples += len(x)
        cost.sweeps += 1
        cost.sweep_examples += len(x)
    return z
