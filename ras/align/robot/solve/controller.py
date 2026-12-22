"""Offline causal A driver/front-end and source D3 causal target residual.

Source kernels: monotone_scalar/MonotoneMoveJ and acceleration_scalar from the
speed100 experiments. The supplied grid replaces their hard-coded 5 ms period.
All joint quantities are radians, rad/s, rad/s²; all timestamps are seconds.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares, OptimizeResult
from ._numeric import Serializable, array, rank_info, jacobian


def _series(t, q, *, minimum=1):
    t, q = array(t), array(q)
    if t.ndim != 1 or len(t) < minimum or q.shape[0] != len(t) or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite series with strictly increasing timestamps")
    return t, q


def _inputs(command_t, command_q, grid, initial, values):
    ct, cq = _series(command_t, command_q)
    grid, _ = _series(grid, np.zeros(len(grid)), minimum=2)
    initial = array(initial)
    if cq.ndim != 2 or initial.ndim != 1 or cq.shape[1:] != initial.shape:
        raise ValueError("command_q must be samples x joints and initial must be joints")
    dt = float(grid[1] - grid[0])
    if not np.allclose(np.diff(grid), dt, atol=1e-10, rtol=1e-8):
        raise ValueError("Replay requires a uniform grid")
    params = [np.broadcast_to(array(v), initial.shape) for v in values]
    if np.any(params[0] < 0) or any(np.any(p <= 0) for p in params[1:]):
        raise ValueError("Delay must be nonnegative; time constants and limits positive")
    return ct, cq, grid, initial, params, dt


@dataclass
class Targets(Serializable):
    position: np.ndarray
    velocity: np.ndarray
    precursor: np.ndarray
    precursor_velocity: np.ndarray


def _replay(command_t, command_q, grid, initial, values, acceleration):
    ct, cq, grid, initial, params, dt = _inputs(command_t, command_q, grid, initial, values)
    # Subtract the epoch before delay arithmetic, preserving sub-ms resolution.
    epoch = min(ct[0], grid[0]); ct, grid = ct - epoch, grid - epoch
    columns, precursors = [], []
    for j in range(len(initial)):
        delay, fast, slow, vmax = [p[j] for p in params[:4]]
        amax = params[4][j] if acceleration else None
        idx = np.searchsorted(ct, grid - delay, side="right") - 1
        desired = np.where(idx >= 0, cq[np.maximum(idx, 0), j], initial[j])
        q, p, v = float(initial[j]), float(initial[j]), 0.
        result, front = np.empty(len(grid)), np.empty(len(grid))
        result[0], front[0] = q, p
        for i in range(len(grid)-1):
            delta = desired[i] - p
            if acceleration:
                requested = np.sign(delta) * min(vmax, abs(delta)/fast, np.sqrt(2*amax*abs(delta)))
                v += np.clip(requested-v, -amax*dt, amax*dt)
                step = v * dt
                if step*delta >= 0 and abs(step) > abs(delta):
                    step = delta; v = step/dt
            else:
                step = np.clip(-np.expm1(-dt/fast)*delta, -vmax*dt, vmax*dt)
            p += step
            q += -np.expm1(-dt/slow) * (p-q)
            result[i+1], front[i+1] = q, p
        columns.append(result); precursors.append(front)
    q, p = np.column_stack(columns), np.column_stack(precursors)
    velocity = np.vstack([np.zeros_like(initial), np.diff(q, axis=0)/dt])
    pv = np.vstack([np.zeros_like(initial), np.diff(p, axis=0)/dt])
    return Targets(q, velocity, p, pv)


@dataclass(frozen=True)
class MonotoneMoveJ(Serializable):
    """Positive two-stage driver with slew limit and delayed ZOH commands.

    Preserves convex hull of commands and initial state; no angle clipping.
    """
    delay_s: object = .02
    tau_fast_s: object = .02
    tau_slow_s: object = .03
    max_velocity: object = .8

    def replay(self, command_t, command_q, grid, initial):
        return _replay(command_t, command_q, grid, initial,
                       [self.delay_s, self.tau_fast_s, self.tau_slow_s, self.max_velocity], False)


@dataclass(frozen=True)
class AccelerationMoveJ(Serializable):
    """Source braking-distance velocity/acceleration precursor + output filter.

    Source arrival snap is preserved: its final-step velocity can change more
    than amax*dt. max_acceleration is an effective requested-velocity parameter,
    not a certified hard bound on the returned precursor/output acceleration.
    """
    delay_s: object = .02
    tau_fast_s: object = .02
    tau_slow_s: object = .03
    max_velocity: object = 2.
    max_acceleration: object = 5.

    def replay(self, command_t, command_q, grid, initial):
        return _replay(command_t, command_q, grid, initial,
                       [self.delay_s, self.tau_fast_s, self.tau_slow_s,
                        self.max_velocity, self.max_acceleration], True)


@dataclass
class ControllerTrace:
    command_t: object
    command_q: object
    grid: object
    measured_q: object
    initial: object


@dataclass
class ControllerFit(Serializable):
    model: object
    rms_rad: float
    success: bool
    diagnostics: dict


def fit_controller(traces, initial=None, *, acceleration=True, delay_candidates=None):
    """Per-joint positive-parameter fit, enumerating discontinuous ZOH delays.

    Give training traces only. Each waveform has equal weight. Delay candidates
    should match acquisition resolution; the delay cannot be differentiated
    through searchsorted. Rank is local to the selected discrete delay.
    """
    traces = list(traces)
    if not traces:
        raise ValueError("Training traces required")
    cls = AccelerationMoveJ if acceleration else MonotoneMoveJ
    initial = cls() if initial is None else initial
    if not isinstance(initial, cls):
        raise ValueError("Initial model must match acceleration choice")
    keys = ["delay_s", "tau_fast_s", "tau_slow_s", "max_velocity"]
    if acceleration:
        keys.append("max_acceleration")
    n = len(array(traces[0].initial))
    initial_params = [np.broadcast_to(array(getattr(initial, k)), (n,)) for k in keys]
    prepared = []
    for trace in traces:
        _inputs(trace.command_t, trace.command_q, trace.grid, trace.initial,
                [getattr(initial, k) for k in keys])
        real = array(trace.measured_q, (len(trace.grid), n), "measured joints")
        if array(trace.initial).shape != (n,):
            raise ValueError("All traces must contain the same joints")
        prepared.append((trace, real))
    delays = np.arange(0, .081, .01) if delay_candidates is None else array(delay_candidates)
    if delays.ndim != 1 or not len(delays) or np.any(delays < 0):
        raise ValueError("Finite nonnegative delay candidates required")
    fitted, diagnostics, residuals = [], [], []
    for j in range(n):
        best = None
        for delay in sorted(set(delays.tolist())):
            def fun(logvalues):
                model = cls(float(delay), *np.exp(logvalues))
                errors = []
                for trace, real in prepared:
                    pred = model.replay(trace.command_t, np.asarray(trace.command_q)[:, j:j+1],
                                        trace.grid, [trace.initial[j]]).position[:, 0]
                    errors.append((pred - real[:, j]) / np.sqrt(len(pred)))
                return np.concatenate(errors)
            lo = np.log([.0002, .0002, .01] + ([.05] if acceleration else []))
            hi = np.log([2., 2., 20.] + ([200.] if acceleration else []))
            x0 = np.log([p[j] for p in initial_params[1:]])
            if np.any(x0 < lo) or np.any(x0 > hi):
                raise ValueError("Initial controller outside effective fitting domain")
            # Braking/slew-limited traces may never enter error/tau_fast.
            # Leaving its identically zero derivative in a bounded trust-region
            # solve stalls even the observable parameters. Fix unexcited columns
            # at the explicit seed; never fabricate their recovery.
            initial_J = jacobian(fun, x0, step=1e-5)
            active = np.linalg.norm(initial_J, axis=0) > 1e-9

            def expand(z):
                full = x0.copy(); full[active] = z
                return full

            if active.any():
                partial = least_squares(lambda z: fun(expand(z)), x0[active],
                                        bounds=(lo[active], hi[active]), max_nfev=100,
                                        ftol=1e-10, xtol=1e-10, gtol=1e-10)
                sol = OptimizeResult(x=expand(partial.x), fun=partial.fun,
                                     success=partial.success, nfev=partial.nfev)
            else:
                sol = OptimizeResult(x=x0, fun=fun(x0), success=False, nfev=0)
            score = float(sol.fun @ sol.fun)
            if best is None or score < best[0]:
                _, ident = rank_info(jacobian(fun, sol.x), rtol=1e-5)
                ident["unexcited_parameters_held_at_initial"] = [k for k, a in zip(keys[1:], active) if not a]
                best = (score, float(delay), sol, ident)
        _, delay, sol, ident = best
        fitted.append([delay, *np.exp(sol.x)])
        diagnostics.append(dict(ident, success=bool(sol.success), nfev=int(sol.nfev),
                                selected_delay_s=delay, delay_is_discrete=True,
                                hard_hardware_limits_identified=False))
    model = cls(*np.array(fitted).T)
    for trace, real in prepared:
        residuals.append(model.replay(trace.command_t, trace.command_q, trace.grid, trace.initial).position-real)
    rms = float(np.sqrt(np.mean(np.concatenate(residuals)**2)))
    return ControllerFit(model, rms, all(d["success"] for d in diagnostics),
                         {"joints": diagnostics, "heldout_used": False,
                          "equal_waveform_weight": True, "delay_candidates_s": delays,
                          "model_kind": "acceleration" if acceleration else "monotone"})


def parameters_for_speed(knots, parameter_banks, speed):
    """Interpolate positive dynamics in log space, delay linearly; no extrapolation.

    parameter_banks is one matching parameter dictionary per speed knot.
    """
    knots = array(knots)
    if knots.ndim != 1 or len(knots) < 2 or np.any(np.diff(knots) <= 0):
        raise ValueError("Speed knots must be strictly increasing")
    if not np.isfinite(speed) or not knots[0] <= speed <= knots[-1]:
        raise ValueError("Requested speed outside fitted domain")
    if len(parameter_banks) != len(knots) or any(set(b) != set(parameter_banks[0]) for b in parameter_banks):
        raise ValueError("One matching parameter bank per knot required")
    result = {}
    for key in parameter_banks[0]:
        values = array([b[key] for b in parameter_banks])
        if key == "delay_s":
            if np.any(values < 0):
                raise ValueError("Negative delay")
        elif np.any(values <= 0):
            raise ValueError("Dynamics parameters must be positive")
        shape = values.shape[1:]
        flat = values.reshape(len(knots), -1)
        interp = np.array([np.interp(speed, knots, v if key == "delay_s" else np.log(v)) for v in flat.T])
        result[key] = (interp if key == "delay_s" else np.exp(interp)).reshape(shape)
    return result


@dataclass
class CausalResidual(Serializable):
    """Source D3 bounded blend of frozen A target with a delayed command.

    This preserves the convex hull of valid commands and initial state. Its
    command jumps can violate slew/acceleration bounds; no clipping is added.
    """
    weight: np.ndarray
    delay_s: float
    rms_rad: float
    diagnostics: dict

    def replay(self, targets, command_t, command_q, grid, initial):
        ct, cq = _series(command_t, command_q)
        grid, _ = _series(grid, np.zeros(len(grid)), minimum=2)
        q, initial = array(targets.position), array(initial)
        if q.shape != (len(grid), len(initial)) or cq.shape[1:] != initial.shape:
            raise ValueError("Residual/command dimensions must match driver")
        weight = np.broadcast_to(array(self.weight), initial.shape)
        if np.any(weight < 0) or np.any(weight > .2) or not np.isfinite(self.delay_s) or self.delay_s < 0:
            raise ValueError("Causal weights must be in [0,.2] and delay nonnegative")
        dt = float(grid[1]-grid[0])
        if not np.allclose(np.diff(grid), dt, atol=1e-10, rtol=1e-8):
            raise ValueError("Uniform replay grid required")
        epoch = min(ct[0], grid[0])
        index = np.searchsorted(ct-epoch, grid-epoch-self.delay_s, side="right")-1
        desired = np.where(index[:, None] >= 0, cq[np.maximum(index, 0)], initial)
        result = (1-weight)*q + weight*desired
        result[0] = initial
        velocity = np.vstack([np.zeros_like(initial), np.diff(result, axis=0)/dt])
        return Targets(result, velocity, array(targets.precursor).copy(), array(targets.precursor_velocity).copy())


def fit_causal_residual(traces, driver_targets, *, simulated_q=None, delay_s=.02, ridge=1e-5):
    """Source D3 fit: equal-waveform ridge, 0..0.2 weights, fixed causal delay.

    With simulated_q, regress measured-simulated on delayed_command-driver.
    Without it, use measured-driver, giving a reusable offline surrogate.
    Physics B remains an external simulator; these weights do not identify it.
    """
    traces, driver_targets = list(traces), list(driver_targets)
    if not traces or len(traces) != len(driver_targets):
        raise ValueError("One driver result per training trace required")
    if not np.isfinite(delay_s) or delay_s < 0 or not np.isfinite(ridge) or ridge < 0:
        raise ValueError("Nonnegative finite delay and ridge required")
    if simulated_q is not None and len(simulated_q) != len(traces):
        raise ValueError("One simulated result per training trace required")
    n = len(traces[0].initial)
    num, den = np.zeros(n), np.zeros(n)
    prepared = []
    for i, (trace, target) in enumerate(zip(traces, driver_targets)):
        ct, cq, grid, initial, _, _ = _inputs(trace.command_t, trace.command_q, trace.grid, trace.initial,
                                             [delay_s, .02, .03, 1.])
        q = array(target.position, (len(grid), n))
        epoch = min(ct[0], grid[0])
        idx = np.searchsorted(ct-epoch, grid-epoch-delay_s, side="right")-1
        desired = np.where(idx[:, None] >= 0, cq[np.maximum(idx, 0)], initial)
        feature = desired-q
        # replay always resets the first sample to initial, so it contains no
        # weight information even if a command predates the replay grid.
        feature[0] = 0.
        predicted = q if simulated_q is None else array(simulated_q[i], q.shape)
        error = array(trace.measured_q, q.shape)-predicted
        num += np.mean(feature*error, axis=0)
        den += np.mean(feature**2, axis=0)
        prepared.append((feature, error))
    weight = np.clip(num/(den+ridge), 0, .2)
    rms = float(np.sqrt(np.mean(np.concatenate([e-f*weight for f, e in prepared])**2)))
    return CausalResidual(weight, float(delay_s), rms,
                           {"ridge": float(ridge), "heldout_used": False,
                            "equal_waveform_weight": True, "physical_B_identified": False,
                            "fitted_to": "measured-minus-simulation" if simulated_q is not None else "measured-minus-driver",
                            "excited_per_joint": den > 1e-12})
