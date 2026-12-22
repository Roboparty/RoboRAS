#!/usr/bin/env python3
"""Stage 3A: Closed-loop Same-Action dynamics simulation & tracking analysis (ZERO q_real(t>0) leakage)."""
import argparse
import json
from pathlib import Path

import numpy as np


class StreamingAccelMoveJ:
    """Exact 5 ms streaming A-layer kernel from RoboRAS aligned_control.py."""

    def __init__(self, parameters, initial):
        self.delay, self.fast, self.slow, self.vmax = [
            np.broadcast_to(np.asarray(parameters[k], float), (6,)).copy()
            for k in ('delay_s', 'tau_fast_s', 'tau_slow_s', 'max_velocity')
        ]
        self.amax = np.broadcast_to(np.asarray(parameters['max_acceleration'], float), (6,)).copy()
        self.position = np.asarray(initial, float).copy()
        self.precursor = self.position.copy()
        self.initial = self.position.copy()
        self.velocity = np.zeros(6)
        self.precursor_velocity = np.zeros(6)
        self.commands = []
        self.times = []
        self.tick = 0

    def command(self, target):
        self.times.append(self.tick * 0.005)
        self.commands.append(np.asarray(target, float).copy())

    def advance(self):
        indices = np.searchsorted(self.times, self.tick * 0.005 - self.delay, side='right') - 1
        desired = np.array([self.commands[i][j] if i >= 0 else self.initial[j] for j, i in enumerate(indices)])
        for j in range(6):
            delta = desired[j] - self.precursor[j]
            requested = np.sign(delta) * min(
                self.vmax[j], abs(delta) / self.fast[j], np.sqrt(2.0 * self.amax[j] * abs(delta))
            )
            self.precursor_velocity[j] += min(
                max(requested - self.precursor_velocity[j], -self.amax[j] * 0.005), self.amax[j] * 0.005
            )
            step = self.precursor_velocity[j] * 0.005
            if step * delta >= 0 and abs(step) > abs(delta):
                step = delta
                self.precursor_velocity[j] = step / 0.005
            self.precursor[j] += step
        previous = self.position.copy()
        self.position += -np.expm1(-0.005 / self.slow) * (self.precursor - self.position)
        self.velocity = (self.position - previous) / 0.005
        self.tick += 1
        return self.position.copy()


class GripperSimC:
    """Exact 5 ms Selected-C gripper dynamic filter from real_gripper.py."""

    def __init__(self, dynamic_params, initial_mm):
        self.dynamic = dynamic_params
        self.feedback_mm = float(initial_mm)
        self.target_mm = float(initial_mm)
        self.history = [(0.0, self.target_mm)]
        self.time_s = 0.0

    def command(self, opening_m):
        self.target_mm = float(np.clip(float(opening_m) * 1000.0, 0.0, 70.0))
        self.history.append((self.time_s, self.target_mm))

    def advance(self, dt=0.005):
        t = self.time_s - float(self.dynamic['delay_s'])
        idx = np.searchsorted([r[0] for r in self.history], t, side='right') - 1
        cmd = self.history[max(idx, 0)][1]
        desired = float(np.clip(self.dynamic['gain'] * cmd + self.dynamic['bias_mm'], 0.0, 70.0))
        self.feedback_mm += -np.expm1(-dt / float(self.dynamic['tau_s'])) * (desired - self.feedback_mm)
        self.time_s += dt
        return self.feedback_mm


def _first_existing(candidates):
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f'None of expected package files exist: {[str(p) for p in candidates]}')


def _load_package_dynamics(pkg_dir: Path):
    """Load A/B/C dynamics from open-source `scene/` package layout (or legacy `intact_profile/`)."""
    ctrl = {}
    for s in ('left', 'right'):
        cp = _first_existing([
            pkg_dir / f'scene/calibration/{s}_100.json',
            pkg_dir / f'calibration/{s}_100.json',
            pkg_dir / f'intact_profile/{s}_100.json',
        ])
        doc = json.loads(cp.read_text(encoding='utf-8'))
        ctrl[s] = doc.get('parameters') or doc['solver_result']['parameters']

    gp = _first_existing([
        pkg_dir / 'scene/calibration/gripper.json',
        pkg_dir / 'calibration/gripper.json',
        pkg_dir / 'intact_profile/selected-C.json',
    ])
    sc = json.loads(gp.read_text(encoding='utf-8'))

    b_defaults = dict(stiffness=1000.0, damping=200.0, armature=0.01, velocity_limit_rad_s=3.0, max_force=100.0)
    control_json = next(
        (p for p in (pkg_dir / 'scene/control.json', pkg_dir / 'control.json') if p.is_file()),
        None,
    )
    if control_json is not None:
        ctrl_doc = json.loads(control_json.read_text(encoding='utf-8'))
        b_cfg = {**b_defaults, **(ctrl_doc.get('B') or {})}
    else:
        prof_path = pkg_dir / 'intact_profile/profile.json'
        prof = json.loads(prof_path.read_text(encoding='utf-8')) if prof_path.is_file() else {}
        b_src = prof.get('b_control') or {}
        b_cfg = {
            **b_defaults,
            **b_src,
            'velocity_limit_rad_s': prof.get('b_velocity_limit_rad_s', b_defaults['velocity_limit_rad_s']),
        }
    return ctrl, sc, b_cfg


def run_closed_loop_sim(t_grid, cmd_events_L, cmd_events_R, grip_events_L, grip_events_R, q0_L, q0_R, g0_L_mm, g0_R_mm, pkg_dir):
    """Strictly consumes ONLY commands + t=0 initial states (ZERO q_real(t>0) access!)."""
    pkg_dir = Path(pkg_dir)
    ctrl, sc, b_cfg = _load_package_dynamics(pkg_dir)

    arm_A = {'left': StreamingAccelMoveJ(ctrl['left'], q0_L), 'right': StreamingAccelMoveJ(ctrl['right'], q0_R)}
    grip_C = {
        'left': GripperSimC(sc['arms']['left']['dynamics_source']['shared_dynamic'], g0_L_mm),
        'right': GripperSimC(sc['arms']['right']['dynamics_source']['shared_dynamic'], g0_R_mm),
    }

    # B-layer PD parameters from calibrated Robot Package
    kp = float(b_cfg['stiffness'])
    kd = float(b_cfg['damping'])
    armature = float(b_cfg['armature'])
    vmax_b = float(b_cfg['velocity_limit_rad_s'])
    effort_lim = float(b_cfg['max_force'])

    q_B = {'left': np.asarray(q0_L, float).copy(), 'right': np.asarray(q0_R, float).copy()}
    dq_B = {'left': np.zeros(6), 'right': np.zeros(6)}

    n = len(t_grid)
    out = {
        'q_A_left': np.zeros((n, 6)),
        'q_A_right': np.zeros((n, 6)),
        'q_AB_left': np.zeros((n, 6)),
        'q_AB_right': np.zeros((n, 6)),
        'g_C_left_mm': np.zeros(n),
        'g_C_right_mm': np.zeros(n),
    }

    i_L = i_R = ig_L = ig_R = 0
    dt = 0.005
    for k, tk in enumerate(t_grid):
        while i_L < len(cmd_events_L) and cmd_events_L[i_L][0] <= tk + 1e-9:
            arm_A['left'].command(cmd_events_L[i_L][1])
            i_L += 1
        while i_R < len(cmd_events_R) and cmd_events_R[i_R][0] <= tk + 1e-9:
            arm_A['right'].command(cmd_events_R[i_R][1])
            i_R += 1
        while ig_L < len(grip_events_L) and grip_events_L[ig_L][0] <= tk + 1e-9:
            grip_C['left'].command(grip_events_L[ig_L][1])
            ig_L += 1
        while ig_R < len(grip_events_R) and grip_events_R[ig_R][0] <= tk + 1e-9:
            grip_C['right'].command(grip_events_R[ig_R][1])
            ig_R += 1

        out['q_A_left'][k] = arm_A['left'].position
        out['q_A_right'][k] = arm_A['right'].position
        out['q_AB_left'][k] = q_B['left']
        out['q_AB_right'][k] = q_B['right']
        out['g_C_left_mm'][k] = grip_C['left'].feedback_mm
        out['g_C_right_mm'][k] = grip_C['right'].feedback_mm

        qA_L_next = arm_A['left'].advance()
        dqA_L_next = arm_A['left'].velocity.copy()
        qA_R_next = arm_A['right'].advance()
        dqA_R_next = arm_A['right'].velocity.copy()
        grip_C['left'].advance(dt)
        grip_C['right'].advance(dt)

        # Semi-implicit backward Euler for B-layer PD with targetPosition=q_A, targetVelocity=dq_A
        denom = armature + dt * kd + (dt**2) * kp
        for side, qA_target, dqA_target in (('left', qA_L_next, dqA_L_next), ('right', qA_R_next, dqA_R_next)):
            dq_next = (armature * dq_B[side] + dt * (kp * (qA_target - q_B[side]) + kd * dqA_target)) / denom
            tau = kp * (qA_target - q_B[side]) + kd * (dqA_target - dq_next)
            tau_clip = np.clip(tau, -effort_lim, effort_lim)
            if np.any(tau_clip != tau):
                dq_next = dq_B[side] + dt * tau_clip / armature
            dq_next = np.clip(dq_next, -vmax_b, vmax_b)
            q_B[side] = q_B[side] + dt * dq_next
            dq_B[side] = dq_next

    return out


def est_lag_ms(t_grid, ref, sig, max_lag_steps=80):
    """Positive lag_ms means `sig` occurs EARLIER/AHEAD of `ref`, or `sig(t - lag) ~= ref(t)`."""
    r = ref - np.mean(ref)
    s = sig - np.mean(sig)
    best_lag, best_err = 0, float('inf')
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        if lag >= 0:
            a, b = r[lag:], s[: len(s) - lag]
        else:
            a, b = r[: len(r) + lag], s[-lag:]
        err = float(np.mean((a - b) ** 2))
        if err < best_err:
            best_err = err
            best_lag = lag
    return best_lag * 5.0


def main():
    parser = argparse.ArgumentParser(description='Zero-leakage closed-loop dynamics + gripper Same-Action verification')
    parser.add_argument('--rollout-json', type=Path, required=True, help='Path to real rollout_real.json')
    parser.add_argument('--package-dir', type=Path, required=True, help='Path to exported Robot Package directory')
    parser.add_argument('--out-dir', type=Path, default=Path('out'), help='Directory to write metrics, trajectories, and tracking plot')
    args = parser.parse_args()

    pkg_dir = args.package_dir.resolve()
    real = json.loads(args.rollout_json.read_text())

    # Resample real CAN feedback on unified 5 ms grid [0, 21.0]
    t_end = float(real['duration_s'])
    t_grid = np.arange(0.0, t_end + 1e-9, 0.005)

    def interp_fb(rows):
        ts = np.array([r['t_rel_s'] for r in rows], float)
        qs = np.array([r['q_rad'] for r in rows], float)
        gs = np.array([r['gripper_mm'] for r in rows], float)
        q_i = np.column_stack([np.interp(t_grid, ts, qs[:, j]) for j in range(6)])
        g_i = np.interp(t_grid, ts, gs)
        return q_i, g_i

    qReal_L, gReal_L = interp_fb(real['feedback_left'])
    qReal_R, gReal_R = interp_fb(real['feedback_right'])

    cmd_L = [(c['command_t_left_rel'], np.array(c['q_left'], float)) for c in real['commands_arm']]
    cmd_R = [(c['command_t_right_rel'], np.array(c['q_right'], float)) for c in real['commands_arm']]
    grip_L = [(g['t_rel_s'], g['opening_m']) for g in real['commands_grip'] if g['side'] == 'left']
    grip_R = [(g['t_rel_s'], g['opening_m']) for g in real['commands_grip'] if g['side'] == 'right']

    # Run strictly closed-loop simulation using ONLY commands + initial t=0 state
    sim = run_closed_loop_sim(
        t_grid,
        cmd_L,
        cmd_R,
        grip_L,
        grip_R,
        qReal_L[0],
        qReal_R[0],
        gReal_L[0],
        gReal_R[0],
        pkg_dir,
    )

    # Zero-order hold of raw commands on 5 ms grid (baseline without dynamics)
    t_cmd_L = np.array([c[0] for c in cmd_L])
    q_cmd_L_arr = np.array([c[1] for c in cmd_L])
    t_cmd_R = np.array([c[0] for c in cmd_R])
    q_cmd_R_arr = np.array([c[1] for c in cmd_R])
    idxL = np.clip(np.searchsorted(t_cmd_L, t_grid, side='right') - 1, 0, len(q_cmd_L_arr) - 1)
    idxR = np.clip(np.searchsorted(t_cmd_R, t_grid, side='right') - 1, 0, len(q_cmd_R_arr) - 1)
    qCmd_L = q_cmd_L_arr[idxL]
    qCmd_R = q_cmd_R_arr[idxR]

    t_gL = np.array([g[0] for g in grip_L])
    v_gL = np.array([g[1] * 1000.0 for g in grip_L])
    t_gR = np.array([g[0] for g in grip_R])
    v_gR = np.array([g[1] * 1000.0 for g in grip_R])
    gCmd_L = v_gL[np.clip(np.searchsorted(t_gL, t_grid, side='right') - 1, 0, len(v_gL) - 1)]
    gCmd_R = v_gR[np.clip(np.searchsorted(t_gR, t_grid, side='right') - 1, 0, len(v_gR) - 1)]

    # Metrics
    metrics = {'duration_s': t_end, 'samples_200hz': len(t_grid), 'arms': {}}
    for side, qR, qC, qA, qAB, gR, gC, gS in (
        ('left', qReal_L, qCmd_L, sim['q_A_left'], sim['q_AB_left'], gReal_L, gCmd_L, sim['g_C_left_mm']),
        ('right', qReal_R, qCmd_R, sim['q_A_right'], sim['q_AB_right'], gReal_R, gCmd_R, sim['g_C_right_mm']),
    ):
        def arm_stats(pred):
            err_rad = pred - qR
            err_deg = np.degrees(err_rad)
            per_j_deg = [float(np.sqrt(np.mean(err_deg[:, j] ** 2))) for j in range(6)]
            lags_ms = [float(est_lag_ms(t_grid, qR[:, j], pred[:, j])) for j in range(6)]
            return dict(
                rmse_deg=float(np.sqrt(np.mean(err_deg**2))),
                rmse_mrad=float(np.sqrt(np.mean(err_rad**2)) * 1000.0),
                max_err_deg=float(np.max(np.abs(err_deg))),
                per_joint_rmse_deg=per_j_deg,
                mean_abs_lag_ms=float(np.mean(np.abs(lags_ms))),
                per_joint_lag_ms=lags_ms,
            )

        g_cmd_err = gC - gR
        g_sim_err = gS - gR
        metrics['arms'][side] = dict(
            command_vs_real=arm_stats(qC),
            sim_A_vs_real=arm_stats(qA),
            sim_AB_vs_real=arm_stats(qAB),
            gripper=dict(
                cmd_rmse_mm=float(np.sqrt(np.mean(g_cmd_err**2))),
                cmd_max_mm=float(np.max(np.abs(g_cmd_err))),
                cmd_lag_ms=float(est_lag_ms(t_grid, gR, gC)),
                sim_C_rmse_mm=float(np.sqrt(np.mean(g_sim_err**2))),
                sim_C_max_mm=float(np.max(np.abs(g_sim_err))),
                sim_C_lag_ms=float(est_lag_ms(t_grid, gR, gS)),
            ),
        )

    # Save 200Hz simulated trajectories & metrics
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'same_action_metrics.json').write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(
        out_dir / 'sim_trajectories.npz',
        t_grid=t_grid,
        qReal_L=qReal_L,
        qReal_R=qReal_R,
        qAB_L=sim['q_AB_left'],
        qAB_R=sim['q_AB_right'],
        gReal_L=gReal_L,
        gReal_R=gReal_R,
        gSim_L=sim['g_C_left_mm'],
        gSim_R=sim['g_C_right_mm'],
    )

    # Plot tracking comparison curves
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(7, 2, figsize=(15, 16), sharex=True)
    for col, (side, qR, qC, qAB, gR, gC, gS) in enumerate(
        [('Left Arm (can0)', qReal_L, qCmd_L, sim['q_AB_left'], gReal_L, gCmd_L, sim['g_C_left_mm']),
         ('Right Arm (can1)', qReal_R, qCmd_R, sim['q_AB_right'], gReal_R, gCmd_R, sim['g_C_right_mm'])]
    ):
        s_key = 'left' if col == 0 else 'right'
        ms = metrics['arms'][s_key]
        axes[0, col].set_title(
            f"{side} | Cmd RMSE={ms['command_vs_real']['rmse_deg']:.2f}° (lag {ms['command_vs_real']['mean_abs_lag_ms']:.0f}ms) -> "
            f"Closed-Loop Sim RMSE={ms['sim_AB_vs_real']['rmse_deg']:.2f}° (lag {ms['sim_AB_vs_real']['mean_abs_lag_ms']:.0f}ms)",
            fontsize=10.5,
            fontweight='bold',
        )
        for j in range(6):
            ax = axes[j, col]
            ax.plot(t_grid, np.degrees(qC[:, j]), '--', color='#888888', lw=1.2, label='Command')
            ax.plot(t_grid, np.degrees(qR[:, j]), '-', color='#1f77b4', lw=1.9, label='Real CAN')
            ax.plot(t_grid, np.degrees(qAB[:, j]), '-', color='#ff7f0e', lw=1.5, label='Closed-Loop Sim')
            ax.set_ylabel(f'J{j+1} (deg)', fontsize=9)
            ax.grid(True, alpha=0.3)
            if j == 0 and col == 0:
                ax.legend(loc='upper right', fontsize=8.5, ncol=3)
        axg = axes[6, col]
        axg.plot(t_grid, gC, '--', color='#888888', lw=1.2, label='Cmd (mm)')
        axg.plot(t_grid, gR, '-', color='#1f77b4', lw=1.9, label='Real Grip (mm)')
        axg.plot(t_grid, gS, '-', color='#ff7f0e', lw=1.5, label=f"Sim C (RMSE {ms['gripper']['sim_C_rmse_mm']:.2f} mm)")
        axg.set_ylabel('Grip (mm)', fontsize=9)
        axg.set_xlabel('Time (s)', fontsize=10)
        axg.grid(True, alpha=0.3)
        axg.legend(loc='lower left', fontsize=8)

    fig.suptitle(
        'Free-Space Same-Action Closed-Loop Rollout (Calibrated Robot Package, No q_real Leakage)',
        fontsize=13,
        fontweight='bold',
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.988])
    fig.savefig(out_dir / 'same_action_tracking_curves.png', dpi=180)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
