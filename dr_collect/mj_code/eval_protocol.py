"""RoboRAS-aligned closed-loop policy protocol (`ras-policy-jsonl/1`) and MuJoCo+Isaac rollout driver."""
import base64
import ctypes
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time

import numpy as np

CAMERAS = ('head_camera', 'left_camera', 'right_camera')
GRIPPER_MAX_M = 0.070
GRIPPER_MIN_M = 0.0
ARM_COLUMNS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
HORIZON = 16
PERIOD = 0.060


def send_npz(fh, **kwargs):
    buf = io.BytesIO()
    np.savez(buf, **kwargs)
    payload = buf.getvalue()
    fh.write(struct.pack('<I', len(payload)))
    fh.write(payload)
    fh.flush()


def recv_npz(fh):
    head = fh.read(4)
    if len(head) < 4:
        return None
    nbytes = struct.unpack('<I', head)[0]
    with np.load(io.BytesIO(fh.read(nbytes)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _rebased_relpath(raw_ref: str, src_case: Path, dst_case: Path, pkg_dir: Path) -> str:
    p = Path(raw_ref)
    if p.is_absolute():
        return raw_ref
    cand = (src_case / raw_ref).resolve()
    if cand.exists():
        return Path(os.path.relpath(cand, dst_case.resolve())).as_posix()
    marker = 'packages/rp121-calib1204/fast/package/'
    norm = raw_ref.replace('\\', '/')
    if marker in norm:
        suffix = norm.split(marker, 1)[1]
        rebased = (pkg_dir / suffix).resolve()
        if rebased.exists():
            return Path(os.path.relpath(rebased, dst_case.resolve())).as_posix()
    return raw_ref


def clone_case_for_work(src_case: Path, dst_case: Path, pkg_dir: Path, expected_scene_sha: str = None) -> dict:
    """Copy a frozen bank case into an isolated work dir without mutating the bank."""
    src_case = Path(src_case).resolve()
    dst_case = Path(dst_case).resolve()
    if dst_case.exists():
        shutil.rmtree(dst_case)
    dst_case.mkdir(parents=True, exist_ok=True)
    usda_bytes = (src_case / 'scene.usda').read_bytes()
    actual_sha = hashlib.sha256(usda_bytes).hexdigest()
    if expected_scene_sha and actual_sha != expected_scene_sha:
        raise ValueError(f'Frozen case mutated: expected scene.usda sha={expected_scene_sha}, got {actual_sha}')
    for p in src_case.iterdir():
        if p.is_file() and p.suffix == '.json':
            shutil.copy2(p, dst_case / p.name)
    usda_txt = usda_bytes.decode('utf-8')
    usda_txt = re.sub(
        r'@([^@]+\.(?:usd[ca]?|png))@',
        lambda m: f'@{_rebased_relpath(m.group(1), src_case, dst_case, pkg_dir)}@',
        usda_txt,
    )
    (dst_case / 'scene.usda').write_text(usda_txt, encoding='utf-8')
    work_sha = hashlib.sha256((dst_case / 'scene.usda').read_bytes()).hexdigest()
    stamp = {
        'source_case': str(src_case),
        'work_case': str(dst_case),
        'source_scene_usda_sha256': actual_sha,
        'work_scene_usda_sha256': work_sha,
    }
    (dst_case / 'eval_work_case.json').write_text(json.dumps(stamp, indent=2) + '\n', encoding='utf-8')
    return stamp


def clip_semantic_action(raw, clip_low=None, clip_high=None):
    """Validate finite 14D semantic action and clip to hardware gripper + optional train quantiles."""
    arr = np.asarray(raw, dtype=np.float64).copy()
    if arr.shape != (14,) or not np.isfinite(arr).all():
        raise ValueError(f'Expected finite float64[14] action, got shape={arr.shape}')
    clipped_cols = []
    if clip_low is not None and clip_high is not None:
        lo = np.asarray(clip_low, dtype=np.float64)
        hi = np.asarray(clip_high, dtype=np.float64)
        after = np.clip(arr, lo, hi)
        clipped_cols.extend(int(i) for i in np.flatnonzero(np.abs(after - arr) > 1e-12))
        arr = after
    for g in (6, 13):
        cg = float(np.clip(arr[g], GRIPPER_MIN_M / GRIPPER_MAX_M, 1.0))
        if abs(cg - float(arr[g])) > 1e-12:
            if g not in clipped_cols:
                clipped_cols.append(g)
            arr[g] = cg
    return arr, clipped_cols


def semantic_to_physical(sem14: np.ndarray) -> np.ndarray:
    phys = np.asarray(sem14, dtype=np.float64).copy()
    phys[[6, 13]] *= GRIPPER_MAX_M
    return phys


def physical_to_semantic(phys14: np.ndarray) -> np.ndarray:
    sem = np.asarray(phys14, dtype=np.float64).copy()
    sem[[6, 13]] /= GRIPPER_MAX_M
    return sem


@lru_cache(maxsize=4)
def _rate_matrices(velocity: float, acceleration: float, jerk: float):
    from scipy.sparse import csr_matrix
    width = 12 * HORIZON + 12
    rows, history_coefficients, rhs = [], [], []
    terminal = []
    for joint in range(12):
        offset = joint * HORIZON
        for order, limit in enumerate((velocity * PERIOD, acceleration * PERIOD ** 2, jerk * PERIOD ** 3), 1):
            for tick in range(HORIZON):
                row, historical = np.zeros(width), np.zeros((3, 12))
                for lag in range(order + 1):
                    coefficient = (-1) ** lag * math.comb(order, lag)
                    source = tick - lag
                    if source < 0:
                        historical[3 + source, joint] += coefficient
                    else:
                        row[offset + source] += coefficient
                for sign in (1.0, -1.0):
                    rows.append(sign * row)
                    history_coefficients.append(sign * historical)
                    rhs.append(limit)
        for lag in (1, 2):
            row = np.zeros(width)
            row[offset + HORIZON - 1] = 1.0
            row[offset + HORIZON - 1 - lag] = -1.0
            terminal.append(row)
    return csr_matrix(rows), np.asarray(history_coefficients), np.asarray(rhs), csr_matrix(terminal)


def project_rate_command(raw, history, bounds, velocity=3.0, acceleration=15.0, jerk=500.0):
    """Optional LP rate projection aligned with RoboRAS `projection.py`."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, vstack
    desired = np.asarray(raw, dtype=np.float64).copy()
    hist = np.asarray(history, dtype=np.float64)
    bnd = np.asarray(bounds, dtype=np.float64)
    desired[ARM_COLUMNS] = np.clip(desired[ARM_COLUMNS], bnd[:, 0], bnd[:, 1])
    desired[[6, 13]] = np.clip(desired[[6, 13]], GRIPPER_MIN_M / GRIPPER_MAX_M, 1.0)
    A, historical, base_rhs, terminal = _rate_matrices(float(velocity), float(acceleration), float(jerk))
    upper = base_rhs - np.einsum('ijk,jk->i', historical, hist[-3:, ARM_COLUMNS])
    variables = 12 * HORIZON + 12
    objective = np.r_[np.zeros(12 * HORIZON), np.ones(12)]
    errors = np.zeros((24, variables))
    error_rhs = []
    for joint, column in enumerate(ARM_COLUMNS):
        errors[2 * joint, joint * HORIZON] = 1.0
        errors[2 * joint + 1, joint * HORIZON] = -1.0
        errors[2 * joint:2 * joint + 2, 12 * HORIZON + joint] = -1.0
        error_rhs.extend((desired[column], -desired[column]))
    ranges = [tuple(row) for row in bnd for _ in range(HORIZON)] + [(0.0, None)] * 12
    res = linprog(
        objective, A_ub=vstack([A, csr_matrix(errors)], format='csr'),
        b_ub=np.r_[upper, error_rhs], A_eq=terminal, b_eq=np.zeros(24), bounds=ranges,
        method='highs', options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9},
    )
    if not res.success:
        raise ValueError(f'No rate-feasible braking path: {res.message}')
    out = desired.copy()
    out[ARM_COLUMNS] = np.clip(res.x[:12 * HORIZON].reshape(12, HORIZON)[:, 0], bnd[:, 0], bnd[:, 1])
    return out


class PolicyConstraintError(ValueError):
    """Policy violated action/JSON contract (counted as policy failure, never retried)."""


class JsonlClientBase:
    """Shared chunking and validation over a synchronous JSONL stream (`ras-policy-jsonl/1`)."""

    def __init__(self, timeout: float = 240.0):
        self.timeout = float(timeout)
        self.actions = []
        self.last_diagnostics = None

    def _request(self, obj: dict) -> dict:
        raise NotImplementedError

    def reset(self, *, case_sha256: str, instruction: str, initial_command: list, joint_bounds: list,
              **oracle_fields):
        self.actions = []
        self.last_diagnostics = None
        return self._request({
            'op': 'reset',
            'schema': 'ras-policy-jsonl/1',
            'case_sha256': case_sha256,
            **(oracle_fields if getattr(self,'allow_privileged_reset',False) else {}),
            'instruction': instruction,
            'control_period_s': PERIOD,
            'initial_command': list(initial_command),
            'joint_bounds': list(joint_bounds),
        })

    def action(self, observation: dict):
        queried = not self.actions
        if queried:
            res = self._request({'op': 'predict', 'observation': observation})
            self.last_diagnostics = res.get('diagnostics')
            try:
                acts = np.asarray(res.get('actions'), dtype=np.float64)
            except (ValueError, TypeError) as exc:
                raise PolicyConstraintError(f'Policy actions must be numeric: {exc}') from exc
            if acts.shape == (14,):
                acts = acts[None]
            if acts.ndim != 2 or acts.shape[1] != 14 or not len(acts) or not np.isfinite(acts).all():
                raise PolicyConstraintError(f'Policy must return finite [N, 14] actions, got {acts.shape}')
            steps = res.get('execute_steps', len(acts))
            if type(steps) is not int or not (1 <= steps <= len(acts)):
                raise PolicyConstraintError(f'Invalid execute_steps={steps!r} for len={len(acts)}')
            self.actions = [acts[k].copy() for k in range(steps)]
        return self.actions.pop(0), queried

    def end_episode(self):
        self.actions = []
        return self._request({'op': 'end_episode'})


class JsonlSubprocessPolicy(JsonlClientBase):
    """Model-independent JSONL subprocess client with Linux parent-death signal and process-group kill."""

    def __init__(self, command: list, stderr_path: Path, timeout: float = 240.0):
        super().__init__(timeout=timeout)
        self._stderr = Path(stderr_path).open('a', encoding='utf-8')
        parent_pid = os.getpid()

        def _preexec():
            if hasattr(os, 'setsid'):
                os.setsid()
            if os.name == 'posix':
                try:
                    ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)
                except Exception:
                    pass
                if os.getppid() != parent_pid:
                    os._exit(1)

        self.proc = subprocess.Popen(
            list(map(str, command)),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            text=True, bufsize=1,
            preexec_fn=_preexec if os.name == 'posix' else None,
        )
        self._q = queue.Queue()

        def _reader():
            try:
                for line in self.proc.stdout:
                    self._q.put(line)
            finally:
                self._q.put(None)

        threading.Thread(target=_reader, daemon=True).start()

    def _request(self, obj: dict) -> dict:
        if self.proc.poll() is not None:
            raise RuntimeError(f'Policy subprocess exited with code {self.proc.returncode}')
        self.proc.stdin.write(json.dumps(obj, allow_nan=False) + '\n')
        self.proc.stdin.flush()
        try:
            line = self._q.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError(f'Policy response timed out after {self.timeout}s') from None
        if line is None:
            raise RuntimeError('Policy subprocess closed stdout unexpectedly')
        res = json.loads(line)
        if not isinstance(res, dict):
            raise PolicyConstraintError('Policy JSONL response must be a JSON object')
        if res.get('error'):
            raise PolicyConstraintError(str(res['error']))
        return res

    def close(self):
        try:
            if self.proc.poll() is None and not self.proc.stdin.closed:
                old_to = self.timeout
                self.timeout = 5.0
                try:
                    self._request({'op': 'close'})
                    self.proc.wait(timeout=10)
                except Exception:
                    pass
                self.timeout = old_to
            if self.proc.poll() is None:
                if os.name == 'posix':
                    try:
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    self.proc.kill()
                self.proc.wait(timeout=10)
        finally:
            try:
                self.proc.stdin.close()
                self.proc.stdout.close()
            except Exception:
                pass
            self._stderr.close()


class JsonlTcpPolicy(JsonlClientBase):
    """Line-delimited JSONL client over TCP (lets one GPU policy server handle N concurrent lanes)."""

    def __init__(self, host: str, port: int, timeout: float = 240.0):
        super().__init__(timeout=timeout)
        self.sock = socket.create_connection((str(host), int(port)), timeout=timeout)
        self.sock.settimeout(timeout)
        self.rf = self.sock.makefile('r', encoding='utf-8', buffering=1)
        self.wf = self.sock.makefile('w', encoding='utf-8', buffering=1)

    def _request(self, obj: dict) -> dict:
        self.wf.write(json.dumps(obj, allow_nan=False) + '\n')
        self.wf.flush()
        line = self.rf.readline()
        if not line:
            raise RuntimeError('Policy TCP server closed connection')
        res = json.loads(line)
        if not isinstance(res, dict):
            raise PolicyConstraintError('Policy response must be a JSON object')
        if res.get('error'):
            raise PolicyConstraintError(str(res['error']))
        return res

    def close(self):
        for stream in (self.wf, self.rf, self.sock):
            try:
                stream.close()
            except Exception:
                pass


def run_closed_loop_eval(case_dir: Path, pkg_dir: Path, cache_dir: Path, cfg: dict,
                         speed_profile: str = None, preload_distance_m: float = None,
                         gripper_hold: str = 'auto') -> dict:
    """Execute one closed-loop episode (`--eval-config`) connecting MuJoCo physics, Isaac `--serve`, and policy."""
    from run_r6_mujoco import run_mujoco_episode

    case_dir = Path(case_dir).resolve()
    trace_path = Path(cfg['trace_path'])
    outcome_path = Path(cfg['outcome_path'])
    max_steps = int(cfg.get('max_steps', 400))
    early_stop = bool(cfg.get('early_stop', True))
    rate_limit = bool(cfg.get('rate_limit', False))
    rate_vel = float(cfg.get('rate_velocity_rad_s', 3.0))
    rate_acc = float(cfg.get('rate_acceleration_rad_s2', 15.0))
    rate_jerk = float(cfg.get('rate_jerk_rad_s3', 500.0))
    timeout_s = float(cfg.get('policy_timeout_s', 240.0))
    record_npz = Path(cfg['record_jpegs_npz']) if cfg.get('record_jpegs_npz') else None

    clip_low = clip_high = None
    if cfg.get('action_clip'):
        norm = json.loads(Path(cfg['action_clip']).read_text(encoding='utf-8'))
        clip_low = norm.get('clip_low')
        clip_high = norm.get('clip_high')

    render_fd = int(cfg.get('render_fd', -1))
    if render_fd >= 0:
        render_sock = socket.socket(fileno=render_fd)
    else:
        render_sock = socket.create_connection(('127.0.0.1', int(cfg['render_port'])), timeout=420.0)
    render_sock.settimeout(420.0)

    if cfg.get('policy_tcp'):
        host, port_s = str(cfg['policy_tcp']).rsplit(':', 1)
        policy = JsonlTcpPolicy(host, int(port_s), timeout=timeout_s)
    elif cfg.get('policy_cmd'):
        policy = JsonlSubprocessPolicy(cfg['policy_cmd'], Path(cfg.get('policy_stderr', case_dir.parent / 'policy-stderr.log')), timeout=timeout_s)
    else:
        raise ValueError('eval config requires either policy_tcp or policy_cmd')

    policy.allow_privileged_reset = cfg.get('allow_privileged_reset') is True
    rec_frames = {cam: [] for cam in CAMERAS} if record_npz else None
    rec_steps = []
    outcome_holder = {}

    try:
        with render_sock, render_sock.makefile('rwb') as rf:
            send_npz(rf, cmd=np.asarray('episode'), case_dir=np.asarray(str(case_dir)))
            ack = recv_npz(rf)
            if ack is None or int(ack.get('ok', 0)) != 1:
                err_msg = str(ack.get('error', 'renderer rejected case')) if ack else 'renderer EOF on episode load'
                raise RuntimeError(f'prepolicy_infrastructure_crash: renderer_load: {err_msg}')

            def _loop(observe_live, movej60, home_cmd14, score_live, eval_ctx):
                meta = eval_ctx['case_meta']
                bounds = np.asarray(eval_ctx['joint_bounds'], dtype=np.float64)
                init_sem = physical_to_semantic(home_cmd14)
                history_sem = [init_sem.copy() for _ in range(3)]
                last_sem = init_sem.copy()
                reset_info = policy.reset(
                    case_sha256=meta.get('initial_state_sha256', ''),
                    instruction=meta.get('instruction', ''),
                    **(dict(slot=meta.get('slot', case_dir.parent.name), skus=meta.get('skus', []),
                            seed=int(meta.get('seed', 0))) if getattr(policy,'allow_privileged_reset',False) else {}),
                    initial_command=init_sem.tolist(),
                    joint_bounds=bounds.tolist(),
                )
                steps_run = 0
                queries = 0
                peak_attempts = 0
                policy_error = None
                clipped_actions = 0
                first_goal_step = None
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                with trace_path.open('w', encoding='utf-8') as tf:
                    for step_idx in range(max_steps):
                        poses, meas_phys = observe_live()
                        qpos_sem = physical_to_semantic(meas_phys)
                        t_wall0 = time.perf_counter()
                        send_npz(
                            rf,
                            cmd=np.asarray('jpeg'),
                            link_names=poses['link_names'],
                            link_mats=poses['link_mats'],
                            bottle_prims=poses['bottle_prims'],
                            bottle_mats=poses['bottle_mats'],
                            clutter_prims=poses['clutter_prims'],
                            clutter_mats=poses['clutter_mats'],
                            time_s=poses['time_s'],
                        )
                        img_resp = recv_npz(rf)
                        if img_resp is None or int(img_resp.get('ok', 1)) != 1:
                            err_msg = str(img_resp.get('error', 'renderer EOF during frame')) if img_resp else 'renderer EOF during frame'
                            raise RuntimeError(f'prepolicy_infrastructure_crash: renderer_frame: {err_msg}')
                        att = int(img_resp.get('attempts', 1))
                        peak_attempts = max(peak_attempts, att)
                        jpegs = {c: bytes(img_resp[c].tobytes()) for c in CAMERAS}
                        if any(len(b) < 4 or b[:2] != b'\xff\xd8' for b in jpegs.values()):
                            raise RuntimeError('prepolicy_infrastructure_crash: invalid JPEG payload from renderer')
                        if rec_frames is not None:
                            for c in CAMERAS:
                                rec_frames[c].append(np.frombuffer(jpegs[c], dtype=np.uint8))
                            rec_steps.append(step_idx)

                        obs_payload = {
                            'time_s': float(poses['time_s']),
                            'control_tick': int(step_idx),
                            'qpos': qpos_sem.tolist(),
                            'last_executed_action': last_sem.tolist(),
                            'images': {
                                'head': base64.b64encode(jpegs['head_camera']).decode('ascii'),
                                'left': base64.b64encode(jpegs['left_camera']).decode('ascii'),
                                'right': base64.b64encode(jpegs['right_camera']).decode('ascii'),
                            },
                            'image_encoding': 'jpeg/base64',
                            'color_space': 'RGB after JPEG decoding',
                            'gripper_semantics': 'measured_width_m / 0.070',
                        }
                        try:
                            raw_sem, queried = policy.action(obs_payload)
                            queries += int(queried)
                            act_sem, cols = clip_semantic_action(raw_sem, clip_low, clip_high)
                            if rate_limit:
                                feasible = bounds.copy()
                                if clip_low is not None and clip_high is not None:
                                    feasible[:,0] = np.maximum(feasible[:,0], np.asarray(clip_low)[ARM_COLUMNS])
                                    feasible[:,1] = np.minimum(feasible[:,1], np.asarray(clip_high)[ARM_COLUMNS])
                                if np.any(feasible[:,0] > feasible[:,1]):
                                    raise PolicyConstraintError('Empty joint/action bound intersection')
                                act_sem = project_rate_command(act_sem, history_sem, feasible, rate_vel, rate_acc, rate_jerk)
                            cols = np.flatnonzero(np.abs(np.asarray(raw_sem) - act_sem) > 1e-12).tolist()
                            if cols:
                                clipped_actions += 1
                            exec_phys = movej60(semantic_to_physical(act_sem))
                            last_sem = physical_to_semantic(exec_phys)
                            history_sem = (history_sem + [last_sem.copy()])[-3:]
                        except (PolicyConstraintError, ValueError, RuntimeError, TimeoutError, EOFError) as exc:
                            policy_error = str(exc)
                            break

                        steps_run += 1
                        inf_s = time.perf_counter() - t_wall0
                        tf.write(json.dumps({
                            'step': step_idx,
                            'time_s': float(poses['time_s']),
                            'queried': bool(queried),
                            'render_attempts': att,
                            'step_wall_s': round(inf_s, 4),
                            'clipped_cols': cols,
                            'qpos_sem': np.round(qpos_sem, 6).tolist(),
                            'cmd_sem': np.round(last_sem, 6).tolist(),
                        }, allow_nan=False) + '\n')

                        if early_stop and steps_run >= 17 and (step_idx % 2 == 0 or not policy.actions):
                            cur_score = score_live()
                            if cur_score['goal_satisfied']:
                                first_goal_step = steps_run
                                break

                final_score = score_live()
                if policy_error:
                    category = 'policy_constraint_failure'
                elif final_score['goal_satisfied']:
                    category = 'policy_success'
                else:
                    category = 'policy_timeout'
                outcome_holder['data'] = {
                    'schema': 'ras-piper-eval-outcome/1',
                    'slot': meta.get('slot', case_dir.parent.name),
                    'seed': int(meta.get('seed', 0)),
                    'skus': meta.get('skus', []),
                    'group': meta.get('group', 'G5'),
                    'category': category,
                    'goal_satisfied': bool(final_score['goal_satisfied'] and not policy_error),
                    'steps_executed': steps_run,
                    'policy_queries': queries,
                    'first_goal_step': first_goal_step,
                    'clipped_actions': clipped_actions,
                    'clip_state': eval_ctx['clip_state'],
                    'gripper_hold': eval_ctx['gripper_hold'],
                    'policy_lock_events': eval_ctx['policy_lock_events'],
                    'rate_limit': rate_limit,
                    'speed_profile': eval_ctx['speed_profile'],
                    'mujoco_version': eval_ctx['mujoco_version'],
                    'initial_state_sha256': eval_ctx['initial_state_sha256'],
                    'peak_render_attempts': peak_attempts,
                    'policy_reset_readback': reset_info,
                    'failure_reason': policy_error,
                    'score': final_score,
                }
                return outcome_holder['data']

            run_mujoco_episode(
                case_dir, Path(pkg_dir), Path(cache_dir),
                policy_loop=_loop, speed_profile=speed_profile,
                preload_distance_m=preload_distance_m, gripper_hold=gripper_hold,
            )
            policy.end_episode()
    finally:
        policy.close()

    if rec_frames is not None and rec_steps:
        save_kw = {'steps': np.asarray(rec_steps, dtype=np.int32)}
        for cam, lst in rec_frames.items():
            offsets = np.zeros(len(lst) + 1, dtype=np.int64)
            lengths = np.array([len(x) for x in lst], dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            save_kw[f'{cam}_bytes'] = np.concatenate(lst) if lst else np.zeros(0, dtype=np.uint8)
            save_kw[f'{cam}_offsets'] = offsets
        record_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(record_npz, **save_kw)

    outcome = outcome_holder['data']
    outcome_path.parent.mkdir(parents=True, exist_ok=True)
    outcome_path.write_text(json.dumps(outcome, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return outcome
