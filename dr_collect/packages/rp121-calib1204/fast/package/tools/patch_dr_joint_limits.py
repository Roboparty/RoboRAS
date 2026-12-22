"""Patch code/calib_dr16_r6.py so calibration DR also re-authors joint1..6 native USD limits.

Why: the DR perturbs the J2..J5 zero offsets. Real-robot hard limits live in encoder (semantic) space, so the
native USD limits must move with the zero (RAS unified_chain.prepare_stage rule: semantic + baseline offset +
solved zero, joints 2/3 widened by |posture|+|gravity|). Without this, an IK solution that is valid in encoder space
lands outside the nominal native limits once the zero is perturbed ("IK solution outside native USD joint limits").
On the 11-25 scene this was masked because its USD limits came from the raw 11-25 model while the runtime used
the r5 zero; with limits derived exactly from 11-27 the gap shows. G1 (zero draw) and DR-off are unchanged.

Only code/calib_dr16_r6.py and release-manifest.json change; the release id gets a '-drlimits' suffix.
"""
import argparse
import hashlib
import json
from pathlib import Path

OLD = """            rot_attr.Set(rot_type(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
            pos_attr.Set(pos_type(*map(float, f0[:3, 3])))
            out[side] = dict(rot_type=rot_type.__name__, pos_type=pos_type.__name__)
        return out
"""
NEW = """            rot_attr.Set(rot_type(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
            pos_attr.Set(pos_type(*map(float, f0[:3, 3])))
            out[side] = dict(rot_type=rot_type.__name__, pos_type=pos_type.__name__,
                             native_limits_deg=self.apply_limits(stage, runtime, side))
        return out

    @staticmethod
    def native_limits(model, side, semantic):
        \"\"\"RAS unified_chain.prepare_stage rule on the (perturbed) model: semantic + baseline offset + zero; j2/j3 widened by |posture|+|gravity|.\"\"\"
        b = model['baseline']['arms'][side]
        row = model['layer_frozen']['arms'][side]
        x, layout = np.asarray(row['x'], float), row['layout']
        pre, gravity = np.zeros(6), np.zeros(2)
        if 'zero' in layout:
            pre[model['zero_indices'][side]] = x[slice(*layout['zero'])]
        if 'gravity' in layout:
            gravity = x[slice(*layout['gravity'])]
        offset, flex = np.asarray(b['offset'], float), np.asarray(b['posture'], float)
        semantic = np.asarray(semantic, float)
        lo, hi = semantic[:, 0] + offset + pre, semantic[:, 1] + offset + pre
        lo[1:3] -= abs(flex) + abs(gravity)
        hi[1:3] += abs(flex) + abs(gravity)
        return np.degrees(lo), np.degrees(hi)

    def apply_limits(self, stage, runtime, side):
        \"\"\"The zero offsets moved, so the native joint limits move with them (hard limits are in encoder space).\"\"\"
        lo, hi = self.native_limits(runtime.model, side, np.asarray(runtime.assembly['unified'][side]['semantic_limits'])[:6])
        for i in range(6):
            prim = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i + 1}')
            prim.GetAttribute('physics:lowerLimit').Set(float(lo[i]))
            prim.GetAttribute('physics:upperLimit').Set(float(hi[i]))
        return [lo.tolist(), hi.tolist()]
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('package', type=Path)
    a = ap.parse_args()
    code = a.package / 'code/calib_dr16_r6.py'
    text = code.read_text()
    if text.count(OLD) != 1 or 'def apply_limits' in text:
        raise ValueError('calib_dr16_r6.py is not the expected unpatched version')
    release_path = a.package / 'release-manifest.json'
    release = json.loads(release_path.read_text())
    if release['files']['code/calib_dr16_r6.py'] != sha(code):
        raise ValueError('calib_dr16_r6.py differs from the release manifest before patching')
    code.write_text(text.replace(OLD, NEW))
    release['files']['code/calib_dr16_r6.py'] = sha(code)
    me = Path(__file__).resolve()
    (a.package / 'tools' / me.name).write_bytes(me.read_bytes())
    release['files']['tools/' + me.name] = sha(a.package / 'tools' / me.name)
    release['release_id'] += '-drlimits'
    release['dr_joint_limit_patch'] = 'calib_dr16_r6.apply_usd also re-authors joint1..6 native limits from the perturbed model (RAS rule)'
    release_path.write_text(json.dumps(release, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print('PATCHED', release['release_id'], sha(release_path))


if __name__ == '__main__':
    main()
