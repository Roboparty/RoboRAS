"""Patch code/calib_dr16_r6.py so the calibration-DR base perturbation actually moves the simulated arm.

Bug (present in 0002 and 2150): apply_usd only re-authors the fixed_base joint frame. PhysX places a fixed-base
articulation from the authored link transforms, so the simulated base_link stays at the NOMINAL base while the expert
plans with the PERTURBED base (diagnosed on fast-G3-H021: physical base_link 0.00 mm from nominal, 27.6 mm / 2.47 deg
from the perturbed base; the gripper closed 20 mm short of the planned grasp). Zero and camera-mount perturbations were
effective; the base perturbation acted only on the planner.

Fix: after authoring the perturbed base and native limits, pose the whole articulation at the perturbed home with the
package's own PackageRuntime.apply_feedback (links, finger slides, drive targets, wrist cameras) and set the initial
joint state to the same drive targets. verify() additionally checks the authored base_link pose against the perturbed
base. Requires patch_dr_joint_limits.py to be applied first. G1 (zero draw) is geometrically unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path

OLD_APPLY = """            out[side] = dict(rot_type=rot_type.__name__, pos_type=pos_type.__name__,
                             native_limits_deg=self.apply_limits(stage, runtime, side))
        return out
"""
NEW_APPLY = """            out[side] = dict(rot_type=rot_type.__name__, pos_type=pos_type.__name__,
                             native_limits_deg=self.apply_limits(stage, runtime, side))
            # Move the articulation itself: PhysX places a fixed-base articulation from the authored link poses,
            # so the links must sit on the perturbed base (and perturbed zero) or the arm stays at nominal.
            runtime.apply_feedback(side, np.zeros(6), HOME_WIDTH_MM[side])
            for i in range(1, 7):
                prim = stage.GetPrimAtPath(f'/World/Robots/{side}/Joints/joint{i}')
                prim.GetAttribute('state:angular:physics:position').Set(
                    float(prim.GetAttribute('drive:angular:physics:targetPosition').Get()))
        return out
"""
OLD_VERIFY = """            if report[side]['base_pos_err_m'] > tol_pos or report[side]['base_rot_err'] > tol_rot:
                raise ValueError(f'{side}: USD base does not match perturbed calibration: {report[side]}')
"""
NEW_VERIFY = """            if report[side]['base_pos_err_m'] > tol_pos or report[side]['base_rot_err'] > tol_rot:
                raise ValueError(f'{side}: USD base does not match perturbed calibration: {report[side]}')
            from package_runtime import world
            link = world(stage, f'/World/Robots/{side}/base_link')
            report[side].update(base_link_pos_err_m=float(np.linalg.norm(link[:3, 3] - exp[:3, 3])),
                                base_link_rot_err=float(np.abs(link[:3, :3] - exp[:3, :3]).max()))
            if report[side]['base_link_pos_err_m'] > tol_pos or report[side]['base_link_rot_err'] > tol_rot:
                raise ValueError(f'{side}: simulated base_link is not on the perturbed base: {report[side]}')
"""
OLD_CONST = "SIDES = ('left', 'right')\n"
NEW_CONST = "SIDES = ('left', 'right')\nHOME_WIDTH_MM = dict(left=70., right=69.86)  # r6 home gripper widths (same as the scene build)\n"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('package', type=Path)
    a = ap.parse_args()
    code = a.package / 'code/calib_dr16_r6.py'
    text = code.read_text()
    if 'def apply_limits' not in text or 'HOME_WIDTH_MM' in text:
        raise ValueError('expects calib_dr16_r6.py with the joint-limit patch and without this patch')
    for old in (OLD_APPLY, OLD_VERIFY, OLD_CONST):
        if text.count(old) != 1:
            raise ValueError('unexpected calib_dr16_r6.py content: ' + old[:60])
    release_path = a.package / 'release-manifest.json'
    release = json.loads(release_path.read_text())
    if release['files']['code/calib_dr16_r6.py'] != sha(code):
        raise ValueError('calib_dr16_r6.py differs from the release manifest before patching')
    text = text.replace(OLD_APPLY, NEW_APPLY).replace(OLD_VERIFY, NEW_VERIFY).replace(OLD_CONST, NEW_CONST)
    code.write_text(text)
    release['files']['code/calib_dr16_r6.py'] = sha(code)
    me = Path(__file__).resolve()
    (a.package / 'tools' / me.name).write_bytes(me.read_bytes())
    release['files']['tools/' + me.name] = sha(a.package / 'tools' / me.name)
    release['release_id'] += '-drbase'
    release['dr_base_pose_patch'] = 'calib_dr16_r6.apply_usd poses the articulation on the perturbed base (apply_feedback at home); verify checks base_link'
    release_path.write_text(json.dumps(release, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print('PATCHED', release['release_id'], sha(release_path))


if __name__ == '__main__':
    main()
