"""Exercise a patched package copy against the runtime-only path, without modifying the source."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from pxr import Usd, UsdGeom, Sdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pkg', required=True, type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--real-dir', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    args = parser.parse_args()
    pkg = args.pkg.resolve()
    src = pkg/'scene'
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(src),str(pkg/'code')]
    from gripper_geometry import restore_finger_assembly
    from package_runtime import PackageRuntime
    from sim2real_visual_cal import apply_sim2real_runtime_calibration, apply_sim2real_usd_calibration

    stage = Usd.Stage.Open(str(src/'scene.usdc'))
    stage.SetEditTarget(stage.GetSessionLayer())
    restore_finger_assembly(stage, src)
    source = PackageRuntime(stage, src, allow_unaccepted=True)
    opts = dict(mode='real_matched', profile_path=args.profile)
    apply_sim2real_usd_calibration(stage, **opts)
    assert apply_sim2real_runtime_calibration(source, **opts)['applied']
    data = json.loads((args.real_dir/'real_capture.json').read_text())

    def snapshot(rt):
        values = {k: [] for k in ('T_link_camera','slides','physical_angles')}
        for side in ('left','right'):
            values['T_link_camera'].extend(np.ravel(rt.model['layer_frozen']['arms'][side]['T_link_camera']))
            for w in (0,28,40,70):
                for branch in ('up','down'):
                    values['slides'].extend(rt.slides(side,w,branch))
            for name, pose in data['poses'].items():
                if name == 'home' or pose.get('split') == 'cal':
                    values['physical_angles'].extend(rt.physical_angles(side, pose['arms'][side]['q_rad']))
        return values

    expected = snapshot(source)
    def meshes(stage):
        return {str(p.GetPath()):np.asarray(UsdGeom.Xformable(p).GetLocalTransformation())
                for s in ('left','right') for l in ('link7','link8')
                for p in Usd.PrimRange(stage.GetPrimAtPath(f'/World/Robots/{s}/{l}'))
                if p.IsA(UsdGeom.Mesh)}
    refs=meshes(stage)
    assert len(refs)==8
    with tempfile.TemporaryDirectory(dir=args.work.resolve()) as d:
        dst = Path(d)/pkg.parents[1].name/'fast/package/scene'
        (dst/'calibration').mkdir(parents=True)
        manifest = copy.deepcopy(source.manifest)
        for name in ('assembly.json','cameras.json',*manifest['calibration_files']):
            p = dst/name
            if name in ('calibration/runtime_model.json','calibration/gripper.json'):
                raw = json.loads((src/name).read_text())
                if name.endswith('runtime_model.json'):
                    for side in ('left','right'):
                        a = source.model['layer_frozen']['arms'][side]
                        for k in ('x','T_link_camera'):
                            raw['layer_frozen']['arms'][side][k] = a[k]
                        raw['baseline']['arms'][side] = source.model['baseline']['arms'][side]
                else:
                    for side in ('left','right'):
                        raw['arms'][side]['mapping_mm'] = source.gripper['arms'][side]['mapping_mm']
                        raw['arms'][side]['finger_offsets'] = source.gripper['arms'][side]['finger_offsets']
                p.write_text(json.dumps(raw, indent=2)+'\n')
                manifest['calibration_files'][name] = hashlib.sha256(p.read_bytes()).hexdigest()
            else:
                p.symlink_to(src/name)
        (dst/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        fresh = Usd.Stage.Open(stage.GetRootLayer(), Sdf.Layer.CreateAnonymous())
        fresh.SetEditTarget(fresh.GetSessionLayer())
        restore_finger_assembly(fresh,dst)
        rt = PackageRuntime(fresh, dst, allow_unaccepted=True)
        for phase in ('patched_only','patched_plus_profile','repeat_profile'):
            if phase != 'patched_only':
                restored = restore_finger_assembly(fresh,dst)
                assert not restored['changed']
                apply_sim2real_usd_calibration(fresh, **opts)
                assert apply_sim2real_runtime_calibration(rt, **opts)['applied']
                actual_meshes=meshes(fresh)
                diff=max(np.max(abs(m-refs[k])) for k,m in actual_meshes.items())
                print(phase,'visual_collision_meshes',len(refs),'max_abs_diff',float(diff))
                assert diff==0
            for side in ('left','right'):
                assert rt.gripper['arms'][side]['finger_offsets']==source.gripper['arms'][side]['finger_offsets']
            actual = snapshot(rt)
            print(phase, {k:float(np.max(np.abs(np.subtract(v,expected[k])))) for k,v in actual.items()})
            assert all(np.array_equal(v, expected[k]) for k,v in actual.items())


if __name__ == '__main__':
    main()
