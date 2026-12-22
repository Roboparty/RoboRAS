"""Run in the Isaac Python environment with two physics cases, --gpu and RP_MJCF_CACHE."""
import json
import os
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_isaac_r6_61 as render
import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import cKDTree
from package_runtime import world


def vertices(stage, link, visual=False):
    body = stage.GetPrimAtPath('/World/Robots/left/'+link)
    meshes = [p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Mesh)
              and (('/Visual/' in str(p.GetPath())) if visual else p.HasAPI(UsdPhysics.CollisionAPI))]
    assert len(meshes) == 1
    prim = meshes[0]
    T = np.linalg.solve(world(stage,str(body.GetPath())),world(stage,str(prim.GetPath())))
    return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ T[:3,:3].T + T[:3,3]


def main():
    cache = Path(os.environ['RP_MJCF_CACHE'])
    meta = json.loads((cache/'cache_meta.json').read_bytes())
    out = {'finger_geometry_sha256':meta['finger_geometry_sha256'], 'cases':{}}
    path = Path(os.environ['GEOMETRY_REPORT'])
    renderer = render.R6Isaac61Renderer(render.R6_SCENE_DIR)
    try:
        for case in render.ARGS.case:
            case = case.resolve()
            rec = out['cases']['on' if (case/'roboras_dr.json').exists() else 'off'] = {}
            stage = Usd.Stage.Open(str(case/'scene.usda'))
            renderer.load_case(case)
            rec['bracket_6dof'] = renderer.sim2real_cal_status['usd']['bracket_6dof']
            assert rec['bracket_6dof'] == {'left':'applied','right':'applied'}
            xml = ET.parse(case/'model.xml')
            for side in ('left','right'):
                j = meta['robots'][side]['joints']
                lo7,hi7 = j['joint7']['range']
                lo8,hi8 = j['joint8']['range']
                before = np.clip(hi7+lo8,2*lo7+.0001,2*hi8-.0001)
                after = float(xml.find(f".//equality/joint[@name='sync_{side}_fingers']").get('polycoef').split()[0])
                rec[side+'_sync_c0_m'] = {'before_nominal':float(before),'after':after}
                assert after == 0.
            for link in ('link7','link8'):
                mesh = trimesh.load_mesh(cache/f'robot/left_{link}_0.stl')
                # MJCF stores a convex hull, not the original triangulation.
                for visual in (False, True):
                    cad,session = vertices(stage,link,visual),vertices(renderer.stage,link,visual)
                    diffs = dict(case_to_session=float(np.linalg.norm(cad-session,axis=1).max()))
                    for tag,points in [('case',cad),('session',session)]:
                        hull = trimesh.Trimesh(vertices=points,process=False).convex_hull.vertices
                        diffs[tag+'_to_stl'] = float(max(cKDTree(mesh.vertices).query(hull)[0].max(),
                                                          cKDTree(hull).query(mesh.vertices)[0].max()))
                    rec[link+('_visual' if visual else '')+'_max_diff_m'] = diffs
                    assert max(diffs.values()) < 1e-4, diffs
            rec['replay'] = json.loads((case/'episode/meta.json').read_bytes())
            assert rec['replay']['replay_steps_checked'] == rec['replay']['physics_steps'] > 0
            assert rec['replay']['replay_max_q_err'] <= 1e-5
            rec['projection'] = {}
            for name,prim in render.CAMERAS.items():
                params = renderer.sensors[name]['CameraParams'].get_data()
                p = np.asarray(params['cameraProjection']).reshape(4,4)
                cam = UsdGeom.Camera.Get(renderer.stage,prim)
                ha,va = cam.GetHorizontalApertureAttr().Get(),cam.GetVerticalApertureAttr().Get()
                f = cam.GetFocalLengthAttr().Get()
                expected = [2*f/ha,2*f/va,2*cam.GetHorizontalApertureOffsetAttr().Get()/ha,
                            2*cam.GetVerticalApertureOffsetAttr().Get()/va]
                got = [abs(float(p[0,0])),abs(float(p[1,1])),float(p[2,0]),float(p[2,1])]
                rec['projection'][name] = dict(expected=expected,rtx=got)
            for row in rec['projection'].values():
                np.testing.assert_allclose(row['rtx'],row['expected'],rtol=1e-5,atol=1e-5)
    finally:
        path.write_text(json.dumps(out,indent=2)+'\n')
        renderer._teardown_replicator()
    render.app.close()


if __name__ == '__main__':
    main()
