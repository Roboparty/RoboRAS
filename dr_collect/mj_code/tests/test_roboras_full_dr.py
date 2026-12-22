import copy
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import roboras_full_dr as dr


class CalibrationTests(unittest.TestCase):
    def test_motor_symmetry(self):
        root = Path(__file__).resolve().parents[2]
        arms = json.loads((root/'packages/rp121-calib1204/fast/package/scene/calibration/gripper.json').read_bytes())['arms']
        for side, arm in dr.sample(99,'G5',[])['arms'].items():
            g = arm['gripper']
            for k in ('slope_scale','zero_m'):
                self.assertEqual(g[k][0],g[k][1])
            m = dr.mapping(arms[side]['mapping_mm'],g)
            for branch in ('up','down'):
                q7,q8 = (sign*np.polynomial.polynomial.polyval(np.linspace(0,70,141),m[link][branch])/1000
                         for link,sign in [('link7',1),('link8',-1)])
                np.testing.assert_array_equal(q7+q8,0.)

    def test_override(self):
        try:
            import pxr  # noqa: F401
        except ImportError:
            self.skipTest('pxr / usd-core not installed')
        code = Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(code/'reach_g5'))
        import compose_reach as c
        self.assertEqual(Path(c.HDR.__file__).resolve(),code/'pkg_override/hayfung_r6_dr.py')
        self.assertIs(c.frozen.HDR,c.HDR)

    def test_empty_audit(self):
        import os, shutil
        bash = shutil.which('bash')
        if not bash:
            self.skipTest('bash not available')
        with tempfile.TemporaryDirectory() as d:
            cmd = [bash,Path(__file__).resolve().parents[2]/'run_collect_1207qimai.sh','--py',sys.executable,
                   '--out-dir',d,'--audit-only']
            rc = subprocess.run(cmd,capture_output=True).returncode
            if os.name == 'nt' and rc == 127:
                self.skipTest('Windows WSL bash cannot execute host Python path')
            self.assertEqual(rc,1)
            self.assertTrue(json.loads((Path(d)/'AUDIT_1207QIMAI.json').read_bytes())['errors'])

    def test_render_admission_before_output(self):
        import spec_render as r
        with tempfile.TemporaryDirectory() as d, patch.object(r,'apps',return_value={}), patch.object(r.time,'sleep'):
            target = Path(d)/'render'
            with patch.object(r,'boards',return_value={0:('GPU-0',100,0)}), self.assertRaisesRegex(RuntimeError,'unavailable'):
                r.render([], [0], 2, target)
            self.assertFalse(target.exists())
            with patch.object(r,'boards',return_value={0:('GPU-0',2,0)}):
                readings = []
                self.assertEqual(r.admit([0],None,readings),{0:'GPU-0'})
                self.assertEqual(len(readings),2)

    def test_seed(self):
        self.assertEqual(dr.sample(42, 'G5', [0,1]), dr.sample(42, 'G5', [1,0]))
        self.assertNotEqual(dr.sample(41,'G5',[0]),dr.sample(42,'G5',[0]))

    def test_bounds_and_ownership(self):
        for seed in range(80):
            for group in ('G1','off','G2','G3','G4','G5'):
                r = dr.sample(seed,group,[0,1])
                for side in dr.SIDES:
                    bias = np.array(r['arms'][side]['encoder_bias_rad'])
                    self.assertTrue((abs(bias)<=.005).all())
                    fallback = group in ('off','G1')
                    self.assertEqual(np.count_nonzero(bias), 6 if fallback else 2)
                    w = r['cameras'][side+'_wrist']
                    self.assertEqual('translation_m' in w, fallback)
                    for p,t,a in [(r['cameras']['head_camera'],.005,.5)]+([(w,.009,3)] if fallback else []):
                        self.assertTrue(np.all(np.abs(p['translation_m'])<=t))
                        self.assertTrue(np.all(np.abs(p['rotation_vector_deg'])<=a))
                    self.assertTrue(.99 <= w['focal_scale'] <= 1.01)

    def test_gripper_units_and_shapes(self):
        src = dict(link7=dict(up=[1,2], down=[3,2,.1]), link8=dict(up=dict(input_m=[0,.07],output_m=[0,.035])))
        old = copy.deepcopy(src)
        m = dr.mapping(src,dict(zero_m=[.001,-.001],slope_scale=[.95,1.05]))
        self.assertEqual(m['link7']['up'],[2,1.9,0])
        np.testing.assert_allclose(m['link7']['down'],[4,1.9,.095])
        np.testing.assert_allclose(m['link8']['up']['output_m'],[-.001,.035*1.05-.001])
        self.assertEqual(old,src)

    def test_causal_controller_and_guard(self):
        change = dr.sample(2,'off',[])['arms']['left']
        change['controller']['delay_delta_s'] = [-.01,-.005,0,.005,.01,0]
        rt = NS(gripper={'arms':{'left':{'mapping_mm':{}}}})
        mdl = NS(**{k:np.ones(6) for k in ('vmax','amax','fast','slow')},delay=np.zeros(6))
        ctrl = NS(model=mdl,grid_ticks=0,commands=[])
        args = ({'left':ctrl},{'left':NS()},rt,{'arms':{'left':change}})
        dr.apply_controls(*args)
        np.testing.assert_array_equal(mdl.delay,[0,0,0,.005,.01,0])
        np.testing.assert_allclose(mdl.vmax,change['controller']['vmax_scale'])
        with self.assertRaisesRegex(ValueError,'already applied'):
            dr.apply_controls(*args)

    def test_fresh_runtime_required(self):
        with self.assertRaisesRegex(ValueError,'already applied'):
            dr.apply_runtime(NS(_full_dr=True),{})
        with self.assertRaisesRegex(ValueError,'ownership mismatch'):
            dr.apply_runtime(NS(model={}),dr.sample(1,'G5',[]))

    def test_projection_is_a_measurement(self):
        rec = dict(camera_usd={'left_wrist':dict(nominal_focal=2,horizontal_aperture=4,vertical_aperture=4,
                                                 vertical_offset=0.,horizontal_offset=0.)},
                   cameras={'left_wrist':dict(focal_scale=1.009)})
        with self.assertRaises(AssertionError):
            dr.verify_projection(np.eye(4),rec,'left_camera')
        dr.verify_projection(np.eye(4)*1.009,rec,'left_camera')
        for index in ((1,1),(2,0),(2,1)):
            p = np.eye(4)*1.009
            p[index] += .01
            with self.assertRaises(AssertionError):
                dr.verify_projection(p,rec,'left_camera')


if __name__ == '__main__':
    unittest.main()
