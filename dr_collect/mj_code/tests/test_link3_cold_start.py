import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from audit_link3_rgb import projected_rgb, visible_black


class HeadPixelTest(unittest.TestCase):
    def test_bright_table_and_out_of_view_cannot_pass(self):
        rgb = np.full((4, 4, 3), 205, dtype=np.uint8)
        points = np.tile([1., 0., 1.], (600, 1))
        transform = np.eye(4)
        transform[1, 3] = 2.

        def measure():
            return projected_rgb(rgb, points, transform, np.eye(3))

        self.assertFalse(visible_black(measure()))
        rgb[2, 1] = [70, 75, 80]
        self.assertEqual(measure()['mean_rgb'], [70., 75., 80.])
        self.assertTrue(visible_black(measure()))
        for offset in (-4., 4.):
            transform[1, 3] = offset
            self.assertFalse(visible_black(measure()))

    def test_all_black_frame_cannot_pass(self):
        black = np.zeros((4, 4, 3), dtype=np.uint8)
        points = np.tile([1., 0., 1.], (600, 1))
        transform = np.eye(4)
        transform[1, 3] = 2.
        row = projected_rgb(black, points, transform, np.eye(3))
        self.assertEqual(row['fraction_below_120'], 1.0)
        self.assertFalse(visible_black(row))


class HydraResyncTest(unittest.TestCase):
    def test_render_boundary_and_session_restoration(self):
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest('pxr / usd-core not installed')

        # Import the method without starting SimulationApp at module import.
        path = Path(__file__).resolve().parents[1] / 'render_isaac_r6_61.py'
        renderer = next(n for n in ast.parse(path.read_text()).body
                        if isinstance(n, ast.ClassDef) and n.name == 'R6Isaac61Renderer')
        method = next(n for n in renderer.body
                      if isinstance(n, ast.FunctionDef) and n.name == '_resync_cold_forearms')
        stage = Usd.Stage.CreateInMemory()
        paths = ['/World/Robots/left/link3/Visual/link3',
                 '/World/Robots/right/link3/Visual/link3_001']
        elbow = UsdGeom.Mesh.Define(stage, '/World/Robots/left/link2/Visual/link2').GetPrim()
        for p in paths:
            UsdGeom.Mesh.Define(stage, p)
        source = stage.GetRootLayer().ExportToString()
        stage.SetEditTarget(stage.GetSessionLayer())

        for fail in (True, False):
            def render(**kwargs):
                self.assertTrue(kwargs['wait_for_render'] and kwargs['pause_timeline'])
                self.assertEqual(kwargs['delta_time'], 0.)
                self.assertTrue(elbow.IsActive())
                self.assertTrue(all(not stage.GetPrimAtPath(p).IsActive() for p in paths))
                if fail:
                    raise RuntimeError('capture failed')

            step = Mock(side_effect=render)
            ns = {'rep': SimpleNamespace(orchestrator=SimpleNamespace(step=step)), 'app': Mock()}
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), ns)
            worker = SimpleNamespace(stage=stage, rt_subframes=4, _cold_geometry=True)
            if fail:
                with self.assertRaisesRegex(RuntimeError, 'capture failed'):
                    ns[method.name](worker)
            else:
                ns[method.name](worker)
            step.assert_called_once()
            self.assertEqual(worker._cold_geometry, fail)
            self.assertEqual(stage.GetRootLayer().ExportToString(), source)
            for p in paths:
                prim = stage.GetPrimAtPath(p)
                self.assertTrue(prim.IsActive())
                self.assertFalse(prim.HasAuthoredActive())
