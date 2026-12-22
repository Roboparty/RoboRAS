"""Measure mount/finger constraints from actual rigid-body transforms."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


class GripperConstraints:
    def __init__(self, stage, body_paths):
        from package_runtime import joint_frame
        self.stage = stage
        self.joints, self.meshes = [], []
        self.samples = 0
        self.stats, self.mesh_stats = {}, {}
        self.initial_mesh = {}
        for side in ('left', 'right'):
            root = f'/World/Robots/{side}/'
            for name in ('joint6_to_gripper_base', 'joint7', 'joint8'):
                prim = stage.GetPrimAtPath(root + 'Joints/' + name)
                joint = UsdPhysics.Joint(prim)
                p, c = [body_paths.index(str(rel.GetTargets()[0])) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())]
                slide = prim.IsA(UsdPhysics.PrismaticJoint)
                axis = np.eye(3)['XYZ'.index(prim.GetAttribute('physics:axis').Get())] if slide else np.zeros(3)
                key = side + '/' + name
                self.joints.append((key, p, c, joint_frame(joint, 0), joint_frame(joint, 1), axis))
                self.stats[key] = {'kind': 'prismatic' if slide else 'fixed', 'max_forbidden_translation_mm': 0.0, 'max_forbidden_rotation_deg': 0.0}
            for name in ('gripper_base', 'link7', 'link8'):
                body = stage.GetPrimAtPath(root + name)
                for mesh in Usd.PrimRange(body):
                    if mesh.IsA(UsdGeom.Mesh):
                        key = str(mesh.GetPath())
                        self.meshes.append((key, body_paths.index(str(body.GetPath())), mesh))
                        self.mesh_stats[key] = {'max_body_relative_matrix_drift': 0.0}

    def update(self, world, cache=None):
        if not np.isfinite(world).all():
            raise ValueError('Nonfinite rigid-body transform during gripper audit')
        self.samples += 1
        for key, p, c, f0, f1, axis in self.joints:
            A, B = world[p].T @ f0, world[c].T @ f1
            delta = np.linalg.inv(A) @ B
            forbidden = delta[:3, 3] - axis * np.dot(delta[:3, 3], axis)
            row = self.stats[key]
            row['max_forbidden_translation_mm'] = max(row['max_forbidden_translation_mm'], float(np.linalg.norm(forbidden)*1000))
            angle = float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude()))
            row['max_forbidden_rotation_deg'] = max(row['max_forbidden_rotation_deg'], angle)
        if self.samples == 1 or self.samples % 15 == 0:
            cache = cache or UsdGeom.XformCache()
            for key, bi, mesh in self.meshes:
                relative = np.linalg.inv(world[bi].T) @ np.asarray(cache.GetLocalToWorldTransform(mesh), dtype=float).T
                initial = self.initial_mesh.setdefault(key, relative.copy())
                row = self.mesh_stats[key]
                row['max_body_relative_matrix_drift'] = max(row['max_body_relative_matrix_drift'], float(np.max(abs(relative-initial))))

    def report(self):
        passed = self.samples > 0 and all(r['max_forbidden_translation_mm'] <= .05 and r['max_forbidden_rotation_deg'] <= .1 for r in self.stats.values())
        passed = passed and all(r['max_body_relative_matrix_drift'] <= 1e-8 for r in self.mesh_stats.values())
        return {'schema': 'r6-gripper-constraints/1', 'samples': self.samples, 'passed': bool(passed),
                'coverage': 'initialization, settle and every physics tick; mesh transforms every 15 samples',
                'threshold_translation_mm': .05, 'threshold_rotation_deg': .1, 'threshold_mesh_matrix_drift': 1e-8,
                'joints': self.stats, 'meshes': self.mesh_stats}
