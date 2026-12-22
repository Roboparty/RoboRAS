"""Pinned-package feedback replay and posture-dependent camera update; no hardware IO."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

PIN = '121323e790737cf4c8b1f5f2d63228c5e4614a7106ef9b1298b9f60bc76d495f'
CV_TO_GL = np.diag([1., -1., -1., 1.])

def pose(v):
    T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(np.asarray(v)[:3]).as_matrix();T[:3,3]=np.asarray(v)[3:]
    return T

def world(stage, path):
    return np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

def set_world(stage, path, desired):
    prim=stage.GetPrimAtPath(path);xf=UsdGeom.Xformable(prim)
    local=np.linalg.inv(world(stage,str(prim.GetParent().GetPath())))@desired
    op=xf.GetPrim().GetAttribute('xformOp:transform:packageRuntime')
    op=UsdGeom.XformOp(op) if op else xf.AddTransformOp(opSuffix='packageRuntime')
    op.Set(Gf.Matrix4d(local.T.tolist()));xf.SetXformOpOrder([op])

def joint_frame(joint, i):
    T=np.eye(4);T[:3,3]=getattr(joint,f'GetLocalPos{i}Attr')().Get()
    q=getattr(joint,f'GetLocalRot{i}Attr')().Get()
    T[:3,:3]=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
    return T

class PackageRuntime:
    def __init__(self, stage, root, *, allow_unaccepted=False):
        self.stage,self.root=stage,Path(root)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        if not allow_unaccepted:raise ValueError('Candidate requires --allow-unaccepted')
        for name,digest in self.manifest['calibration_files'].items():
            p=self.root/name
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('Calibration checksum mismatch: '+name)
        src_manifest = self.root / 'calibration/source-manifest.json'
        want_src_sha = self.manifest.get('source_manifest_sha256')
        if src_manifest.is_file() and want_src_sha and hashlib.sha256(src_manifest.read_bytes()).hexdigest() != want_src_sha:
            raise ValueError('Wrong source calibration manifest')
        self.model=json.loads((self.root/'calibration/runtime_model.json').read_text())
        correction_path=self.root/'calibration/correction.json'
        # 2026-11-27 rebind: correction.json is the r5 record solved against the 11-25 package (1fb90d53...).
        # Its 'arms' camera/chain candidate is NOT applied to this package. The file is kept byte-identical
        # only for the r5 finger records read by code/gripper_geometry.restore_finger_assembly.
        self.r5_camera_chain_candidate_applied=False
        # Wrist Brown model = package K plus the fitted k1,k2,k3 of the selected solve (measurement.intrinsic_delta[4:7]),
        # the same rule that produced the r5 K/D on 11-25. Real-robot inference does not undistort.
        for side in ('left','right'):
            m=self.model['layer_frozen']['arms'][side]['measurement']['intrinsic_delta']
            self.model['layer_frozen']['intrinsics'][side]['D']=[float(m[4]),float(m[5]),0.,0.,float(m[6])]
        self.assembly=json.loads((self.root/'assembly.json').read_text())
        self.N=np.array(self.assembly['profile']['to_nominal']);self.Ninv=np.linalg.inv(self.N)
        self.cameras=json.loads((self.root/'cameras.json').read_text())
        for row in self.cameras.values():
            row['native']=self.model['layer_frozen']['intrinsics'][row['source']]
            native=row['native'];K=np.asarray(native['K']);D=list(native['D'])
            row['optical_model']=dict(model='OpenCvPinhole',cx=float(K[0,2]),cy=float(K[1,2]),fx=float(K[0,0]),fy=float(K[1,1]),D=D+[0.]*(12-len(D)),resolution=[native['width'],native['height']],source=('Pinned 2026-12-04 package MODEL K plus fitted k1,k2,k3' if row['source'] in ('left','right') else 'Pinned 2026-12-04 package MODEL'))
        self.gripper=json.loads((self.root/'calibration/gripper.json').read_text())

    def physical_angles(self,side,q):
        q=np.asarray(q,float).copy()
        if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Six finite feedback angles required')
        p=self.model['layer_frozen']['arms'][side];x=np.array(p['x']);d=p['layout']
        if 'gravity' in d:
            g=x[slice(*d['gravity'])];q[1]+=g[0]*np.sin(q[1]);q[2]+=g[1]*np.sin(q[1]+q[2])
        if 'zero' in d:q[self.model['zero_indices'][side]]+=x[slice(*d['zero'])]
        b=self.model['baseline']['arms'][side];a=q+np.array(b['offset'])
        a[1]+=b['posture'][0]*np.sin(a[1]);a[2]+=b['posture'][1]*np.sin(a[1]+a[2])
        return a

    def predict_links(self,side,q):
        a=self.physical_angles(side,q)
        T=np.array(self.model['candidate_bases'][side]);links=[T.copy()]
        for O,j,v in zip(self.model['candidate_origins'][side],self.model['baseline']['joints'][side],a):
            U=np.eye(4);U[:3,:3]=Rotation.from_rotvec(v*np.array(j['axis'])).as_matrix()
            T=T@np.array(O)@U;links.append(T.copy())
        return [self.N@T for T in links]

    def camera_from_link(self,side,link_world):
        p=self.model['layer_frozen']['arms'][side]
        mount=np.array(p['T_link_camera']);camera=link_world@mount
        if 'bracket' in p['layout']:
            link_solver=self.Ninv@link_world
            gravity=link_solver[:3,:3].T@np.array([0.,0.,-1.])
            coefficients=np.array(p['x'])[slice(*p['layout']['bracket'])].reshape(3,6)
            flex=(gravity-np.array(p['gravity_center']))@coefficients
            camera=camera@pose(flex)
        return camera

    def update_cameras(self):
        for side in ('left','right'):
            link=world(self.stage,f'/World/Robots/{side}/link6')
            set_world(self.stage,self.cameras[side+'_wrist']['path'],self.camera_from_link(side,link)@CV_TO_GL)

    def slides(self,side,width_mm,branch='up'):
        if not np.isfinite(width_mm) or not 0<=width_mm<=70 or branch not in ('up','down'):raise ValueError('Invalid encoder feedback')
        result=[]
        for name,sign in [('link7',1),('link8',-1)]:
            m=self.gripper['arms'][side]['mapping_mm'][name][branch]
            value=np.interp(width_mm/1000,m['input_m'],m['output_m']) if isinstance(m,dict) else np.polynomial.polynomial.polyval(width_mm,m)/1000
            result.append(sign*float(value))
        return result

    def apply_feedback(self,side,q,width_mm,branch='up'):
        """Set an observed state for replay; encoder feedback is not a motor command."""
        root=f'/World/Robots/{side}'
        for name,T in zip(['base_link']+[f'link{i}' for i in range(1,7)],self.predict_links(side,q)):
            set_world(self.stage,root+'/'+name,T)
        slides=self.slides(side,width_mm,branch)
        for name,value in [('joint6_to_gripper_base',None),('joint7',slides[0]),('joint8',slides[1])]:
            joint=UsdPhysics.Joint(self.stage.GetPrimAtPath(root+'/Joints/'+name))
            parent=str(joint.GetBody0Rel().GetTargets()[0]);child=str(joint.GetBody1Rel().GetTargets()[0]);U=np.eye(4)
            if value is not None:
                axis=np.eye(3)['XYZ'.index(joint.GetPrim().GetAttribute('physics:axis').Get())];U[:3,3]=axis*value
            set_world(self.stage,child,world(self.stage,parent)@joint_frame(joint,0)@U@np.linalg.inv(joint_frame(joint,1)))
        for i in range(1,9):
            prim=self.stage.GetPrimAtPath(root+f'/Joints/joint{i}');joint=UsdPhysics.Joint(prim)
            parent=str(joint.GetBody0Rel().GetTargets()[0]);child=str(joint.GetBody1Rel().GetTargets()[0])
            axis=np.eye(3)['XYZ'.index(prim.GetAttribute('physics:axis').Get())]
            delta=np.linalg.inv(world(self.stage,parent)@joint_frame(joint,0))@world(self.stage,child)@joint_frame(joint,1)
            value=float(np.dot(Rotation.from_matrix(delta[:3,:3]).as_rotvec(),axis)) if i<=6 else float(np.dot(delta[:3,3],axis))
            target=float(np.degrees(value)) if i<=6 else value
            if target<prim.GetAttribute('physics:lowerLimit').Get()-1e-4 or target>prim.GetAttribute('physics:upperLimit').Get()+1e-4:raise ValueError('Feedback outside authored joint limits')
            UsdPhysics.DriveAPI(prim,'angular' if i<=6 else 'linear').GetTargetPositionAttr().Set(target)
        self.update_cameras()
        self.stage.GetPrimAtPath(root).CreateAttribute('ras:feedbackQ',Sdf.ValueTypeNames.DoubleArray).Set(list(map(float,q)))
