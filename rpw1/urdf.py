import numpy as np, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
def rpy2R(r): return R.from_euler('xyz', r).as_matrix()   # URDF: Rz(y) Ry(p) Rx(r) == extrinsic xyz
def T_of(xyz, rpy):
    T = np.eye(4); T[:3, :3] = rpy2R(rpy); T[:3, 3] = xyz; return T
def load(path):
    root = ET.parse(path).getroot(); J = {}
    for j in root.findall('joint'):
        o = j.find('origin'); ax = j.find('axis')
        xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
        rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
        J[j.find('child').get('link')] = dict(name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'),
            xyz=np.array(xyz), rpy=np.array(rpy), O=T_of(xyz, rpy), axis=np.array([float(v) for v in ax.get('xyz').split()]) if ax is not None else np.zeros(3))
    return J
def chain(J, link, root='base_link'):
    out = []
    while link != root:
        j = J[link]; out.append(j); link = j['parent']
    return out[::-1]
def fk(ch, q, origins=None):
    T = np.eye(4)
    for k, j in enumerate(ch):
        O = j['O'] if origins is None else origins[k]
        T = T @ O
        if j['type'] == 'revolute':
            U = np.eye(4); U[:3, :3] = R.from_rotvec(j['axis']*q[j['name']]).as_matrix(); T = T @ U
    return T
