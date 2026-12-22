"""Trigger state on the 60 ms policy clock. Distances in metres."""
from collections import deque
import numpy as np

def sweep_clear(tcp_points, obstacles, target, grasp, approach, clearance=.015):
    """Polyline capsule test; exempt only the aligned, open approach to the target."""
    points = np.asarray(tcp_points)
    for p,q in zip(points[:-1],points[1:]):
        v = q-p
        for ident,center,r in obstacles:
            t=np.clip(np.dot(center-p,v)/max(np.dot(v,v),1e-18),0,1)
            near=p+t*v
            if np.linalg.norm(near-center)>=r+clearance: continue
            if ident==target:
                ds = (grasp-np.stack((p,q))) @ approach
                lateral = grasp-np.stack((p,q))-ds[:,None]*approach
                if np.all((ds>=0)&(ds<=.18)) and np.linalg.norm(lateral,axis=1).max()<=.015:
                    continue
            return False
    return True

class Trigger:
    def __init__(self):
        self.history=deque(maxlen=34)
        self.air=False
        self.stable=0
        self.contacts=None

    def update(self, step, *, remaining, locks, contact, airborne, speeds, tilt, shift, target,
               measured, commanded, distance, at_limit=False,inside=None):
        rem=list(remaining)
        if not rem: return None
        contact=np.asarray(contact,bool)   # [object, arm, finger]
        touching=contact.any(axis=(1,2))
        if self.contacts is None: self.contacts=np.zeros(len(touching),int)
        self.contacts=np.where(touching,self.contacts+1,0)
        if any(locks) or np.any(self.contacts[rem]>=8) or np.any(np.asarray(airborne)[rem]):
            self.air=True
            self.stable=0
            self.history.clear()
            return 'discarded_midair_hold' if at_limit else None
        if self.air:
            self.stable=self.stable+1 if np.max(np.asarray(speeds)[rem])<.05 else 0
            if self.stable<4: return 'discarded_midair_hold' if at_limit else None
            self.air=False
        outside=[i for i in rem if inside is None or not inside[i]]
        if not outside:
            self.history.clear()
            return None
        if np.max(np.asarray(tilt)[outside])>=8: return 'discarded_tipped'
        if measured<.015 and commanded<.030 and not contact[target].all(axis=-1).any():
            return 'empty_grasp'
        if shift[target]>.010 or tilt[target]>5 or any(shift[j]>.003 for j in outside if j!=target):
            return 'displaced'
        self.history.append((tuple(outside),distance))
        if step>=20 and len(self.history)==34 and self.history[0][0]==tuple(outside) and self.history[0][1]-distance<.005:
            return 'no_progress'
        return None
