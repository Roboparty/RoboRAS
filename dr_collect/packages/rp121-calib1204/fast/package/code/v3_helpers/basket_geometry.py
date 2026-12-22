"""Horizontal cross-sections of the actual RP basket collision mesh, in metres."""
import numpy as np
from pxr import UsdGeom,UsdPhysics

def sections(stage,root,center,floor,collision_child="Shell"):
    mesh=UsdGeom.Mesh(stage.GetPrimAtPath(root+'/'+collision_child))
    if not mesh or not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError('Expected the registered basket collision shell')
    vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    world=np.c_[vertices,np.ones(len(vertices))]@np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    coords=world[:,:3].copy();coords[:,:2]-=np.asarray(center)
    idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());cnt=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    if np.all(cnt==3):faces=idx.reshape(-1,3)
    else:
        faces=[];start=0
        for size in cnt:
            face=idx[start:start+size];start+=size
            faces.extend([[face[0],face[i],face[i+1]] for i in range(1,size-1)])
        faces=np.array(faces)
    tri=coords[faces];rim=float(coords[:,2].max())
    heights=np.linspace(floor+.0001,rim-.002,int(np.ceil((rim-floor)/.002))+1)
    angles=np.linspace(0,2*np.pi,360,endpoint=False);rays=np.stack((np.cos(angles),np.sin(angles)),axis=1)
    rows=[]
    for h in heights:
        sliced=tri[(tri[:,:,2].min(axis=1)<=h)&(tri[:,:,2].max(axis=1)>h)]
        nxt=np.roll(sliced,-1,axis=1)
        usable=(sliced[:,:,2]>h)!=(nxt[:,:,2]>h)
        aa=sliced[usable];bb=nxt[usable]
        pts=aa[:,:2]+(bb[:,:2]-aa[:,:2])*((h-aa[:,2])/(bb[:,2]-aa[:,2]))[:,None]
        lines=pts.reshape(-1,2,2)
        lo=lines[:,0];edge=lines[:,1]-lo
        den=rays[:,0,None]*edge[:,1]-rays[:,1,None]*edge[:,0]
        with np.errstate(divide='ignore',invalid='ignore'):
            t=(lo[:,0]*edge[:,1]-lo[:,1]*edge[:,0])[None,:]/den
            u=(lo[:,0]*rays[:,1,None]-lo[:,1]*rays[:,0,None])/den
        hits=np.where((t>0)&(u>=-1e-10)&(u<=1.+1e-10),t,np.inf).min(axis=1)
        rows.append(hits)
    radii=np.array(rows)
    missing=~np.isfinite(radii)
    # The authentic shell has handhold openings on the upper short sides.
    # Close each gap with the more restrictive real wall immediately below or
    # above it. Open handles must never be treated as unlimited basket width.
    for k in np.flatnonzero(missing.any(axis=0)):
        valid=np.flatnonzero(~missing[:,k])
        if not len(valid) or valid[0]!=0 or valid[-1]!=len(heights)-1:
            raise ValueError('Unbounded basket opening')
        for i in np.flatnonzero(missing[:,k]):
            j=np.searchsorted(valid,i);radii[i,k]=min(radii[valid[j-1],k],radii[valid[j],k])
    if not np.isfinite(radii).all() or np.min(radii)<.035 or np.max(radii)>.25:
        raise ValueError('Incomplete or ambiguous basket surface cross-sections')
    return heights,radii,rim

def minimum_clearance(points,center,profile):
    heights,radii,_=profile
    xy=points[:,:2]-np.asarray(center)
    norm=np.linalg.norm(xy,axis=1)
    sectors=(np.arctan2(xy[:,1],xy[:,0])%(2*np.pi))*radii.shape[1]/(2*np.pi)
    s0=np.floor(sectors).astype(int)%radii.shape[1];s1=(s0+1)%radii.shape[1]
    h1=np.searchsorted(heights,points[:,2]);h0=np.clip(h1-1,0,len(heights)-1);h1=np.clip(h1,0,len(heights)-1)
    # Use the restricting adjacent slices/sectors, including a further 0.5 mm guard.
    bound=np.min(np.stack([radii[h,s] for h in (h0,h1) for s in (s0,s1)]),axis=0)
    return float(np.min(bound-norm)-.0005)
