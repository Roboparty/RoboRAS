"""Select bottle/basket assets without changing calibrated robot or cameras."""
from pathlib import Path
import argparse,json,os
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf

ROOT=Path(__file__).resolve().parent
def collision_points(stage,path):
    points=[];cache=UsdGeom.XformCache()
    for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
            v=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),float)
            T=np.asarray(cache.GetLocalToWorldTransform(p),float)
            projected=np.einsum('ni,ij->nj',np.c_[v,np.ones(len(v))],T)[:,:3]
            if not np.isfinite(projected).all():raise ValueError('Non-finite collision geometry: '+str(p.GetPath()))
            points.append(projected)
    if not points:raise ValueError('Missing mesh collision geometry: '+path)
    return np.concatenate(points)

def select(recipe='B001',layout_index=0,skus=None,basket=None):
    config=json.loads((ROOT/'tasks.json').read_text());r=config['recipes'][recipe]
    if not 0<=layout_index<len(r['grasp_layouts']):raise ValueError('Invalid layout index')
    ids=r['skus'] if skus is None else skus
    catalog={row['model_id']:row for row in json.loads((ROOT/'assets/bottles/catalog.json').read_text())['models']}
    if len(ids)!=len(r['skus']) or len(ids)!=len(set(ids)) or not all(i in catalog for i in ids):raise ValueError('Select distinct catalog SKUs matching the recipe bottle count')
    basket=basket or ('shallow' if len(ids)==2 else 'deep')
    base=Usd.Stage.Open(str(ROOT/'scene.usdc'));table=collision_points(base,'/World/Colliders/RealAlignedTable');top=float(table[:,2].max())
    tmp=ROOT/'layers/task-next.usda'
    if tmp.exists():tmp.unlink()
    stage=Usd.Stage.CreateNew(str(tmp));UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.Xform.Define(stage,'/World');UsdGeom.Xform.Define(stage,'/World/Objects')
    def place(path,asset,xy,bottle):
        xf=UsdGeom.Xform.Define(stage,path);xf.GetPrim().GetReferences().AddReference('../assets/'+asset)
        xf.ClearXformOpOrder();xf.SetResetXformStack(True);op=xf.AddTranslateOp();op.Set(Gf.Vec3d(*xy,top))
        if bottle:xf.AddRotateXOp().Set(90.)
        points=collision_points(stage,path);z=2*top-float(points[:,2].min());op.Set(Gf.Vec3d(*xy,z))
        points=collision_points(stage,path)
        if np.any(points.min(0)[:2]<table.min(0)[:2]+.02) or np.any(points.max(0)[:2]>table.max(0)[:2]-.02):raise ValueError('Object extends beyond tabletop: '+path)
        return {'prim':path,'asset':asset,'position_m':[*xy,z],'bounds_m':[points.min(0).tolist(),points.max(0).tolist()]}
    objects=[]
    for ordinal,sku in enumerate(ids):
        xy=r['grasp_layouts'][layout_index][str(r['skus'][ordinal])]['xy_m']
        objects.append(place('/World/Objects/Bottle_'+str(sku),'bottles/'+catalog[sku]['path'],xy,True))
    objects.append(place('/World/Objects/basket','baskets/bin_'+basket+'.usdc',[0.,-.19],False))
    for i,a in enumerate(objects):
        for b in objects[i+1:]:
            aa=np.array(a['bounds_m']);bb=np.array(b['bounds_m'])
            if not np.any((aa[1,:2]<bb[0,:2])|(aa[0,:2]>bb[1,:2])):raise ValueError('Initial task objects overlap')
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'));stage.GetRootLayer().Save()
    del stage
    os.replace(tmp,ROOT/'layers/task.usda')
    result={'recipe':recipe,'layout_index':layout_index,'skus':ids,'basket':basket,'table_top_z_m':top,'objects':objects,'mass_policy':'Original asset mass/inertia; no half-mass override','robot_camera_parameters_changed':False}
    (ROOT/'task_state.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,ensure_ascii=False))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recipe',default='B001',choices=['B%03d'%i for i in range(1,11)]);p.add_argument('--layout-index',default=0,type=int);p.add_argument('--skus',type=int,nargs='+');p.add_argument('--basket',choices=['shallow','deep']);a=p.parse_args();select(a.recipe,a.layout_index,a.skus,a.basket)
