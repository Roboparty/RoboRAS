"""Bake deterministic train-only RGB transforms into an audited 111data release."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import h5py
import numpy as np
from spec_physics import dump

CAMS=('head_camera','left_camera','right_camera')
def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def seedof(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts,separators=(',',':')).encode()).digest()[:8],'big')
def params(name,slot,seed):
    s=seedof(name,slot,seed);r=np.random.default_rng(s)
    return dict(dataset=name,slot=slot,seed=seed,transform_seed=s,gain=r.uniform(.78,1.25),
                contrast=r.uniform(.82,1.22),sat=r.uniform(.8,1.25),r_g_b=r.uniform(.9,1.12,3).tolist(),
                blur_sigma=r.uniform(.3,.9) if r.random()<.35 else 0.,sigma_u8=r.uniform(1.5,5),
                shift_xy=r.integers(-4,5,2).tolist(),noise='fixed per camera',jpeg_quality=94)

def transform(p,cam,shape):
    h,w,_=shape; dx,dy=p['shift_xy']
    xs=cv2.borderInterpolate
    yi=np.array([xs(y-dy,h,cv2.BORDER_REFLECT_101) for y in range(h)],np.intp)
    xi=np.array([xs(x-dx,w,cv2.BORDER_REFLECT_101) for x in range(w)],np.intp)
    noise=np.random.default_rng(seedof(p['transform_seed'],cam)).normal(0,p['sigma_u8'],shape).round().astype(np.int16)
    # OpenCV decodes JPEG as BGR. Compose saturation and exposure as one color matrix.
    m=(p['sat']*np.eye(3)+(1-p['sat'])*np.tile([.114,.587,.299],(3,1)))
    gains=np.array(p['r_g_b'][::-1])*p['gain']
    m=np.column_stack((m*p['contrast']*gains[:,None],127.5*(1-p['contrast'])*gains)).astype('f4')
    def apply(blob):
        bgr=cv2.imdecode(blob,cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape!=shape: raise ValueError('JPEG geometry')
        img=cv2.transform(bgr,m)
        if p['blur_sigma']: img=cv2.GaussianBlur(img,(0,0),p['blur_sigma'])
        if dx or dy: img=img[yi[:,None],xi]
        img=cv2.add(img,noise,dtype=cv2.CV_8U)
        ok,encoded=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,p['jpeg_quality']])
        if not ok:raise ValueError('JPEG encode')
        return encoded.ravel()
    return apply

def schema_check(f,g):
    keys=[];keys2=[];f.visit(keys.append);g.visit(keys2.append)
    assert keys==keys2
    for k in ['',*keys]:
        a,b=(f,g) if not k else (f[k],g[k])
        assert set(a.attrs)==set(b.attrs)
        for attr in a.attrs: np.testing.assert_array_equal(a.attrs[attr],b.attrs[attr])
        if isinstance(a,h5py.Dataset):
            assert (a.dtype,a.dtype.metadata,a.shape,a.compression,a.chunks)==(b.dtype,b.dtype.metadata,b.shape,b.compression,b.chunks),k
            if not k.endswith('/rgb'): np.testing.assert_array_equal(a[()],b[()])

def one(source,dest,name):
    cv2.setNumThreads(1)
    m=read(source/'COMPLETE.json')
    slot=m.get('dataset_slot',0);seed=m['scene_seed']
    p=params(name,slot,seed)
    if dest.exists():
        assert read(dest/'aug_2d_meta.json')==p and sha(dest/'episode.hdf5')==read(dest/'COMPLETE.json')['episode_sha256']
        return read(dest/'COMPLETE.json')['episode_sha256']
    tmp=Path(tempfile.mkdtemp(prefix='.'+dest.name+'-',dir=dest.parent))
    # Only these specific files become writable; never open a hardlinked source in write mode.
    private={'episode.hdf5','metadata.json','COMPLETE.json',*(f'goal_{c}.png' for c in CAMS)}
    for child in source.iterdir():
        dst=tmp/child.name
        if child.is_dir(): shutil.copytree(child,dst,copy_function=os.link)
        elif child.name=='episode.hdf5':shutil.copy2(child,dst)
        elif child.name not in private:os.link(child,dst)
    sig={}
    with h5py.File(source/'episode.hdf5') as f,h5py.File(tmp/'episode.hdf5','r+') as g:
        for cam in CAMS:
            k=f'observation/{cam}/rgb';goal=f'goal/{cam}/rgb'
            fun=transform(p,cam,f[goal].shape)
            expected=hashlib.sha256()
            for j,blob in enumerate(f[k][:]):
                encoded=fun(blob)
                expected.update(encoded)
                g[k][j]=encoded
            rgb=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
            # Fresh LZF chunks: replacing an already filtered incompressible chunk in-place
            # can leave the old filter mask. Keep the source DCPL and assign the goal once.
            del g[goal]
            q=g.create_dataset_like(goal,f[goal])
            for attr in f[goal].attrs:q.attrs[attr]=f[goal].attrs[attr]
            q[...]=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
            assert cv2.imwrite(str(tmp/f'goal_{cam}.png'),rgb)
            sig[cam]=expected.hexdigest()
    with h5py.File(source/'episode.hdf5') as f,h5py.File(tmp/'episode.hdf5') as g:
        schema_check(f,g)
        for cam in CAMS:
            d=hashlib.sha256();key=f'observation/{cam}/rgb'
            for blob in g[key][:]: d.update(blob)
            assert d.hexdigest()==sig[cam]
            np.testing.assert_array_equal(cv2.imread(str(tmp/f'goal_{cam}.png'))[:,:,::-1],g[f'goal/{cam}/rgb'][:])
    dump(tmp/'aug_2d_meta.json',p)
    hashes=m.pop('artifact_sha256')
    for n in ('episode.hdf5','aug_2d_meta.json',*(f'goal_{c}.png' for c in CAMS)): hashes[n]=sha(tmp/n)
    m.update(export_contract='ras-standard-train-2d/v1',parent_export_contract=m['export_contract'],
             parent_episode_sha256=m['episode_sha256'],episode_sha256=hashes['episode.hdf5'],
             parent_complete_sha256=sha(source/'COMPLETE.json'),aug_2d=True,augmented_jpeg_sha256=sig,
             review_video_content='unaugmented physical replay')
    dump(tmp/'metadata.json',m);hashes['metadata.json']=sha(tmp/'metadata.json')
    dump(tmp/'COMPLETE.json',dict(m,artifact_sha256=hashes))
    tmp.rename(dest);return m['episode_sha256']

def bake(src,dest,workers):
    summary=read(src/'AUDIT_SUMMARY.json');assert summary['passed']==650
    stage=dest.parent/'_meta'/('baking_'+dest.name)
    stage.mkdir(exist_ok=True);(stage/'train').mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.name in ('train','AUDIT_SUMMARY.json','episode_audits.json'): continue
        t=stage/p.name
        if p.is_dir(): shutil.copytree(p,t,copy_function=lambda a,b: b if os.path.exists(b) and os.path.samefile(a,b) else os.link(a,b),dirs_exist_ok=True)
        elif not t.exists():os.link(p,t)
    train=sorted((src/'train').iterdir());assert len(train)==500
    with ProcessPoolExecutor(workers) as pool:
        hashes=list(pool.map(one,train,[stage/'train'/p.name for p in train],[dest.name]*len(train)))
    rows=read(src/'episode_audits.json');assert len(rows)==650
    for r in rows:
        ep=stage/r['relative']; orig=src/r['relative']; tr=ep.parent.name=='train'
        assert (ep/'aug_2d_meta.json').exists()==tr
        if tr: r['episode_sha256']=hashes[int(ep.name)]
        else: assert (ep/'episode.hdf5').samefile(orig/'episode.hdf5') and (ep/'COMPLETE.json').samefile(orig/'COMPLETE.json')
        r['aug_2d']=tr
    dump(stage/'episode_audits.json',rows)
    dump(stage/'AUDIT_SUMMARY.json',dict(summary,parent=str(src),dataset=dest.name,train_augmented=500,
          heldout_original=150,episode_audits_sha256=sha(stage/'episode_audits.json')))
    assert not dest.exists()
    stage.rename(dest)
    print('BAKED',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--workers',type=int,default=16);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.smoke: print(one(a.source,a.dest,'smoke-2d'),flush=True)
    else:bake(a.source,a.dest,a.workers)
