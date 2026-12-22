"""Audit a randomized episode with the selected package's original exporter."""
import argparse
import json
from pathlib import Path
from types import FunctionType

import h5py
import numpy as np
import export_and_audit_111data as frozen
from roboras_full_dr import sample

_standard = frozen.validate_standard_readback


def validate(root, domain, split, case):
    rec = case.get('roboras_dr')
    if rec is None:
        return _standard(root, domain, split, case)
    ep = root/'episode'
    draw = sample(case['seed'], rec['calib_group'], case['skus'])
    if any(rec[k] != v for k,v in draw.items()) or frozen.read(ep/'roboras_dr.json') != rec:
        raise ValueError('Full calibration draw does not replay')
    reports = {k:frozen.read(ep/(k+'.json')) for k in ('roboras_dr_readback','roboras_dr_render_readback')}
    hdf = root/'raw-episode.hdf5'
    with h5py.File(hdf if hdf.exists() else root/'episode.hdf5','r') as f:
        for k,v in dict(roboras_dr=rec, **reports).items():
            if json.loads(f.attrs[k]) != v:
                raise ValueError('Raw HDF5 calibration differs: '+k)
    alignment = frozen.read(ep/'alignment_control.json')
    models = alignment['models']
    readback = reports['roboras_dr_readback']['controllers']
    by_id = {}
    for side, record in models.items():
        params = record['model']['parameters']
        expected = frozen.effective_a_parameters(params)
        spec = draw['arms'][side]['controller']
        for name,key,attr in (('delay_s','delay_delta_s','delay'),('max_velocity','vmax_scale','vmax'),
                              ('max_acceleration','amax_scale','amax'),('tau_fast_s','tau_fast_scale','fast'),
                              ('tau_slow_s','tau_slow_scale','slow')):
            nominal = np.broadcast_to(expected[name],(6,))
            delta = np.asarray(spec[key])
            value = np.maximum(0, nominal+delta) if attr=='delay' else nominal*delta
            np.testing.assert_allclose(readback[side]['nominal'][attr],nominal,rtol=0,atol=1e-12)
            np.testing.assert_allclose(readback[side]['effective'][attr],value,rtol=0,atol=1e-12)
            expected[name] = value.tolist()
        by_id[id(params)] = expected
    # The frozen verifier separately authenticates both source model files. Bind its
    # sole nominal-only expectation to the same side's independently replayed draw.
    def read(p):
        return alignment if p == ep/'alignment_control.json' else frozen.read(p)
    scope = dict(_standard.__globals__, read=read, effective_a_parameters=lambda p:by_id[id(p)])
    return FunctionType(_standard.__code__,scope)(root,domain,split,case)


ATTRS = ('roboras_dr','roboras_dr_readback','roboras_dr_render_readback')


def export_with_attrs(exporter, attempt, dest, split, release):
    with h5py.File(attempt/'raw-episode.hdf5','r') as raw:
        attrs = {k:raw.attrs[k] for k in ATTRS}

    class ExportH5:
        def __getattr__(self, key):
            return getattr(h5py,key)
        def File(self, path, mode, *args, **kwargs):
            handle = h5py.File(path,mode,*args,**kwargs)
            if mode=='w' and Path(path).name=='episode.hdf5':
                handle.attrs.update(attrs)
            return handle

    fn = exporter.export_episode
    # Install attributes at creation, before the exporter hashes and publishes the file.
    return FunctionType(fn.__code__,dict(fn.__globals__,h5py=ExportH5()))(attempt,dest,split,release)


def verify_export_attrs(dest):
    with h5py.File(dest/'episode.hdf5','r') as data, h5py.File(dest/'raw/episode.hdf5','r') as raw:
        for key in ATTRS:
            if json.loads(data.attrs[key]) != json.loads(raw.attrs[key]):
                raise ValueError('Exported HDF5 calibration differs: '+key)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=('export','audit'))
    p.add_argument('--recovery',action='store_true')
    p.add_argument('--attempt',type=Path)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--release-manifest',type=Path,required=True)
    p.add_argument('--split',choices=frozen.SPLITS)
    args = p.parse_args()
    # One dedicated exporter subprocess per episode, including its replay audit.
    frozen.validate_standard_readback = validate
    if args.recovery:
        import recovery_export as exporter
    else:
        exporter = frozen
    release = frozen.release_metadata_from_manifest(args.release_manifest)
    if args.action == 'export':
        out = export_with_attrs(exporter,args.attempt,args.dest,args.split,release)
    else:
        out = exporter.audit_episode(args.dest,expected_release=release)
    verify_export_attrs(args.dest)
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
