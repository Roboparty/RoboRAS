"""Read immutable capture JSON after a verified server-to-server relocation."""
from pathlib import Path
from ..io import read, sha256


def load_capture(root):
    root=Path(root).resolve()
    data=read(root/'capture.json')
    receipt=root/'relocation.json'
    if not receipt.exists(): return data
    relocation=read(receipt)
    if relocation.get('schema')!='ras/capture-relocation/1':
        raise ValueError('Unsupported capture relocation receipt')
    if relocation['source_capture_sha256']!=sha256(root/'capture.json'):
        raise ValueError('Relocated capture SHA mismatch')
    manifest=(root/relocation['file_manifest']).resolve()
    if sha256(manifest)!=relocation['source_manifest_sha256']:
        raise ValueError('Relocated file manifest SHA mismatch')
    inventory=read(manifest)
    if inventory['source_root']!=relocation['source_root']:
        raise ValueError('Relocated source root differs from file manifest')
    files={row['path']:row for row in inventory['files']}
    original=Path(relocation['source_root'])
    verified={}
    for record in data['records']:
        folder=record.get('directory','')
        for frame in record.get('frames',[]):
            for key in ('image','depth'):
                if not frame.get(key): continue
                raw=Path(frame[key])
                relative=raw.relative_to(original) if raw.is_absolute() else Path(folder)/raw
                path=(root/relative).resolve()
                if not path.is_relative_to(root): raise ValueError('Relocated frame escapes capture root')
                expected=files[relative.as_posix()]
                if path not in verified:
                    if path.stat().st_size!=expected['bytes'] or sha256(path)!=expected['sha256']:
                        raise ValueError('Relocated frame SHA mismatch: '+relative.as_posix())
                    verified[path]=True
                frame.setdefault('source_paths',{})[key]=frame[key]
                frame[key]=str(path)
                frame[key+'_sha256']=expected['sha256']
        record['directory']='.'
    data['relocation_provenance']={'receipt_sha256':sha256(receipt),
        'source_manifest_sha256':relocation['source_manifest_sha256'],'verified_files':len(verified)}
    return data
