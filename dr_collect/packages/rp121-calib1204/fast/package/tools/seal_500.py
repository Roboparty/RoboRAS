"""Re-audit every assigned canonical episode; aggregate trusted node seals.

Node: --node-config CFG --node NAME --output NEW_DIRECTORY
Aggregate: --node-config CFG --aggregate SEAL... --output NEW_DIRECTORY
No sampling occurs. Aggregation validates trusted operational seals; it does
not claim to reopen remote HDF5 files. Hosts and absolute paths stay explicit.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_500 as collection
import collection_recovery as recovery
from release_contract import SAMPLE_IDENTITY


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def seal_digest(seal):
    return hashlib.sha256(canonical_json({k:v for k,v in seal.items() if k!='seal_sha256'})).hexdigest()


def topology(nodes):
    return collection.topology(nodes)


def assigned_slots(slots,nodes,node,node_slots=None):
    return collection.assigned_slots(slots,nodes,node,node_slots)


def validate_recipes(slots):
    require(len(slots)==500 and [s['slot'] for s in slots]==[f'H{i:03d}' for i in range(1,501)], 'Expected exact ordered H001..H500')
    require([s['number'] for s in slots]==list(range(1,501)), 'Slot numbering mismatch')
    require(sum(s['split']=='train' for s in slots)==400 and sum(s['split']=='evaluation' for s in slots)==100, 'Split distribution mismatch')
    require(sum(len(s['skus'])==2 for s in slots)==250 and sum(len(s['skus'])==3 for s in slots)==250, 'Pair/triple distribution mismatch')


def validate_node(seal,slots,nodes,identity,node_slots=None):
    validate_recipes(slots);normalized=topology(nodes)
    assignment=collection.validated_assignment(slots,nodes,node_slots)
    require(seal.get('node_slots')==assignment, 'Node seal partition mismatch')
    require('node_slots' not in identity or identity['node_slots']==assignment, 'Identity partition mismatch')
    require(seal.get('schema')=='ras500-dense-node-audit-seal/1' and seal.get('passed') is True, 'Invalid node seal')
    require(seal.get('identity')==identity and seal.get('topology')==normalized and seal.get('recipes')==slots, 'Source acceptance/topology/recipe mismatch')
    require(seal.get('seal_sha256')==seal_digest(seal), 'Node seal checksum mismatch')
    node=next((n for n in normalized if n['name']==seal.get('node')),None)
    require(node is not None, 'Unknown seal node')
    root=Path(seal['root']);require(root.is_absolute() and '..' not in root.parts, 'Invalid node root')
    expected=assigned_slots(slots,nodes,node['name'],assignment)
    rows=seal.get('samples',[])
    require(seal.get('assigned_slots')==[s['slot'] for s in expected] and len(rows)==len(expected), 'Incomplete node assigned coverage')
    by_slot={r['slot']:r for r in rows}
    require(len(by_slot)==len(rows) and set(by_slot)=={s['slot'] for s in expected}, 'Duplicate/unassigned/missing node slot')
    for slot in expected:
        row=by_slot[slot['slot']]
        require(all(row.get(k)==v for k,v in slot.items()), 'Recipe mismatch')
        require(type(row.get('attempt')) is int and 1<=row['attempt']<=999 and row.get('seed')==collection.seed_for(slot['number'],row['attempt']), 'Invalid attempt seed')
        require(row.get('passed') is True, 'Failed audit')
        for key in ('episode_sha256','raw_episode_sha256','initial_state_sha256','audit_receipt_sha256','raw_inventory_sha256','complete_sha256'):
            require(collection.is_sha256(row.get(key)), 'Missing audit digest: '+key)
        require(isinstance(row.get('physical_episode_id'),str) and bool(row['physical_episode_id'].strip()), 'Missing/invalid physical episode identity')
        sample=identity['sample_identity']
        for key in SAMPLE_IDENTITY:
            require(row['seed' if key=='scene_seed' else key]!=sample[key], 'Acceptance sample reused: '+key)
        textures=row.get('used_texture_sha256')
        require(isinstance(textures,list) and all(collection.is_sha256(v) for v in textures)
                and textures==sorted(set(textures)) and len(textures)<=2
                and set(textures)<=set(identity['texture_sha256_by_split'][slot['split']]),
                'Invalid or wrong-pool used texture digests')
        path=root/'dataset/RoboRAS/bottle_in_basket'/slot['split']/slot['slot']
        require(row.get('dataset_host')==node['host'] and row.get('dataset_path')==str(path), 'Noncanonical host/path')
    return rows


def make_node_seal(node,root,rows,slots,nodes,identity,node_slots=None):
    assignment=collection.validated_assignment(slots,nodes,node_slots)
    seal=dict(node_slots=assignment,schema='ras500-dense-node-audit-seal/1',passed=True,node=node,root=str(root),identity=copy.deepcopy(identity),
              topology=topology(nodes),recipes=slots,assigned_slots=[s['slot'] for s in assigned_slots(slots,nodes,node,assignment)],samples=rows,
              evidence_scope='node-local full physical exporter audit; aggregation trusts this operational receipt')
    seal['seal_sha256']=seal_digest(seal)
    validate_node(seal,slots,nodes,identity,node_slots)
    return seal


def aggregate_seals(seals,slots,nodes,identity,node_slots=None):
    validate_recipes(slots)
    require(len(seals)==len(nodes) and {s.get('node') for s in seals}=={n['name'] for n in nodes}, 'Missing/duplicate node seal')
    rows=[]
    for seal in seals:rows.extend(validate_node(seal,slots,nodes,identity,node_slots))
    require(len(rows)==500 and {r['slot'] for r in rows}=={s['slot'] for s in slots}, 'Incomplete global slots')
    for key in ('slot','seed','physical_episode_id','episode_sha256','raw_episode_sha256','initial_state_sha256'):
        require(len({r[key] for r in rows})==500, 'Duplicate global '+key)
    textures={split:{digest for row in rows if row['split']==split for digest in row['used_texture_sha256']}
              for split in ('train','evaluation')}
    require(not textures['train'] & textures['evaluation'], 'Cross-split used texture content overlap')
    result={split:[] for split in ('train','evaluation')}
    for row in sorted(rows,key=lambda r:r['number']):
        result[row['split']].append(dict(row,location=row['dataset_host']+':'+row['dataset_path']))
    require(len(result['train'])==400 and len(result['evaluation'])==100 and sum(len(r['skus'])==2 for r in rows)==250 and sum(len(r['skus'])==3 for r in rows)==250, 'Global distribution mismatch')
    return result


def write_new(path,value):
    path=Path(path)
    temporary=path.with_name(path.name+'.pending-'+uuid.uuid4().hex)
    try:
        with temporary.open('x') as stream:
            json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        # Atomic publication without replacing an existing record.
        os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_aggregate(seals,slots,nodes,identity,output,node_slots=None):
    manifests=aggregate_seals(seals,slots,nodes,identity,node_slots)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for split,rows in manifests.items():write_new(output/(split+'.distributed.json'),rows)
    write_new(output/'node-seals.json',seals)
    textures={split:sorted({digest for row in rows for digest in row['used_texture_sha256']})
              for split,rows in manifests.items()}
    ready=dict(schema='ras500-dense-distributed-dataset-ready/1',passed=True,identity=identity,total=500,train=400,evaluation=100,pair=250,triple=250,
               storage='distributed host:absolute paths; no local merge',
               audit_scope='all node-local re-audits passed; aggregate validates trusted seals without rereading remote HDF5',
               used_texture_sha256_by_split=textures,
               files={p.name:collection.sha(p) for p in output.iterdir() if p.is_file()})
    write_new(output/'DATASET_READY.json',ready)
    return ready


def context(cfg):
    code,release=collection.package_context(cfg)
    slots=collection.build_slots(code/'run_batch_10.py');validate_recipes(slots)
    identity=dict(release,
                  node_slots=collection.validated_assignment(slots,cfg['nodes'],cfg.get('node_slots')))
    return code,slots,identity


def validate_runtime_binding(cfg,node,manifest,release,stamp=None,node_slots=None):
    """Bind re-audit to the recorded collection run and actual selected GPU lane."""
    fingerprint=hashlib.sha256(json.dumps(dict(config=cfg,release=release),sort_keys=True).encode()).hexdigest()
    collection.validate_resume_manifest(manifest,fingerprint,node,node_slots)
    selected=next((n for n in topology(cfg['nodes']) if n['name']==node),None)
    require(selected is not None, 'Unknown collection node')
    if stamp is not None:
        require(type(stamp.get('vulkan_index')) is int and
                stamp.get('gpu_uuid')==stamp.get('cuda_visible_uuid') and
                any(stamp.get('gpu_uuid')==gpu['uuid'] and stamp['vulkan_index']==gpu['index']
                    for gpu in selected['gpus']), 'Collection stamp GPU lane/CUDA binding mismatch')


def audit_node(cfg,node,output):
    code,slots,identity=context(cfg)
    release={key:value for key,value in identity.items() if key!='node_slots'}
    selected=next(n for n in topology(cfg['nodes']) if n['name']==node)
    root=Path(cfg['root']);collection.validate_root(root)
    require(root.is_dir(), 'Missing collection root')
    # Same advisory lock as collection: refuse simultaneous production writes.
    with (root/'driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=collection.read(root/'run-manifest.json')
        validate_runtime_binding(cfg,node,manifest,release,node_slots=identity['node_slots'])
        require(manifest.get('slots')==assigned_slots(slots,cfg['nodes'],node,identity['node_slots']), 'Run manifest assigned slots mismatch')
        sys.path.insert(0,str(code))
        import export_and_audit_111data as exporter
        require(Path(exporter.__file__).resolve()==code/'export_and_audit_111data.py', 'Unexpected exporter import')
        rows=[];audits={}
        for slot in assigned_slots(slots,cfg['nodes'],node,identity['node_slots']):
            path=root/'dataset/RoboRAS/bottle_in_basket'/slot['split']/slot['slot']
            recovery._safe_path(path,cfg)
            stamp=collection.read(path/'raw/collection_stamp.json')
            validate_runtime_binding(cfg,node,manifest,release,stamp,node_slots=identity['node_slots'])
            attempt=stamp['attempt']
            require(type(attempt) is int and 1<=attempt<=999,'Invalid canonical attempt')
            job=dict(slot,attempt=attempt,seed=collection.seed_for(slot['number'],attempt),directory=str(root/'attempts'/slot['slot']/f'attempt-{attempt:03d}'))
            # Real exported episode audit, never an injectable/synthetic hook.
            result=recovery._audited_result(path,job,dict(cfg,_release=release),exporter.audit_episode)
            audit=result['audit'];audits[slot['slot']]=audit
            rows.append(dict(slot,attempt=attempt,seed=job['seed'],passed=True,episode_sha256=audit['episode_sha256'],
                raw_episode_sha256=audit['raw_episode_sha256'],used_texture_sha256=result['used_texture_sha256'],
                physical_episode_id=result['export'].get('physical_episode_id'),initial_state_sha256=result['export'].get('initial_state_sha256'),dataset_host=selected['host'],dataset_path=str(path),
                audit_receipt_sha256=hashlib.sha256(canonical_json(audit)).hexdigest(),raw_inventory_sha256=collection.sha(path/'raw/inventory.json'),complete_sha256=collection.sha(path/'COMPLETE.json')))
        # Fail if deployment or acceptance changed during the full audit.
        require(context(cfg)[2]==identity, 'Source identity changed during audit')
        seal=make_node_seal(node,root,rows,slots,cfg['nodes'],identity,node_slots=identity['node_slots'])
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
        write_new(output/'episode-audits.json',audits)
        write_new(output/'NODE_AUDIT_SEAL.json',seal)
        return seal


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node-config',type=Path,required=True)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--node');choice.add_argument('--aggregate',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cfg=collection.read(args.node_config)
    if args.node:audit_node(cfg,args.node,args.output)
    else:
        _,slots,identity=context(cfg)
        publish_aggregate([collection.read(p) for p in args.aggregate],slots,cfg['nodes'],identity,args.output,node_slots=identity['node_slots'])


if __name__=='__main__':main()
