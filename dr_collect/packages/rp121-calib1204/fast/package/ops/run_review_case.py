"""Run an isolated physical recapture of one archived, precomposed case."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--slot', required=True)
    parser.add_argument('--gpu-index', type=int, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--runtime-config', type=Path, required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(package / 'tools'), str(package / 'code')]
    from collect_500 import render
    from export_and_audit_111data import audit_episode, export_episode
    from release_contract import IDENTITY, assert_episode_contract, load_release, release_metadata, sha

    directory = args.root / args.slot
    case = directory / 'case'
    source = json.loads((directory / 'baseline.json').read_text())
    for name, digest in source['inputs'].items():
        if sha(case / name) != digest:
            raise ValueError(f'Original case input differs: {name}')
    meta = json.loads((case / 'case.json').read_text())
    if meta['slot'] != args.slot:
        raise ValueError('Case slot differs from requested review slot')
    base_env = json.loads(args.runtime_config.read_text())['runtime_env']
    release = load_release(package)
    cfg = dict(IDENTITY, root=str(args.root), code_dir=str(package / 'code'),
               isaac_python=sys.executable, runtime_env=dict(base_env, TMPDIR=str(args.root / 'tmp')),
               gpu_idle_wait_s=8., episode_timeout_s=1800, _release=release)
    job = dict(slot=args.slot, attempt=source['attempt'], seed=meta['seed'], skus=meta['skus'],
               split=meta['split'], directory=str(directory))
    render(job, dict(index=args.gpu_index, uuid=args.gpu_uuid), cfg)
    dest = args.root / 'dataset' / job['split'] / args.slot
    export = export_episode(case, dest, job['split'], release_metadata(release))
    audit = audit_episode(dest, release_metadata(release))
    assert_episode_contract(export, audit, release)
    receipt = dict(slot=args.slot, destination=str(dest), baseline=source, audit=audit,
                   video_sha256=export['artifact_sha256']['review.mp4'])
    with (directory / 'review_receipt.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
