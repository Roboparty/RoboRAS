"""Run the one full-physics regression case, then export and audit it."""
import argparse
from pathlib import Path
import sys

from collect_500 import read, render, validate_runtime_policy
from release_contract import IDENTITY, load_release, release_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu-index', type=int, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--runtime-config', type=Path, required=True)
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    package = Path(__file__).resolve().parents[1]
    code = package / 'code'
    config = read(args.runtime_config)
    env = dict(config.get('runtime_env', {}))
    env['TMPDIR'] = str(root / 'tmp')
    (root / 'tmp').mkdir(exist_ok=True)
    for key in ('RP_RAS_FROZEN_SOURCE', 'RP_RAS_MOTIONGEN_PYTHON', 'RAS_CONTROL_LIMITS',
                'HANDOVER_PILOT_VARIANT', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP'):
        env.pop(key, None)
    cfg = dict(IDENTITY, root=str(root), code_dir=str(code), isaac_python=sys.executable,
               runtime_env=env, episode_timeout_s=1800, gpu_idle_wait_s=5., minimum_free_gib=100)
    validate_runtime_policy(cfg)
    sys.path.insert(0, str(code))
    from export_and_audit_111data import export_episode

    release = load_release(package)
    job = dict(slot='S001', attempt=1, seed=627701013, skus=[12, 8], split='train', directory=str(root))
    if not args.export_only:
        render(job, dict(index=args.gpu_index, uuid=args.gpu_uuid), dict(cfg, _release=release))
    export_episode(root / 'case', root / 'dataset/train/S001', 'train', release_metadata(release))


if __name__ == '__main__':
    main()
