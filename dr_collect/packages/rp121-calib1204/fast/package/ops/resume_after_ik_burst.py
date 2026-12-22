"""Recover finished renders and restore the previous run's bounded retry policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def fingerprint(cfg, release):
    return hashlib.sha256(json.dumps(dict(config=cfg, release=release), sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old_config', type=Path)
    parser.add_argument('new_config', type=Path)
    parser.add_argument('node')
    args = parser.parse_args()
    sys.path.insert(0, str(args.old_config.resolve().parent / 'tools'))
    import collect_500 as collector
    # package_context validates against the same frozen collector and receipt.
    cfg = collector.read(args.old_config)
    code, release = collector.package_context(cfg)
    sys.path.insert(0, str(code))
    root = Path(cfg['root'])
    collector.validate_root(root)
    new_cfg = dict(cfg, consecutive_failure_limit=300, failure_ratio_limit=1.01)
    collector.validate_runtime_policy(new_cfg)

    with (root / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = root / 'run-manifest.json'
        manifest = collector.read(manifest_path)
        collector.validate_resume_manifest(manifest, fingerprint(cfg, release), args.node)
        if manifest['config'] != dict(cfg, _release=release):
            raise ValueError('Original run configuration differs')
        breaker = root / 'CIRCUIT_BREAKER.json'
        evidence = collector.read(breaker)
        if 'compose process exit 1;' not in evidence['reason']:
            raise ValueError('Unexpected breaker reason; leave node stopped')

        ledger = root / 'attempts.jsonl'
        latest = {}
        for row in collector.load_ledger(ledger):
            latest[row['slot'], row['attempt']] = row
        recoverable = []
        for row in latest.values():
            if row['status'] != 'rendering':
                continue
            case = Path(row['directory']) / 'case'
            if not (case / 'gpu_binding_readback.json').is_file():
                continue
            if collector.read(case / 'episode/task_success.json').get('succeeded') is True:
                recoverable.append(row)

        opts = dict(cfg, _release=release)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(collector.export_and_verify, row, opts): row for row in recoverable}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    print(row['slot'], 'export error', repr(error), flush=True)
                    continue
                result.update(status='passed', time_unix=time.time(), recovered_after_breaker=True)
                with ledger.open('a') as stream:
                    stream.write(json.dumps(result, allow_nan=False) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                print(row['slot'], 'recovered and audited', flush=True)

        for source in (manifest_path, breaker):
            os.link(source, source.with_name(source.stem + '.before-ik-retry.json'))
        with args.new_config.open('x') as stream:
            stream.write(json.dumps(new_cfg, indent=2, allow_nan=False) + '\n')
        manifest.update(fingerprint=fingerprint(new_cfg, release), config=dict(new_cfg, _release=release))
        collector.write(manifest_path, manifest)
        breaker.unlink()


if __name__ == '__main__':
    main()
