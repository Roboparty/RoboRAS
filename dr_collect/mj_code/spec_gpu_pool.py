"""Shared-filesystem render queue. Requires coherent cross-host POSIX file locks."""
import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

PROTOCOL_VERSION = "rp-gpu-pool/1"
DEFAULT_IDLE_MEM_MIB = 100
DEFAULT_LEASE_TTL_S = 600
DEFAULT_POLL_INTERVAL_S = 20
DEFAULT_STACK_MIN_FREE_MIB = 12000
DEFAULT_STACK_MAX_UTIL = 50
FIELDS = ("counts recovery_ratio recovery_modes groups planner speed_profile exclude_skus base tier "
          "roboras_dr visual_dr table_height_dr space_preset visual_cal visual_cal_cam visual_cal_isp "
          "wrist_mount_visual profile_sha256 release_manifest_sha256").split()


def is_transient_fs_err(exc):
    return isinstance(exc, OSError) and exc.errno in {
        getattr(errno, "ESTALE", 116), errno.ENOENT, errno.EAGAIN, errno.EBUSY}


def read(path):
    for attempt in range(3):
        try:
            return json.loads(path.read_bytes())
        except OSError as exc:
            if not is_transient_fs_err(exc) or attempt == 2:
                raise
            time.sleep(.03 * (attempt + 1))


@contextlib.contextmanager
def atomic_file(path):
    """Publish only a closed, fsynced file; never expose the temporary filename as final output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        yield tmp
        with tmp.open("rb+") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_text(path, text):
    with atomic_file(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def atomic_copy_replace(src, dst):
    with atomic_file(dst) as tmp:
        shutil.copyfile(src, tmp)


def resolve_case_rel(out_dir, case_rel):
    """Accept only a POSIX relative path strictly below this mount."""
    if not case_rel or case_rel.startswith("/") or any(c in case_rel for c in "\\:") or ".." in case_rel.split("/"):
        raise ValueError(f"invalid relative path: {case_rel!r}")
    root = Path(out_dir).resolve()
    result = (root / case_rel).resolve()
    if root not in result.parents:
        raise ValueError(f"path escapes {root}: {case_rel}")
    return result


def component(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError(f"invalid queue identifier: {value!r}")
    return value


class CoordinatorConflictError(RuntimeError):
    """Another coordinator owns this epoch."""


class PoolStore:
    """Serialize metadata transitions with a crash-released filesystem lock.

    The lock inode is permanent. Never unlink it during takeover. Payloads are
    immutable while a lease exists; its distinct filename fences a late writer.
    """
    def __init__(self, out_dir):
        self.out_dir = Path(out_dir).resolve()
        self.pool_dir = self.out_dir / "pool"
        for name in ("pending", "claimed", "done", "committed", "quarantine"):
            path = self.pool_dir / name
            path.mkdir(parents=True, exist_ok=True)
            setattr(self, name, path)
        self.lock = self.pool_dir / "coordinator.lock.d"
        self.hb = self.pool_dir / "coordinator.heartbeat"
        self.counter = self.pool_dir / "epoch.json"
        self._mutex = threading.Lock()
        self.coord_id = self.epoch = None

    @contextlib.contextmanager
    def transaction(self):
        with self._mutex, (self.pool_dir / "state.lock").open("a+b") as f:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX)
            yield  # close releases the lock on every exit

    def fs_now(self):
        fd, name = tempfile.mkstemp(dir=self.pool_dir)
        try:
            return os.fstat(fd).st_mtime
        finally:
            os.close(fd)
            os.unlink(name)

    def acquire_coordinator(self, coord_id, coord_ttl_s=300.):
        with self.transaction():
            if self.lock.exists():
                if self.epoch is not None and self.coord_id == coord_id:
                    self.verify_coordinator_epoch(self.epoch)
                    return self.epoch
                stamp = self.hb if self.hb.exists() else self.lock
                if self.fs_now() - stamp.stat().st_mtime <= coord_ttl_s:
                    raise CoordinatorConflictError("coordinator heartbeat is fresh")
                self.lock.rename(self.quarantine / ("coordinator-" + uuid.uuid4().hex))
            self.lock.mkdir()
            epoch = (read(self.counter) if self.counter.exists() else 0) + 1
            atomic_write_json(self.counter, epoch)
            atomic_write_json(self.lock/"owner.json", dict(coord_id=coord_id, epoch=epoch,
                                                         host=socket.gethostname(), pid=os.getpid()))
            self.hb.touch()
            self.coord_id, self.epoch = coord_id, epoch
            return epoch

    def verify_coordinator_epoch(self, epoch):
        p = self.lock / "owner.json"
        owner = read(p) if p.exists() else {}
        if epoch is None or (owner.get("epoch"), owner.get("coord_id")) != (epoch, self.coord_id):
            raise CoordinatorConflictError("coordinator fenced")

    @contextlib.contextmanager
    def coordinator(self, epoch=None):
        with self.transaction():
            self.verify_coordinator_epoch(self.epoch if epoch is None else epoch)
            yield

    def touch_coordinator_heartbeat(self, epoch):
        with self.coordinator(epoch):
            self.hb.touch()

    def release_coordinator(self, epoch):
        with self.coordinator(epoch):
            shutil.rmtree(self.lock)
            self.hb.unlink(missing_ok=True)
            self.epoch = None

    def write_pool_meta(self, meta):
        with self.coordinator():
            path = self.pool_dir / "pool_meta.json"
            obj = {k: meta[k] for k in FIELDS}
            obj.update(protocol_version=PROTOCOL_VERSION,
                       out_id=read(path)["out_id"] if path.exists() else uuid.uuid4().hex)
            if path.exists() and read(path) != obj:
                raise ValueError("incompatible existing pool")
            atomic_write_json(path, obj)

    def validate_worker_compat(self, local_compat, timeout=30):
        path = self.pool_dir / "pool_meta.json"
        end = time.monotonic() + timeout
        while not path.exists() and time.monotonic() < end:
            time.sleep(.1)
        remote = read(path)
        local = {"protocol_version": PROTOCOL_VERSION, **local_compat}
        for k in ["protocol_version", *FIELDS]:
            if k not in local or k not in remote or remote[k] != local[k]:
                raise RuntimeError(f"incompatible worker: {k}")

    def publish_ticket(self, row):
        job = f"{component(row['kind'])}-{row['index']:05d}"
        ticket = dict(row)
        ticket["case_rel"] = Path(ticket.pop("case")).resolve().relative_to(self.out_dir).as_posix()
        resolve_case_rel(self.out_dir, ticket["case_rel"])
        p = self.pending / (job + ".json")
        with self.coordinator():
            if not (p.exists() or (self.committed/p.name).exists() or any(self.done.glob(job+".*.json"))
                    or any(self.claimed.glob("*/"+job+".*.json"))):
                atomic_write_json(p, ticket)
        return p

    def claim_next(self, worker_id, gpu_uuid):
        dest = self.claimed / component(worker_id)
        dest.mkdir(exist_ok=True)
        with self.transaction():
            for p in sorted(self.pending.glob("*.json")):
                lease = uuid.uuid4().hex
                path = dest / f"{p.stem}.{lease}.json"
                try:
                    os.rename(p, path)
                except (FileNotFoundError, FileExistsError):
                    continue
                path.with_suffix(".hb").touch()
                return dict(job_id=p.stem, lease_id=lease, claim_path=str(path), ticket=read(path),
                            worker_id=worker_id, gpu_uuid=gpu_uuid)

    def is_claim_valid(self, claim):
        return Path(claim["claim_path"]).is_file() and not (self.committed/(claim["job_id"]+".json")).exists()

    def touch_claim_heartbeat(self, claim):
        with self.transaction():
            if not self.is_claim_valid(claim):
                return False
            Path(claim["claim_path"]).with_suffix(".hb").touch()
            return True

    def release_failed_claim(self, claim, error, max_retries=2):
        with self.transaction():
            if not self.is_claim_valid(claim):
                return False
            path = Path(claim["claim_path"])
            ticket = dict(claim["ticket"])
            retries = int(ticket.get("pool_retries", 0)) + 1
            ticket["pool_retries"] = retries
            ticket["last_error"] = str(error)[:500]
            job = component(claim["job_id"])
            pending = self.pending / (job + ".json")
            if retries > max_retries:
                atomic_write_json(self.quarantine / (path.stem + ".failed.json"), dict(ticket=ticket, error=str(error)[:500]))
                atomic_write_json(self.pool_dir / "failed.json", dict(job=job, error=str(error)[:500]))
                res = False
            elif not (pending.exists() or (self.committed / pending.name).exists()):
                atomic_write_json(pending, ticket)
                res = True
            else:
                res = False
            path.unlink(missing_ok=True)
            path.with_suffix(".hb").unlink(missing_ok=True)
            return res

    def complete_claim(self, claim, stage_rel, render_summary, worker_meta):
        with self.transaction():
            valid = self.is_claim_valid(claim)
            path = Path(claim["claim_path"])
            dest = self.done/path.name if valid else self.quarantine/(path.stem+".stale.json")
            obj = {k:v for k,v in claim.items() if k != "claim_path"}
            atomic_write_json(dest, dict(obj, stage_rel=stage_rel, render_summary=render_summary,
                                         worker_meta=worker_meta))
            path.unlink(missing_ok=True)
            path.with_suffix(".hb").unlink(missing_ok=True)
            return valid

    def reap_stale_leases(self, lease_ttl_s):
        expired = []
        with self.coordinator():
            now = self.fs_now()
            for p in self.claimed.glob("*/*.json"):
                hb = p.with_suffix(".hb")
                if now - (hb if hb.exists() else p).stat().st_mtime <= lease_ttl_s:
                    continue
                job = p.name.split(".")[0]
                pending = self.pending/(job+".json")
                if (self.committed/pending.name).exists() or pending.exists() or (self.done/p.name).exists():
                    p.replace(self.quarantine/(p.stem+".expired.json"))
                else:
                    p.rename(pending)
                hb.unlink(missing_ok=True)
                expired.append(job)
        return expired

    def should_worker_exit(self):
        with self.transaction():
            return ((self.pool_dir/"producer_done.json").exists() and not any(self.pending.glob("*.json"))
                    and not any(self.claimed.glob("*/*.json")))

    def promote_done(self, done_file, expected_epoch):
        """Validate the whole attempt first; commit last so interrupted copies replay."""
        with self.coordinator(expected_epoch):
            obj = read(done_file)
            job = component(obj["job_id"])
            target = self.committed/(job+".json")
            if target.exists():
                done_file.replace(self.quarantine/done_file.name)
                return
            ticket = obj["ticket"]
            case = resolve_case_rel(self.out_dir, ticket["case_rel"])
            ep = case/"episode"
            required = {"rgb_snapshots.npz":ep, "camera_calibration.json":ep, "raw-episode.hdf5":case,
                        "gpu_binding_readback.json":case}
            try:
                stage = resolve_case_rel(self.out_dir, obj["stage_rel"])
                if stage != case/"_render_attempts"/done_file.stem:
                    raise ValueError("incorrect attempt path")
                if (case/"roboras_dr.json").exists():
                    required["roboras_dr_render_readback.json"] = ep
                if not ticket.get("skip_video", obj["worker_meta"].get("skip_video",False)) or (stage/"review.mp4").exists():
                    required["review.mp4"] = case
                for name in [*required, "identity_render_patch.json"]:
                    src = stage/name
                    if src.is_symlink() or not src.is_file() or not src.stat().st_size:
                        raise ValueError(f"incomplete {name}")
                    if name.endswith(".npz"):
                        with zipfile.ZipFile(src) as archive:
                            if not archive.namelist() or archive.testzip() is not None:
                                raise ValueError("damaged RGB archive")
                    if name.endswith(".hdf5"):
                        with src.open("rb") as f:
                            if f.read(8) != b"\x89HDF\r\n\x1a\n":
                                raise ValueError("invalid HDF5 header")
                    if name.endswith(".json"):
                        read(src)
                patch = read(stage/"identity_render_patch.json")
                fields = {k:patch[k] for k in ("isaac_version","rt_subframes","renderer_backend")}
            except (ValueError, KeyError, FileNotFoundError, zipfile.BadZipFile) as exc:
                done_file.replace(self.quarantine/done_file.name)
                if int(ticket.get("pool_retries",0)) >= 2:
                    atomic_write_json(self.pool_dir/"failed.json", dict(job=job,error=str(exc)))
                    raise RuntimeError(f"{job}: staging retry limit") from exc
                atomic_write_json(self.pending/target.name,dict(ticket,pool_retries=ticket.get("pool_retries",0)+1))
                return
            identity = read(ep/"identity.json")
            for name, dest in required.items():
                atomic_copy_replace(stage/name, dest/name)
            atomic_write_json(ep/"identity.json", dict(identity, **fields))
            obj["gpu_name"] = obj["worker_meta"].get("gpu_name")
            atomic_write_json(target,obj)
            done_file.unlink()
            shutil.rmtree(stage)
            return obj


def process_info(pid):
    """Read Linux process identity (start ticks survive PID reuse checks)."""
    try:
        base = Path("/proc")/str(pid)
        stat = (base/"stat").read_text().rsplit(")", 1)[1].split()
        return dict(uid=base.stat().st_uid, ppid=int(stat[1]), pgrp=int(stat[2]), start_time=stat[19],
                    args=(base/"cmdline").read_bytes())
    except (OSError, IndexError, ValueError):
        return {}


def board_sample():
    """Query compute AND graphics contexts in one driver snapshot."""
    import xml.etree.ElementTree as ET
    raw = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=8)
    boards = []
    for index, g in enumerate(ET.fromstring(raw).findall("gpu")):
        def number(key):
            return int(g.findtext(key).split()[0])
        processes = g.find("processes")
        if processes is None or (processes.text or "").strip() == "N/A":
            continue
        boards.append(dict(index=index, uuid=g.findtext("uuid"), name=g.findtext("product_name"),
                           mem_used=number("fb_memory_usage/used"), mem_free=number("fb_memory_usage/free"),
                           util=number("utilization/gpu_util"),
                           pids=[int(p.text) for p in processes.findall("process_info/pid")]))
    return boards


class GpuMonitor:
    """Fail closed when process ownership or board occupancy is unknown."""
    def __init__(self, query_fn=board_sample, uid_fn=None, ps_fn=process_info):
        self.query_fn = query_fn
        self.uid_fn = uid_fn or getattr(os,"getuid",lambda: None)
        self.ps_fn = ps_fn

    def _own(self, pid):
        uid = self.uid_fn()
        return uid is not None and (self.ps_fn(pid) or {}).get("uid") == uid

    def discover_eligible_gpus(self, allowed=None, exclude=None, max_gpus=None, idle_mem_mib=100,
                               allow_own_stack=False, stack_min_free_mib=12000, stack_max_util=50,
                               managed_pids=None, samples=2, sample_interval=1.0):
        def ids(values):
            return {x for v in values or () for x in re.split(r"[,\s]+",str(v)) if x}
        allowed, exclude = ids(allowed), ids(exclude)
        previous = None
        for i in range(max(2,samples)):
            if i:
                time.sleep(sample_interval)
            boards = {}
            for b in self.query_fn():
                keys = {str(b["index"]), b["uuid"]}
                if (allowed and not keys & allowed) or keys & exclude:
                    continue
                if allow_own_stack:
                    ok = (all(self._own(p) for p in b["pids"]) and b["mem_free"] >= stack_min_free_mib
                          and b["util"] <= stack_max_util)
                else:
                    ok = b["mem_used"] < idle_mem_mib and not b["util"] and not set(b["pids"]).difference(managed_pids or ())
                if ok and (previous is None or b["uuid"] in previous):
                    boards[b["uuid"]] = b
            previous = boards
        return list(boards.values())[:max_gpus]

    def check_gpu_contention(self, gpu_uuid, managed_pids, allow_own_stack=False,
                             stack_min_free_mib=12000, mem_limit_mib=None, baseline_own_pids=None,
                             managed_groups=()):
        for b in self.query_fn():
            if b["uuid"] != gpu_uuid:
                continue
            for pid in set(b["pids"])-set(managed_pids):
                if (self.ps_fn(pid) or {}).get("pgrp") in managed_groups:
                    continue
                if allow_own_stack and not self._own(pid):
                    return "foreign_uid"
                if not allow_own_stack or pid not in (baseline_own_pids or ()):
                    return "foreign_pid"
            if allow_own_stack and b["mem_free"] < stack_min_free_mib:
                return "low_free_vram"
            if mem_limit_mib is not None and b["mem_used"] > mem_limit_mib:
                return "mem_limit_exceeded"
            return None
        return "gpu_unavailable"


class GpuPoolRunner:
    """Host-local supervisor. Each GPU lock covers all its persistent lanes."""
    def __init__(self, store, args, monitor=None, cmd_builder=None):
        self.store, self.args = store, args
        self.monitor = monitor or GpuMonitor()
        self.cmd_builder = cmd_builder or self.command
        key = hashlib.sha256(str(store.out_dir).encode()).hexdigest()[:12]
        self.root = Path(args.local_work_dir or Path(tempfile.gettempdir()) /
                         f"rp1207_pool_{getattr(os,'getuid',lambda:0)()}_{key}").resolve()
        if self.root.is_relative_to(store.out_dir):
            raise ValueError("local work directory must be outside OUT_DIR")
        self.boards = {}
        self.phases = {}
        self.faults = {}
        self.stop = threading.Event()

    def command(self, board, worker, drain):
        # CUDA_VISIBLE_DEVICES isolates CUDA to device 0, while Vulkan active_gpu expects the physical index.
        return [sys.executable,"-u",str(Path(__file__).with_name("render_isaac_r6_61.py")),
                "--pool-dir",str(self.store.pool_dir),"--out-dir",str(self.store.out_dir),
                "--gpu",str(board["index"]),"--gpu-uuid",board["uuid"],"--gpu-name",board["name"],
                "--worker-id",worker,"--drain-file",str(drain),"--lease-ttl",str(self.args.lease_ttl),
                "--poll-interval",str(self.args.poll_interval)]

    def launch(self, b, slot):
        worker = socket.gethostname().replace(".","-")+"-"+uuid.uuid4().hex
        work = self.root/worker
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=b["uuid"], RP_PHYSICS_GPU="0", RP_GPU_UUID=b["uuid"])
        icd = Path(__file__).with_name("nvidia_icd_egl.json")
        if icd.is_file():
            env.setdefault("VK_DRIVER_FILES", str(icd))
            env.setdefault("VK_ICD_FILENAMES", str(icd))
        for k, rel in dict(RP_PORTABLE_ROOT="portable", HOME="runtime/home", TMPDIR="runtime/tmp",
                           XDG_CACHE_HOME="runtime/cache", XDG_RUNTIME_DIR="runtime/run",
                           XDG_CONFIG_HOME="runtime/config", XDG_DATA_HOME="runtime/data",
                           XDG_STATE_HOME="runtime/state", CUDA_CACHE_PATH="runtime/cuda").items():
            (work/rel).mkdir(parents=True, exist_ok=True, mode=0o700)
            env[k] = str(work/rel)
        drain = work/"drain"
        p = subprocess.Popen(self.cmd_builder(b,worker,drain),env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,text=True,errors="replace",start_new_session=os.name=="posix")
        lane = dict(proc=p, drain=drain, start=process_info(p.pid).get("start_time"), slot=slot,
                    fatal=False, completed=False, clean_exit=False)
        def log():
            with p.stdout, (work/"render.log").open("w",encoding="utf8") as out:
                for line in p.stdout:
                    out.write(line)
                    out.flush()
                    if line.startswith("RENDER_DONE "):
                        lane["completed"] = True
                    if line.strip() == "POOL_LANE_EXIT":
                        lane["clean_exit"] = True
                    if "[Fatal] [omni.rtx] Out of resource descriptors!" in line:
                        lane["fatal"] = True
                        drain.touch()
        lane["reader"] = threading.Thread(target=log,daemon=True)
        lane["reader"].start()
        return lane

    def drain(self, lane):
        lane["drain"].touch()
        since = lane.setdefault("draining", time.monotonic())
        p = lane["proc"]
        if time.monotonic()-since > max(30,self.args.lease_ttl) and p.poll() is None:
            if os.name == "nt":
                p.terminate()  # process handle, not a PID lookup
            elif lane["start"] and process_info(p.pid).get("start_time") == lane["start"]:
                os.killpg(p.pid,signal.SIGKILL)

    def release_board(self, u, lock):
        path, phase = self.phases.pop(u)
        atomic_write_json(path, dict(phase, end=self.store.fs_now()))
        lock.rmdir()

    def run(self):
        a = self.args
        locks = self.root/"gpu_leases"
        locks.mkdir(parents=True,exist_ok=True)
        try:
            while True:
                if (self.store.pool_dir/"failed.json").exists():
                    raise RuntimeError("pool failed: "+str(self.store.pool_dir/"failed.json"))
                ending = self.stop.is_set() or (self.store.should_worker_exit() and not any(self.store.done.glob("*.json")))
                for u,(b,lock,lanes) in list(self.boards.items()):
                    managed = {l["proc"].pid for l in lanes if l["proc"].poll() is None}
                    conflict = managed and self.monitor.check_gpu_contention(u,managed,a.allow_own_stack,
                                     a.stack_min_free_mib,baseline_own_pids=b["pids"], managed_groups=managed if os.name=="posix" else ())
                    for lane in lanes[:]:
                        p = lane["proc"]
                        if ending or conflict or lane["fatal"] or lane["drain"].exists():
                            self.drain(lane)
                        if p.poll() is None:
                            continue
                        lane["reader"].join()
                        lanes.remove(lane)
                        key = (u,lane["slot"])
                        if lane["completed"]:
                            self.faults[key] = 0
                        if lane["fatal"]:
                            self.faults[key] = self.faults.get(key,0)+1
                            if os.getenv("RP_RESTART_DESCRIPTOR_FATAL","0") != "1" or self.faults[key] > 3:
                                raise RuntimeError(f"descriptor fatal on {u}, lane {key[1]}")
                        elif not lane.get("draining") and (p.returncode or not lane["clean_exit"]):
                            raise RuntimeError(
                                f"render lane failed (rc={p.returncode}, clean={lane['clean_exit']}): "
                                f"{lane['drain'].parent / 'render.log'}"
                            )
                    if lanes and not ending and not conflict and any(self.store.pending.glob("*.json")):
                        for slot in set(range(a.render_workers_per_gpu)) - {l["slot"] for l in lanes}:
                            if self.faults.get((u,slot)) and not any(l.get("draining") for l in lanes):
                                lanes.append(self.launch(b,slot))
                    if not lanes:
                        self.release_board(u,lock)
                        del self.boards[u]
                if ending and not self.boards:
                    return
                cap = a.max_gpus
                if not ending and (cap is None or len(self.boards)<cap) and any(self.store.pending.glob("*.json")):
                    allowed = a.allowed_gpus if a.gpus == ["auto"] else a.gpus
                    for b in self.monitor.discover_eligible_gpus(allowed,[*(a.exclude_gpus or []),*self.boards],
                            None,a.idle_mem_mib,a.allow_own_stack,a.stack_min_free_mib,a.stack_max_util):
                        if a.allowed_gpus and not {str(b["index"]),b["uuid"]}.intersection(
                                re.split(r"[,\s]+"," ".join(a.allowed_gpus))):
                            continue
                        u = component(b["uuid"])
                        lock = locks/(u+".lock.d")
                        try:
                            lock.mkdir()
                        except FileExistsError:
                            continue
                        lanes = []
                        phase = dict(gpu_uuid=u,host=socket.gethostname(),start=self.store.fs_now())
                        path = self.store.pool_dir/"phases"/(uuid.uuid4().hex+".json")
                        self.phases[u] = path,phase
                        atomic_write_json(path,phase)
                        self.boards[u] = b, lock, lanes
                        for slot in range(a.render_workers_per_gpu):
                            lanes.append(self.launch(b,slot))
                        if cap and len(self.boards)>=cap:
                            break
                time.sleep(a.poll_interval)
        finally:
            for b,lock,lanes in self.boards.values():
                for lane in lanes:
                    while lane["proc"].poll() is None:
                        self.drain(lane)
                        time.sleep(.1)
                    lane["reader"].join()
                self.release_board(b["uuid"],lock)


def run_lane(store, args, renderer):
    """Claim only between renders; heartbeat until attempt publication."""
    while not (args.drain_file and args.drain_file.exists()):
        if (store.pool_dir/"failed.json").exists():
            raise RuntimeError("coordinator reported failure")
        claim = store.claim_next(args.worker_id,args.gpu_uuid)
        if claim is None:
            if store.should_worker_exit():
                break
            time.sleep(min(2,args.poll_interval))
            continue
        case = resolve_case_rel(store.out_dir,claim["ticket"]["case_rel"])
        stage = case/"_render_attempts"/Path(claim["claim_path"]).stem
        stage.mkdir(parents=True,exist_ok=False)
        stop = threading.Event()
        def pulse():
            while not stop.wait(min(30,args.lease_ttl/5)):
                if not store.touch_claim_heartbeat(claim):
                    break
        thread = threading.Thread(target=pulse)
        thread.start()
        try:
            summary = renderer.render_case_batch(case, skip_video=args.skip_video, output_dir=stage)
            store.complete_claim(claim,stage.relative_to(store.out_dir).as_posix(),summary,
                                 dict(worker_id=args.worker_id,gpu_uuid=args.gpu_uuid,gpu_name=args.gpu_name,
                                      skip_video=args.skip_video))
        except BaseException as exc:
            shutil.rmtree(stage, ignore_errors=True)
            store.release_failed_claim(claim, repr(exc))
            print("POOL_LANE_ERROR", json.dumps(dict(job_id=claim["job_id"], error=repr(exc))), flush=True)
            raise
        finally:
            stop.set()
            thread.join()
    print("POOL_LANE_EXIT", flush=True)


def main():
    """Use the same compatibility handshake as the collection entry point."""
    from collect_spec import main as collect
    if sys.argv[1:2] != ["worker"]:
        raise SystemExit("usage: spec_gpu_pool.py worker --out-dir DIR --gpus auto [collection options]")
    sys.argv[1:2] = ["--pool-mode","worker"]
    collect()


if __name__ == "__main__":
    main()
