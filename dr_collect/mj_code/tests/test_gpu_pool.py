"""Offline queue, driver-admission and subprocess integration tests."""
import concurrent.futures as cf
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import zipfile
import unittest
from unittest.mock import Mock, patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
import collect_spec as collect
import spec_gpu_pool as gp


def artifacts(stage):
    gp.atomic_write_json(stage/"camera_calibration.json",[{}])
    gp.atomic_write_json(stage/"gpu_binding_readback.json",{"verified":True})
    gp.atomic_write_json(stage/"identity_render_patch.json",dict(
        isaac_version=[6,1],rt_subframes=4,renderer_backend="mock"))
    (stage/"raw-episode.hdf5").write_bytes(b"\x89HDF\r\n\x1a\ncomplete raw")
    with zipfile.ZipFile(stage/"rgb_snapshots.npz","w") as f:
        f.writestr("mock.npy",b"complete rgb")
    (stage/"review.mp4").write_bytes(b"complete video")


def fake_lane(out,worker,drain,fail):
    from types import SimpleNamespace
    store = gp.PoolStore(out)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="GPU-test"
    assert not Path(os.environ["RP_PORTABLE_ROOT"]).is_relative_to(store.out_dir)
    if fail == "crash0":
        print("simulated zero-exit crash without POOL_LANE_EXIT", flush=True)
        return
    if fail == "True":
        assert store.claim_next(worker,"GPU-test")
        print("[Fatal] [omni.rtx] Out of resource descriptors!",flush=True)
        return
    class Renderer:
        def render_case_batch(self,case,skip_video,output_dir):
            artifacts(output_dir)
            print('RENDER_DONE {"wall_s":1}',flush=True)
            return dict(wall_s=1,views_verified=3,peak_cam_err=0)
    args = SimpleNamespace(worker_id=worker,gpu_uuid="GPU-test",gpu_name="Mock GPU",
                           lease_ttl=2,poll_interval=.01,skip_video=False,drain_file=Path(drain))
    gp.run_lane(store,args,Renderer())


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=CODE.parent)
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)/"out"
        self.s = gp.PoolStore(self.out)
        self.epoch = self.s.acquire_coordinator("test")

    def publish(self,i=0):
        case = self.out/"attempts"/f"clean-{i:05d}-0"/"case"
        gp.atomic_write_json(case/"episode/identity.json",{"physics":"original"})
        row = dict(kind="clean",index=i,case=str(case),split="train")
        self.s.publish_ticket(row)
        return case

    def age(self,c):
        os.utime(Path(c["claim_path"]).with_suffix(".hb"),(1,1))

    def finish(self,c):
        stage = self.out/c["ticket"]["case_rel"]/"_render_attempts"/Path(c["claim_path"]).stem
        stage.mkdir(parents=True)
        artifacts(stage)
        self.assertTrue(self.s.complete_claim(c,stage.relative_to(self.out).as_posix(),{},
                                              {"gpu_name":"test"}))
        return self.s.promote_done(next(self.s.done.iterdir()),self.epoch)

    def test_concurrent_claim_race(self):
        for i in range(20):
            self.publish(i)
        gate = threading.Barrier(16)
        def take(i):
            gate.wait()
            result = []
            while c := self.s.claim_next(str(i),"gpu"):
                result.append(c)
            return result
        with cf.ThreadPoolExecutor(16) as pool:
            claims = sum(pool.map(take,range(16)),[])
        self.assertEqual(len(claims),20)
        self.assertEqual(len({c["job_id"] for c in claims}),20)
        self.assertTrue(all(self.s.is_claim_valid(c) for c in claims))

    def test_crash_staging_isolation(self):
        case = self.publish()
        old = self.s.claim_next("a","gpu")
        stage = case/"_render_attempts"/Path(old["claim_path"]).stem
        stage.mkdir(parents=True)
        for name in ("rgb_snapshots.npz","raw-episode.hdf5"):
            (stage/name).write_bytes(b"partial")
        self.assertFalse((case/"episode/rgb_snapshots.npz").exists())
        self.assertFalse((case/"raw-episode.hdf5").exists())
        self.age(old)
        self.s.reap_stale_leases(10)
        self.finish(self.s.claim_next("b","gpu"))
        self.assertEqual((case/"raw-episode.hdf5").read_bytes(),b"\x89HDF\r\n\x1a\ncomplete raw")
        identity = gp.read(case/"episode/identity.json")
        self.assertEqual((identity["physics"],identity["isaac_version"]),("original",[6,1]))
        # Exercise the actual export callback with just its external executable mocked.
        gp.atomic_write_json(case/"case.json",dict(asset_split="seen"))
        dest = self.out/"train"/case.parent.name
        def exporter(*args,**kwargs):
            gp.atomic_write_json(dest/"COMPLETE.json",dict(physical_execution_verified=True,
                replay_verified=True,actions=1,physical_episode_id="p",initial_state_sha256="s",camera_sync={}))
        with patch.object(collect.subprocess,"run",side_effect=exporter):
            result = collect.export(dict(kind="clean",case=str(case),split="train"),self.out)
        self.assertEqual(result["actions"],1)
        self.assertTrue((dest/"COMPLETE.json").exists())

    def test_lease_expiry_fencing(self):
        case = self.publish()
        old = self.s.claim_next("a","gpu")
        self.age(old)
        self.s.reap_stale_leases(5)
        new = self.s.claim_next("b","gpu")
        obj = self.finish(new)
        self.assertFalse(self.s.complete_claim(old,"old",{},{}))
        self.assertTrue(any(self.s.quarantine.glob("*.stale.json")))
        duplicate = self.s.done/(old["job_id"]+"."+old["lease_id"]+".json")
        gp.atomic_write_json(duplicate,obj)
        self.assertIsNone(self.s.promote_done(duplicate,self.epoch))
        self.assertEqual(gp.read(next(self.s.committed.iterdir()))["lease_id"],new["lease_id"])
        self.assertEqual((case/"raw-episode.hdf5").read_bytes(),b"\x89HDF\r\n\x1a\ncomplete raw")

    def test_coordinator_single_instance_and_takeover(self):
        other = gp.PoolStore(self.out)
        with self.assertRaises(gp.CoordinatorConflictError):
            other.acquire_coordinator("second")
        os.utime(self.s.hb,(1,1))
        self.assertGreater(other.acquire_coordinator("second"),self.epoch)
        with self.assertRaises(gp.CoordinatorConflictError):
            self.s.release_coordinator(self.epoch)
        with self.assertRaises(gp.CoordinatorConflictError):
            self.publish()
        other.release_coordinator(other.epoch)

    def test_case_rel_cross_mount_and_traversal(self):
        case = self.publish()
        rel = self.s.claim_next("a","gpu")["ticket"]["case_rel"]
        mount = Path(self.tmp.name)/"other"
        self.assertEqual(gp.resolve_case_rel(mount,rel),mount/case.relative_to(self.out))
        for bad in ["/etc/passwd",r"C:\foo","../escape","\\","","."]:
            with self.subTest(path=bad), self.assertRaises(ValueError):
                gp.resolve_case_rel(self.out,bad)

    def test_clock_skew_immune_lease_reap(self):
        self.publish()
        c = self.s.claim_next("a","gpu")
        path = Path(c["claim_path"])
        gp.atomic_write_json(path,dict(c["ticket"],timestamp=-1e12))
        self.assertFalse(self.s.reap_stale_leases(60))
        gp.atomic_write_json(path,dict(c["ticket"],timestamp=1e12))
        self.age(c)
        self.assertEqual(self.s.reap_stale_leases(60),[c["job_id"]])

    def test_corrupt_attempt_retry_limit(self):
        case = self.publish()
        for i in range(3):
            c = self.s.claim_next("w","gpu")
            stage = case/"_render_attempts"/Path(c["claim_path"]).stem
            stage.mkdir(parents=True)
            artifacts(stage)
            (stage/"rgb_snapshots.npz").write_bytes(b"truncated")
            self.s.complete_claim(c,stage.relative_to(self.out).as_posix(),{}, {})
            done = next(self.s.done.iterdir())
            if i<2:
                self.assertIsNone(self.s.promote_done(done,self.epoch))
            else:
                with self.assertRaisesRegex(RuntimeError,"retry limit"):
                    self.s.promote_done(done,self.epoch)
        self.assertFalse((case/"raw-episode.hdf5").exists())
        self.assertTrue((self.s.pool_dir/"failed.json").exists())

    def test_worker_compat_handshake(self):
        meta = dict.fromkeys(gp.FIELDS,"same")
        self.s.write_pool_meta(dict(meta,recovery_config="/host/one"))
        self.s.validate_worker_compat(dict(meta,recovery_config="/other"))
        for key in ("visual_cal","profile_sha256","protocol_version"):
            with self.assertRaisesRegex(RuntimeError,key):
                self.s.validate_worker_compat({**meta,key:"different"})

    def test_gpu_monitor_auto_and_own_stack(self):
        b = dict(index=0,uuid="GPU-test",name="mock",mem_used=99,mem_free=16000,util=0,pids=[])
        sample = Mock()
        monitor = gp.GpuMonitor(sample,lambda:12,lambda p:{1:{"uid":12},2:{"uid":99}}.get(p))
        def discover(second,stack=False):
            sample.side_effect = [[b],[dict(b,**second)]]
            return monitor.discover_eligible_gpus(allow_own_stack=stack,sample_interval=0)
        self.assertEqual(discover({}),[b])
        for changes in (dict(mem_used=100),dict(util=1),dict(pids=[1])):
            self.assertFalse(discover(changes))
        for pid in (2,3):
            self.assertFalse(discover(dict(pids=[pid]),True))
        self.assertTrue(discover(dict(pids=[1],util=50),True))
        sample.side_effect = None
        sample.return_value = [dict(b,pids=[2])]
        self.assertEqual(monitor.check_gpu_contention("GPU-test",[]),"foreign_pid")
        self.assertEqual(monitor.check_gpu_contention("GPU-test",[],True),"foreign_uid")
        sample.return_value = [dict(b,mem_free=10000)]
        self.assertEqual(monitor.check_gpu_contention("GPU-test",[],True),"low_free_vram")

    def test_end_to_end_mock_pool_runner_and_restart(self):
        self.publish()
        _,a = collect.parse_cli(["--out-dir",str(self.out),"--gpus","auto","--local-work-dir",
            str(Path(self.tmp.name)/"work"),"--poll-interval",".02","--lease-ttl","2"])
        monitor = Mock()
        board = dict(uuid="GPU-test",name="mock",index=0,pids=[])
        def discovery(allowed,exclude,*thresholds):
            if monitor.discover_eligible_gpus.call_count==1 or board["uuid"] in exclude:
                return []
            return [board]
        monitor.discover_eligible_gpus.side_effect = discovery
        monitor.check_gpu_contention.return_value = None
        launches = []
        def cmd(b,w,d):
            launches.append(w)
            return [sys.executable,"-B",__file__,"lane",str(self.out),w,str(d),"True" if len(launches)==1 else "False"]
        runner = gp.GpuPoolRunner(self.s,a,monitor,cmd)
        with cf.ThreadPoolExecutor(1) as pool, patch.dict(os.environ,RP_RESTART_DESCRIPTOR_FATAL="1"):
            running = pool.submit(runner.run)
            try:
                end = time.monotonic()+25
                while not any(self.s.done.glob("*.json")):
                    if running.done():
                        running.result()
                        self.fail("runner exited early")
                    self.assertLess(time.monotonic(),end)
                    self.s.reap_stale_leases(2)
                    time.sleep(.02)
                obj = self.s.promote_done(next(self.s.done.iterdir()),self.epoch)
                time.sleep(.1)
                self.assertFalse(running.done())
                gp.atomic_write_json(self.s.pool_dir/"producer_done.json",{})
                running.result(timeout=5)
            finally:
                runner.stop.set()
        self.assertEqual(len(launches),2)
        self.assertFalse(any((runner.root/"gpu_leases").iterdir()))
        report = self.out/"render/render_result.json"
        gp.atomic_write_json(report,collect.pool_report(a,{obj["job_id"]:obj},1,2,self.s))
        r = gp.read(report)
        self.assertEqual((r["verified_views"],r["episodes"],r["W"],r["gpus"]),(3,1,1,["GPU-test"]))
        self.assertEqual(r["pool_jobs"][obj["job_id"]]["worker_id"],launches[1])
        self.assertGreater(r["ep_hr_gpu_active_phases"],0)

    def test_coordinator_resume_complete_and_committed(self):
        case = self.publish()
        self.finish(self.s.claim_next("worker","GPU-test"))
        record = next(self.s.committed.iterdir())
        obj = gp.read(record)
        obj["render_summary"] = dict(wall_s=1,views_verified=3,peak_cam_err=0)
        gp.atomic_write_json(record,obj)
        complete = self.out/"attempts"/"clean-00001-1"/"case"
        completed_row = dict(kind="clean",index=1,case=str(complete),split="train")
        gp.atomic_write_json(complete.parent/"outcome.json",completed_row)
        gp.atomic_write_json(self.out/"train"/complete.parent.name/"COMPLETE.json",{})
        self.s.release_coordinator(self.epoch)
        _,a = collect.parse_cli(["--out-dir",str(self.out),"--gpus","auto","--pool-mode","coordinator",
                                "--no-local-render","--poll-interval",".01"])
        a.roboras_dr = "on"
        identity = dict.fromkeys(gp.FIELDS,"test")
        row = dict(kind="clean",index=0,case=str(case),split="train")
        def producer(*args,jobs,**kwargs):
            self.assertEqual(jobs,[("clean",0)])
            args[5](row)
            return [row]
        with patch.object(collect,"prepare",side_effect=producer), patch.object(collect,"export",
                side_effect=lambda row,out:row), patch.object(collect,"manifests") as manifests:
            collect._run_pool_mode(a,self.out,(2,0,0),identity,[])
        self.assertEqual(len(manifests.call_args.args[1]),2)
        self.assertEqual(gp.read(self.out/"render/render_result.json")["episodes"],2)
        self.assertEqual(gp.read(self.out/"physics.json"),[row,completed_row])
        self.assertFalse(self.s.lock.exists())

    def test_collect_spec_cli_backward_compat(self):
        base = ["--out-dir",str(self.out),"--gpus"]
        cli = lambda *args:collect.parse_cli(base+list(args))[1]
        self.assertEqual((cli("0","1").pool_mode,cli("0 1").gpus),("single",[0,1]))
        self.assertEqual(cli("AUTO").gpus,["auto"])
        for mode in ("worker","coordinator"):
            self.assertEqual(cli("auto","--pool-mode",mode).pool_mode,mode)
        for bad in [("0","0"),("-1",),("auto","1"),("auto","--pool-mode","worker","--no-local-render")]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(*bad)

    def test_nonzero_gpu_index_cmd_and_run_lane_crash_recovery(self):
        from types import SimpleNamespace
        _, a = collect.parse_cli(["--out-dir",str(self.out),"--gpus","auto","--local-work-dir",
            str(Path(self.tmp.name)/"work2"),"--poll-interval",".02","--lease-ttl","2"])
        runner = gp.GpuPoolRunner(self.s, a, monitor=Mock())
        cmd = runner.command(dict(index=2, uuid="GPU-2fb5", name="RTX 5090 D"), "w1", Path(self.tmp.name)/"drain")
        self.assertEqual(cmd[cmd.index("--gpu")+1], "2")
        self.publish()
        class FailingRenderer:
            def render_case_batch(self, case, skip_video, output_dir):
                (output_dir/"partial.bin").write_bytes(b"half")
                raise RuntimeError("warmup failed")
        args = SimpleNamespace(worker_id="w1", gpu_uuid="GPU-2fb5", gpu_name="RTX 5090 D",
                               lease_ttl=2, poll_interval=.01, skip_video=False, drain_file=None)
        with self.assertRaises(RuntimeError):
            gp.run_lane(self.s, args, FailingRenderer())
        self.assertFalse(any(self.s.claimed.glob("*/*.json")))
        requeued = gp.read(self.s.pending/"clean-00000.json")
        self.assertEqual(requeued["pool_retries"], 1)
        self.assertFalse(any(self.out.rglob("_render_attempts/*")))

    def test_silent_zero_exit_lane_fails_fast(self):
        self.publish()
        _, a = collect.parse_cli(["--out-dir",str(self.out),"--gpus","auto","--local-work-dir",
            str(Path(self.tmp.name)/"work3"),"--poll-interval",".02","--lease-ttl","2"])
        monitor = Mock()
        monitor.discover_eligible_gpus.return_value = [dict(uuid="GPU-test", name="mock", index=0, pids=[])]
        monitor.check_gpu_contention.return_value = None
        runner = gp.GpuPoolRunner(self.s, a, monitor, lambda b,w,d: [sys.executable,"-B",__file__,"lane",str(self.out),w,str(d),"crash0"])
        with self.assertRaisesRegex(RuntimeError, "clean=False"):
            runner.run()


if __name__=="__main__" and sys.argv[1:2]==["lane"]:
    fake_lane(*sys.argv[2:6])
