"""Offline contract tests. No SDK, motors, Isaac, SciPy or OpenCV required."""
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

MJ = Path(__file__).resolve().parents[1]
PIPE = MJ/'sim2real_align_pipeline'
sys.path.insert(0,str(PIPE))
g = importlib.import_module('4_daily_recal_guard')
capture = importlib.import_module('1_capture_single_pass')
BASE = json.loads(g.BASE.read_bytes())


def functions(path, names, **ns):
    """Load production functions without starting Kit or importing USD extensions."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    import __future__
    exec(compile(tree,str(path),'exec',flags=__future__.annotations.compiler_flag),ns)
    return ns


def evidence():
    poses = ('home','cal','holdout')
    cams = capture.CAM_SERIALS
    cap = dict(strict_color_lock=True, sdk_serials=cams, measured_fps=dict.fromkeys(cams,55.),
               intrinsics={k:dict(serial=v) for k,v in cams.items()},
               camera_color_lock={k:dict(raw_clip253_pct=5.,post_trim_clip253_pct=5.,deviation=.15) for k in cams},
               poses={p:dict(split=p,cameras={k:{} for k in cams},
                             arms={s:dict(steady_error_rad=.025) for s in g.SIDES}) for p in poses})
    mask = dict(dt=3.,iou=.7,median=3.,sim_px=300,real_px=310)
    metric = dict(head_med=3.,left_arm_iou=.7,right_arm_dt=3.,home_edge_dt=3.,
                  wrists={p+'_'+s:dict(mask) for p in poses for s in g.SIDES},
                  head={p+'_'+s:dict(mask) for p in poses[1:] for s in g.SIDES},
                  edges={'home_'+s:dict(dt=3.,angle=.2) for s in g.SIDES})
    summary = {k:copy.deepcopy(metric) for k in ('base_same_xyz','cand_same_xyz')}
    return cap,dict(daily_recal_summary=summary,daily_gate=g.daily_gates(summary),holdout_poses=['holdout'],cal_poses=['cal'])


def effective():
    p=copy.deepcopy(BASE)
    for k in ('q_zero_delta_rad','q_zero_delta_deg','base_delta_6dof'):
        p[k]={s:[0.]*6 for s in g.SIDES}
    return p


class DailyGuardTests(unittest.TestCase):
    def test_noncommuting_frames(self):
        base = effective()
        v = np.array([.003,-.004,.006,.011,-.024,.018])
        D = g.se3_from_6dof(v)
        A = g.se3_from_6dof([.03,.06,-.01,.44,-.65,.17])
        self.assertFalse(np.allclose(A@D,D@A))
        p = copy.deepcopy(base)
        for profile, transform in ((base,A),(p,A@D)):
            profile['cam_high_delta_6dof']=g.vec6_from_se3(transform).tolist()
            for s in g.SIDES:
                profile['T_link_camera_anchored'][s]=transform.tolist()
                profile['wrist_bracket_delta_6dof'][s]=g.vec6_from_se3(D@A if profile is p else A).tolist()
        for k,row in g.compute_delta_vs_base(base,p).items():
            np.testing.assert_allclose(row['delta_6dof'],v,atol=1e-14)
            r = g.radii(g.BOUNDS,k.split('_')[-1])
            self.assertAlmostEqual(row['max_bound_usage'],max(abs(v)/r))

    def test_rotation_extremes(self):
        axis=np.array([-.4,.2,.9]); axis/=np.linalg.norm(axis)
        for t in (0,1e-11,.78,np.pi-1e-9,np.pi,np.pi+1e-7):
            R=g.rodrigues_from_rotvec(t*axis)
            np.testing.assert_allclose(g.rodrigues_from_rotvec(g.rotvec_from_rotmat(R)),R,atol=1e-12)

    def test_real_r2_and_boundaries(self):
        self.assertEqual(g.sha256(g.BASE),'220e38d447842af64dd41fbf162c7a76e93a0821f9b65a06779daf194b2bb64e')
        p = effective()
        report=g.evaluate_guard(BASE,p,allow_profile_only=True)
        self.assertEqual(report['decision'],'BLOCK_INCOMPLETE_EVIDENCE')
        self.assertEqual(report['exit_code'],20)
        self.assertTrue(all(r['trans_mm']==r['rot_deg']==0 for r in report['delta_vs_base'].values()))
        cap,verify=evidence()
        self.assertEqual(g.evaluate_guard(BASE,p,cap,verify)['decision'],'KEEP_R2')
        B=g.se3_from_6dof(BASE['wrist_bracket_delta_6dof']['left'])
        for ratio,code,decision in ((.30,0,'KEEP_R2'),(.3001,10,'DRIFT_DEPLOY_RESET_OR_COLLECT_NEW'),
                                    (.5,10,'DRIFT_DEPLOY_RESET_OR_COLLECT_NEW'),(.5001,20,'ESCALATE_METRIC_RECAL')):
            d=g.se3_from_6dof([0.,0.,0.,0.,np.deg2rad(5*ratio),0.])
            p['wrist_bracket_delta_6dof']['left']=g.vec6_from_se3(d@B).tolist()
            result=g.evaluate_guard(BASE,p,cap,verify)
            self.assertEqual((result['exit_code'],result['decision']),(code,decision))

    def test_fail_closed(self):
        for key in ('q_zero_delta_rad','base_delta_6dof','baseline_offset_anchored_rad','gripper_mapping_mm',
                    'finger_mesh_local_transforms','finger_offsets','table_edge_world_m','T_link_camera_anchored'):
            p=effective()
            del p[key]
            with self.subTest(key=key):
                self.assertEqual(g.evaluate_guard(BASE,p,allow_profile_only=True)['decision'],'ESCALATE_METRIC_RECAL')
        for bad in (float('nan'),-1.,1.05):
            p=effective()
            p['T_link_camera_anchored']['left'][0][0]=bad
            self.assertEqual(g.evaluate_guard(BASE,p,*evidence())['exit_code'],20)
        for defect in ('fps','wb','clip','pose','error','digest','gate','empty','metric'):
            cap,rep=evidence()
            if defect=='fps': cap['measured_fps']['right_wrist']=54.999
            if defect=='wb': cap['camera_color_lock']['head']['deviation']=None
            if defect=='clip': cap['camera_color_lock']['head']['raw_clip253_pct']=5.00001
            if defect=='pose': del cap['poses']['home']['cameras']['head']
            if defect=='error': cap['poses']['home']['arms']['left']['steady_error_rad']=.02501
            if defect=='digest': rep['profile_sha256']='wrong'
            if defect=='gate': rep['daily_gate']={}
            if defect=='empty': rep['daily_recal_summary']['cand_same_xyz']['wrists']={}
            if defect=='metric': rep['daily_recal_summary']['cand_same_xyz']['right_arm_dt']=float('nan')
            with self.subTest(defect=defect):
                self.assertEqual(g.evaluate_guard(BASE,effective(),cap,rep)['exit_code'],20)

    def test_absolute_wrist_policy_requires_independent_approval(self):
        cap,rep=evidence()
        rep['daily_recal_summary']['cand_same_xyz']['wrists']['home_right'].update(dt=5.,iou=.64)
        policy={'right':dict(dt_px=5.,iou=.64)}
        rep['wrist_pass_tolerances']=policy
        rep['daily_gate']=g.daily_gates(rep['daily_recal_summary'],policy)
        self.assertEqual(g.evaluate_guard(BASE,effective(),cap,rep)['exit_code'],20)
        self.assertEqual(g.evaluate_guard(BASE,effective(),cap,rep,wrist_pass_tolerances=policy)['exit_code'],0)

    def test_cli_evidence_identity(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            p,cap,rep=effective(),*evidence()
            paths=[d/k for k in ('p.json','cap.json','verify.json')]
            for path,data in zip(paths,(p,cap,rep)):
                if data is rep:
                    data['profile_sha256']=g.sha256(paths[0])
                path.write_text(json.dumps(data))
            cmd=[sys.executable,str(PIPE/'4_daily_recal_guard.py'),'--profile',str(paths[0]),'--out-dir',str(d)]
            for extra,code in [(['--allow-profile-only'],20),(['--real-capture',str(paths[1]),'--verify-report',str(paths[2])],0)]:
                res=subprocess.run(cmd+extra,capture_output=True,text=True)
                self.assertEqual(res.returncode,code,res.stderr)
                self.assertEqual(json.loads((d/'daily_recal_decision.json').read_bytes())['exit_code'],code)


class PipelineTests(unittest.TestCase):
    def test_entry_points(self):
        for path in PIPE.glob('*.py'):
            tree=ast.parse(path.read_text(encoding='utf-8'))
            if path.name.startswith(('0_','2_')):
                self.assertIn('os',[a.name for n in tree.body if isinstance(n,ast.Import) for a in n.names])
        self.assertIn('arms',json.loads((PIPE/'workcell_default.json').read_bytes()))
        sh=(PIPE/'run_daily_recal.sh').read_bytes()
        self.assertNotIn(b'\r',sh)
        self.assertNotIn(b'--promote-to',sh)
        for code in (0,10,20):
            self.assertIn(f'{code})'.encode(),sh)
        for path in g.FROZEN:
            with self.assertRaises(ValueError):
                g.safe_output(path)

    def test_decoder(self):
        buf=np.zeros((360,1936),np.uint8)
        buf[:,:1920]=123
        out=capture.decode_realsense_color_frame(buf.tobytes(),'bgr8',640,360)
        self.assertEqual(out.shape,(360,640,3))
        self.assertTrue(np.all(out==123))
        for data,fmt,w in ((buf,'z16',640),(buf,'bgr8',320),(buf[:,:100].copy(),'bgr8',640),
                           (np.zeros((360,640,2),np.uint8),'bgr8',640)):
            with self.assertRaises(ValueError):
                capture.decode_realsense_color_frame(data,fmt,w,360)

    def test_camera_first_and_passive(self):
        events = []
        class Pipe:
            def start(self,config):
                prof=MagicMock()
                prof.get_device.return_value.get_info.return_value=config.serial
                prof.get_stream.return_value.fps.return_value=60
                intr=SimpleNamespace(width=640,height=360,fx=420.,fy=420.,ppx=320.,ppy=180.,coeffs=[0.]*5)
                prof.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value=intr
                events.append('open')
                return prof
            def stop(self): events.append('stop')
            def wait_for_frames(self): return self
            def get_color_frame(self): return None
        class Config:
            def enable_device(self,serial): self.serial=serial
            def enable_stream(self,*a): pass
        rs=SimpleNamespace(context=lambda:None,pipeline=lambda _:Pipe(),config=Config,stream=SimpleNamespace(color=1),
                           format=SimpleNamespace(yuyv=1),camera_info=SimpleNamespace(serial_number=1))
        class Arm:
            def __init__(self,**kw): events.append('arm')
            def ConnectPort(self,**kw): events.append('connect')
            def DisconnectPort(self,**kw): events.append('disconnect')
            def GetArmJointMsgs(self):
                events.append('read')
                return SimpleNamespace(joint_state=SimpleNamespace(**{'joint_'+str(i):0 for i in range(1,7)}))
            # No writable commands implemented; any attempt is a test failure.
        modules={'cv2':MagicMock(),'pyrealsense2':rs,'piper_sdk':SimpleNamespace(C_PiperInterface_V2=Arm),
                 'ras.robots.piper.ownership':SimpleNamespace(DeviceLocks=MagicMock(),assert_idle=MagicMock())}
        for passive,fail in ((False,True),(True,False)):
            events.clear()
            def lock(*args):
                self.assertEqual(events,['open']*3)
                events.append('lock')
                if fail: raise RuntimeError('lock failed')
                return {},{}
            with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules,modules), \
                patch.object(capture,'resolve_can_map',return_value={'left':'can0','right':'can1'}), \
                patch.object(capture,'decode_realsense_color_frame'), patch.object(capture,'apply_deploy_color_lock',lock), \
                patch.object(capture.time,'sleep'),patch.object(sys,'argv',['capture','--out-dir',d]+
                    (['--color-lock-only','--passive-joints'] if passive else [])):
                if fail:
                    with self.assertRaisesRegex(RuntimeError,'lock failed'): capture.main()
                    self.assertNotIn('arm',events)
                else:
                    self.assertEqual(capture.main(),0)
                    self.assertEqual(events.count('read'),2)
                    self.assertLess(events.index('stop'),events.index('disconnect'))
                self.assertEqual(events.count('stop'),3)

    def test_clean_mae_empty_masks(self):
        # Conversion is channel reversal; use the real wrist selector with synthetic masks.
        v=functions(PIPE/'3_verify_holdout.py',('eval_clean_mae','eval_clean_mae_detail'),np=np,
                    cv2=SimpleNamespace(cvtColor=lambda x,_:x[:,:,::-1],COLOR_BGR2RGB=1),
                    _clean_wrist_mask=lambda x:x[:,:,0]>0)
        a=np.zeros((360,640,3),np.uint8)
        b=np.full_like(a,100)
        a[0,:49]=120
        row=v['eval_clean_mae_detail'](a,b,'left_camera')
        self.assertEqual((row['sim_px'],row['value']),(49,None))
        a[0,49]=120
        self.assertEqual(v['eval_clean_mae'](a,b,'left_camera'),20)

    def test_yuyv_conversion(self):
        try:
            import cv2
        except ImportError:
            self.skipTest('OpenCV unavailable for color conversion')
        buf=np.zeros((360,1296),np.uint8)
        buf[:,:1280:2]=235
        buf[:,1:1280:2]=128
        self.assertTrue((capture.decode_realsense_color_frame(buf,'yuyv',640,360)==255).all())
        u16=buf[:,:1280].view(np.uint16).reshape(360,640)
        self.assertTrue((capture.decode_realsense_color_frame(u16,'yuyv',640,360)==255).all())

    def test_real_matched_gate_and_cache(self):
        vis=MJ/'sim2real_visual_cal.py'
        ns=functions(vis,('_resolve_mode','_profile_path','profile_sha256','_load_profile',
                          'apply_sim2real_usd_calibration','apply_sim2real_runtime_calibration'),
                     Path=Path,np=np,os=os,json=json,copy=copy,hashlib=hashlib,_PROFILE_CACHE={},
                     DEFAULT_PROFILE_PATH=g.BASE,Gf=SimpleNamespace(Vec3f=lambda *a:a),
                     _set_shader_input=lambda *a:False)
        check=functions(MJ/'render_isaac_r6_61.py',('_check_calibration_status',),
                        _resolve_mode=ns['_resolve_mode'],os=os)['_check_calibration_status']
        usd,rt=ns['apply_sim2real_usd_calibration'],ns['apply_sim2real_runtime_calibration']
        stage=SimpleNamespace(GetPrimAtPath=lambda p:None)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'RP_VISUAL_CAL_CAM':'on'}):
            f=Path(d)/'profile.json'
            for mode in ('real_matched','off','geometry_only'):
                os.environ['RP_VISUAL_CAL']=mode
                us=usd(stage,profile_path=f if mode!='geometry_only' else '')
                runtime=rt(None,profile_path=f)
                if mode=='real_matched':
                    self.assertEqual(us['reason'],'missing_profile')
                    with self.assertRaises(RuntimeError): check(us,runtime)
                    with self.assertRaises(RuntimeError): check({'applied':True},runtime)
                else: check(us,runtime)
            os.environ['RP_VISUAL_CAL']='real_matched'
            os.environ['RP_VISUAL_CAL_CAM']='off'
            check({'applied':True},{'applied':False})
            f.write_text('{"v":1}')
            self.assertEqual(ns['_load_profile'](f)['v'],1)
            f.write_text('{"v":22}')
            self.assertEqual(ns['_load_profile'](f)['v'],22)
            os.environ['RP_VISUAL_CAL_CAM']='on'
            profile={'target_pkg_id':'package-id','T_link_camera_anchored':BASE['T_link_camera_anchored']}
            f.write_text(json.dumps(profile))
            arms={s:{} for s in g.SIDES}
            runtime=SimpleNamespace(root=Path(d)/'package-id/fast/package/scene',model={'layer_frozen':{'arms':arms}},update_cameras=lambda:None)
            status=rt(runtime,profile_path=f)
            self.assertTrue(status['applied'])
            self.assertEqual(status['profile_sha256'],g.sha256(f))
            self.assertEqual(arms['left']['T_link_camera'],profile['T_link_camera_anchored']['left'])
            runtime.root=Path(d)/'wrong/fast/package/scene'
            self.assertEqual(rt(runtime,profile_path=f)['reason'],'package_mismatch')

    def test_solve_daily_default_nominal_fingers_and_safety_guard(self):
        # 1. Verify 2_solve_alignment resolves --nominal-fingers default safely in daily mode.
        src = (PIPE / '2_solve_alignment.py').read_text(encoding='utf-8')
        self.assertIn("default=None", src)
        self.assertIn("args.nominal_fingers = 'none'", src)
        # 2. Verify assert_motion_entry_safe blocks teaching/MIT (V2 0x04 & V3 0x06)/unknown modes.
        for bad in (
            {'ctrl_mode': 2, 'arm_status': 0, 'mode_feed': 0, 'teach_status': 1, 'err_code': 0},
            {'ctrl_mode': 3, 'arm_status': 0, 'mode_feed': 1, 'teach_status': 0, 'err_code': 0},
            {'ctrl_mode': 1, 'arm_status': 0, 'mode_feed': 4, 'teach_status': 0, 'err_code': 0},
            {'ctrl_mode': 1, 'arm_status': 0, 'mode_feed': 6, 'teach_status': 0, 'err_code': 0},
            {'ctrl_mode': 1, 'arm_status': 0, 'mode_feed': -1, 'teach_status': 0, 'err_code': 0},
            {'ctrl_mode': 1, 'arm_status': 0, 'mode_feed': 1, 'teach_status': -1, 'err_code': 0},
            {'ctrl_mode': 1, 'arm_status': 0, 'mode_feed': 1, 'teach_status': 1, 'err_code': 0},
            {'ctrl_mode': 1, 'arm_status': 11, 'mode_feed': 1, 'teach_status': 0, 'err_code': 0},
            {'ctrl_mode': 1, 'arm_status': 1, 'mode_feed': 1, 'teach_status': 0, 'err_code': 0},
        ):
            with self.assertRaises(RuntimeError):
                capture.assert_motion_entry_safe(bad, 'left')
        capture.assert_motion_entry_safe({'ctrl_mode': 1, 'arm_status': 0, 'mode_feed': 1, 'teach_status': 0, 'err_code': 0}, 'left')

    def test_check_only_guard_three_states(self):
        cap, verify = evidence()
        cap_sha = hashlib.sha256(json.dumps(cap).encode()).hexdigest()
        base_sha = g.sha256(g.BASE)
        check_rep = {
            'check_thresholds': g.merge_check_thresholds(),
            'base_profile_sha256': base_sha,
            'real_capture_sha256': cap_sha,
            'holdout_poses': verify['holdout_poses'],
            'cal_poses': verify['cal_poses'],
            'daily_recal_summary': {'base_same_xyz': copy.deepcopy(verify['daily_recal_summary']['base_same_xyz'])},
        }
        # Green pass -> 0
        res0 = g.evaluate_check_only(BASE, cap, check_rep, base_sha256=base_sha, capture_sha256=cap_sha)
        self.assertEqual((res0['exit_code'], res0['decision']), (0, 'KEEP_R2_SKIP_RECAL'))
        # Missing or mismatched SHA identity -> 20
        no_sha_rep = copy.deepcopy(check_rep)
        del no_sha_rep['real_capture_sha256']
        self.assertEqual(g.evaluate_check_only(BASE, cap, no_sha_rep, base_sha256=base_sha, capture_sha256=cap_sha)['exit_code'], 20)
        # Invalid thresholds fail closed to 20 instead of raising
        self.assertEqual(g.evaluate_check_only(BASE, cap, check_rep, thresholds={'green': {'bad_key': 1.0}})['exit_code'], 20)
        # Excessive twist edge drift -> 20
        twist_cap = copy.deepcopy(cap)
        twist_cap['poses']['holdout_2_twist_grip'] = copy.deepcopy(cap['poses']['holdout'])
        del twist_cap['poses']['holdout']
        twist_rep = copy.deepcopy(check_rep)
        twist_rep['holdout_poses'] = ['holdout_2_twist_grip']
        tsum = twist_rep['daily_recal_summary']['base_same_xyz']
        for grp in ('head', 'wrists'):
            for s in g.SIDES:
                tsum[grp]['holdout_2_twist_grip_' + s] = tsum[grp].pop('holdout_' + s)
        for s in g.SIDES:
            tsum['edges']['holdout_2_twist_grip_' + s] = {'dt': 100.0, 'angle': 30.0}
        self.assertEqual(g.evaluate_check_only(BASE, twist_cap, twist_rep)['exit_code'], 20)
        # Yellow visual drift -> 10
        yellow_rep = copy.deepcopy(check_rep)
        for s in g.SIDES:
            yellow_rep['daily_recal_summary']['base_same_xyz']['head']['holdout_' + s]['median'] = 9.5
        yellow_rep['daily_recal_summary']['base_same_xyz']['head_med'] = 9.5
        res10 = g.evaluate_check_only(BASE, cap, yellow_rep, base_sha256=base_sha, capture_sha256=cap_sha)
        self.assertEqual((res10['exit_code'], res10['decision'], res10['collect_action']), (10, 'NEED_VISUAL_RECAL_OR_RESET', 'RUN_VISUAL_RECAL'))
        # Red excessive drift -> 20
        red_rep = copy.deepcopy(check_rep)
        for s in g.SIDES:
            red_rep['daily_recal_summary']['base_same_xyz']['head']['holdout_' + s]['median'] = 14.0
        red_rep['daily_recal_summary']['base_same_xyz']['head_med'] = 14.0
        res20 = g.evaluate_check_only(BASE, cap, red_rep, base_sha256=base_sha, capture_sha256=cap_sha)
        self.assertEqual((res20['exit_code'], res20['decision']), (20, 'ESCALATE_METRIC_RECAL'))
        # Fail-closed when evidence missing or masks empty
        self.assertEqual(g.evaluate_check_only(BASE, None, check_rep)['exit_code'], 20)
        empty_rep = copy.deepcopy(check_rep)
        empty_rep['daily_recal_summary']['base_same_xyz']['wrists']['home_left']['sim_px'] = 10
        self.assertEqual(g.evaluate_check_only(BASE, cap, empty_rep)['exit_code'], 20)
        # CLI --check-only smoke
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            cap_p, rep_p = dp / 'cap.json', dp / 'check_rep.json'
            cap_p.write_text(json.dumps(cap), encoding='utf-8')
            cli_rep = copy.deepcopy(check_rep)
            cli_rep['real_capture_sha256'] = g.sha256(cap_p)
            rep_p.write_text(json.dumps(cli_rep), encoding='utf-8')
            rc = subprocess.call([sys.executable, str(PIPE / '4_daily_recal_guard.py'), '--check-only',
                                  '--real-capture', str(cap_p), '--verify-report', str(rep_p), '--out-dir', str(dp / 'out')])
            self.assertEqual(rc, 0)
            self.assertTrue((dp / 'out/daily_check_decision.json').is_file())

    def test_wrist_distortion_projection_and_roboras_intrinsics(self):
        te_ns = functions(PIPE / 'table_edge.py', ('project_points', 'project'), np=np)
        K = np.array([[454.0, 0.0, 327.8], [0.0, 454.8, 184.7], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam = np.eye(4, dtype=np.float64)
        # Edge strictly in front of camera (z=+0.6) and off-axis (y=+0.15) to exercise distorted SVD fit.
        line_pts = [[-0.25, 0.15, 0.6], [0.25, 0.15, 0.6]]
        # Backward compatibility when D is None or zero.
        eq_none = te_ns['project'](line_pts, cam, K)
        eq_zero = te_ns['project'](line_pts, cam, K, dist_coeffs=np.zeros(5))
        np.testing.assert_allclose(eq_none, eq_zero, atol=1e-12)
        # Non-zero RoboRAS D shifts point & visible off-axis horizon projections noticeably.
        D = np.array([0.158686938, -0.511874224, 0.0, 0.0, 0.502806260], dtype=np.float64)
        pts = np.array([[0.0, 0.0, 0.5], [0.2, 0.15, 0.5]], dtype=np.float64)
        uv0 = te_ns['project_points'](pts, K, None)
        uvD = te_ns['project_points'](pts, K, D)
        np.testing.assert_allclose(uv0[0], [327.8, 184.7], atol=1e-9)
        np.testing.assert_allclose(uvD[0], [327.8, 184.7], atol=1e-9)
        self.assertGreater(np.linalg.norm(uvD[1] - uv0[1]), 1.5)
        eq_dist = te_ns['project'](line_pts, cam, K, dist_coeffs=D)
        self.assertEqual(eq_dist.shape, (3,))
        self.assertAlmostEqual(float(np.linalg.norm(eq_dist[:2])), 1.0, places=9)
        self.assertFalse(np.allclose(eq_dist, eq_none, atol=1e-3))
        # Solver defaults to RoboRAS wrist intrinsics and extracts native 640x360 K + D.
        solve_src = (PIPE / '2_solve_alignment.py').read_text(encoding='utf-8')
        self.assertIn("default='roboras'", solve_src)
        self.assertIn("'wrists_only'", solve_src)
        self.assertIn("--refit-wrist-slide", solve_src)
        # Edge detector allows partial fingertip touch across up to 30% of the line.
        edge_src = (PIPE / 'table_edge.py').read_text(encoding='utf-8')
        self.assertIn("np.mean(valid)) < 0.70", edge_src)
        rt = SimpleNamespace(cameras={
            'left_wrist': {'native': {'width': 1280, 'height': 720, 'K': [[890.5684, 0.0, 644.6262], [0.0, 895.6970, 390.2062], [0.0, 0.0, 1.0]], 'D': [0.0939, -0.2993, 0.0, 0.0, 0.2583]}, 'authored_pinhole': {'pinhole_K': [[893.0, 0.0, 644.6], [0.0, 893.0, 390.2], [0.0, 0.0, 1.0]]}},
            'right_wrist': {'native': {'width': 1280, 'height': 720, 'K': [[907.9962, 0.0, 655.6047], [0.0, 909.6237, 369.3249], [0.0, 0.0, 1.0]], 'D': [0.1587, -0.5119, 0.0, 0.0, 0.5028]}, 'authored_pinhole': {'pinhole_K': [[908.8, 0.0, 655.6], [0.0, 908.8, 369.3], [0.0, 0.0, 1.0]]}},
        })
        load_fn = functions(PIPE / '2_solve_alignment.py', ('load_real_intrinsics',), json=json, np=np, W=640, H=360)['load_real_intrinsics']
        K_map, D_map, meta = load_fn({'intrinsics': {}}, Path('.'), rt, source='roboras')
        self.assertAlmostEqual(float(K_map['left'][0, 0]), 445.2842, places=3)
        self.assertAlmostEqual(float(K_map['right'][1, 2]), 184.66245, places=3)
        np.testing.assert_allclose(D_map['right'], [0.1587, -0.5119, 0.0, 0.0, 0.5028], atol=1e-9)
        self.assertEqual(meta['right']['source'], 'roboras_pkg_native')


if __name__=='__main__':
    unittest.main()
