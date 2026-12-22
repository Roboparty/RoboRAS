import json
import unittest
import numpy as np
import mujoco
from r6_abc_control import MoveJ250, StreamingAccelMoveJ
from common_parameters import CommandLimits
from sim_state import RunState, selfcheck_replay15, retune_a_layer, takeover_commands
from adc_perturbation import brake_along_path, check_push_corridor
from dagger_guard import Trigger, sweep_clear
from run_r6_mujoco import adopt_policy_lock

class Tests(unittest.TestCase):
    def test_replay(self):
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint name="j" type="slide"/><geom type="sphere" size=".04"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>')
        d=mujoco.MjData(m)
        rs=RunState()
        def step():
            rs.cmd_idx+=1
            d.ctrl[:]=rs.cmd_idx*.001
            mujoco.mj_step(m,d)
            rs.dense_rows.append({'q':d.qpos.copy(),'t':d.time})
        print('selfcheck_replay15',selfcheck_replay15(m,d,rs,step))
        self.assertEqual(rs.dense_rows,[])

    def test_retune(self):
        params=dict(delay_s=.015,tau_fast_s=.04,tau_slow_s=.06,max_velocity=2.,max_acceleration=5.)
        c=MoveJ250(StreamingAccelMoveJ(params,np.zeros(6)))
        c.command(np.ones(6))
        for _ in range(21): c.advance()
        ticks=c.elapsed_ticks
        print('retune',retune_a_layer(c,3.,15.))
        self.assertEqual(c.elapsed_ticks,ticks)

    def test_brakes(self):
        prev=np.r_[np.zeros(6),.065,np.ones(6)*.4,.035]
        servo={'left':(np.full(6,.04),np.ones(6)), 'right':(np.zeros(6),np.ones(6))}
        path,modes=takeover_commands(prev,servo,{'left':True,'right':False})
        self.assertEqual(modes,{'left':'hold','right':'pullback'})
        mon=CommandLimits(prev)
        for q in path:
            mon.check(q)
            np.testing.assert_array_equal(q[[6,13]],prev[[6,13]])
        np.testing.assert_allclose(path[-1,7:13],1/30)
        hist=np.repeat(np.arange(-2,1)[:,None]*.003,12,axis=1)
        qs=np.repeat(np.arange(1,100)[:,None]*.003,6,axis=1)
        rows=brake_along_path(hist,qs,7)
        mon=CommandLimits(np.zeros(14))
        mon.history=[h.copy() for h in hist]
        for q in [*rows, rows[-1],rows[-1]]:
            mon.check(np.r_[np.full(6,mon.history[-1][0]+.003),.07,q,.07])
        print('brake_peaks',mon.peaks)

    def test_corridor(self):
        points=np.array([[-.05,0,0],[-.01,0,0]])
        xyz=np.zeros(3)
        args=(points,[(0,xyz,.04)],0,xyz,np.array([1,0,0]))
        self.assertTrue(sweep_clear(*args))
        self.assertFalse(sweep_clear(points,[(1,xyz,.04)],*args[2:]))

    def test_midair(self):
        g=Trigger()
        x=dict(remaining=[0],locks=[False],contact=np.zeros((1,2,2),bool),airborne=[True],speeds=[.06],
               tilt=[0.],shift=[0.],target=0,measured=.01,commanded=.01,distance=.1)
        self.assertIsNone(g.update(30,**x))
        self.assertEqual(g.update(31,at_limit=True,**x),'discarded_midair_hold')
        x.update(airborne=[False],speeds=[.01])
        for i in range(3): self.assertIsNone(g.update(32+i,**x))
        self.assertEqual(g.update(35,**x),'empty_grasp')
        x.update(tilt=[8.])
        self.assertEqual(g.update(36,**x),'discarded_tipped')

    def test_polygon_clearance(self):
        square=np.array([[0,0],[1,0],[1,1],[0,1]],float)
        def valid(a,b):
            return check_push_corridor(a,b,None,[],[],outlines=[square],bottle_radius=.04)
        self.assertFalse(valid([-.2,.5],[1.2,.5]))
        self.assertFalse(valid([-.05,.2],[-.05,.8]))
        self.assertTrue(valid([-.056,.2],[-.056,.8]))

    def test_deposit_and_handover(self):
        g=Trigger()
        x=dict(remaining=[0,1],locks=[False,False],contact=np.zeros((2,2,2),bool),
               airborne=[False,False],speeds=[0.,0.],tilt=[0.,0.],shift=[.32,0.],
               inside=[True,False],target=1,measured=.07,commanded=.07,distance=.16)
        self.assertIsNone(g.update(2,**x))
        pos=np.array([-.021,.021])
        st=dict(object=1,positions=pos,lock_tick=120)
        events=[];prefix=[dict(event='lock',arm='right',object=1,tick=120)]
        lock=adopt_policy_lock(1,1,150,st,pos,np.array([[-.04,0],[0,.04]]),
                               np.eye(4),events,prefix)
        self.assertEqual((lock['event']['source'],prefix[-1]['event']),('policy_handover','handover'))
        self.assertEqual([e['tick'] for e in prefix],[120,150])
        self.assertEqual(events[0]['lock_tick'],150)
        with self.assertRaises(ValueError):
            adopt_policy_lock(1,0,150,st,pos,np.zeros((2,2)),np.eye(4),[],[])

    def test_renderer_rotation_boundary(self):
        from contextlib import contextmanager
        from pathlib import Path
        from queue import Queue
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch, MagicMock
        import collect_dagger as sched
        visits=[]
        @contextmanager
        def serving(folder,gpu,uuid):
            visits.append(('open',folder.name))
            try: yield folder.name
            finally: visits.append(('close',folder.name))
        def ep(case,out,opts,client,stream):
            visits.append((case.name,stream))
            return dict(status='policy_or_infrastructure_failure' if case.name=='3' else 'accepted')
        with TemporaryDirectory() as out:
            q=Queue();ev=Queue()
            for v in ['0','1','2','3','4',None]: q.put(v)
            opts=SimpleNamespace(out=Path(out),policy_cmd=None,policy_tcp='localhost:1234')
            with patch.object(sched,'renderer',serving),patch.object(sched,'episode',ep),patch.object(sched,'JsonlTcpPolicy',MagicMock()):
                sched.lane(0,'mock-gpu',opts,q,ev)
            self.assertEqual(ev.qsize(),5)
        self.assertEqual(visits,[('open','session-000'),('0','session-000'),('1','session-000'),
            ('2','session-000'),('close','session-000'),('open','session-001'),('3','session-001'),
            ('close','session-001'),('open','session-002'),('4','session-002'),('close','session-002')])

if __name__=='__main__': unittest.main(verbosity=2)
