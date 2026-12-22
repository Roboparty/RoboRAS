"""Per-command disturbances; all positions and wrench components are in world axes."""
from dataclasses import dataclass, field
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

DT = .004

@dataclass
class PushCfg:
    disp_range_m: tuple = (.022,.040)
    duration_ticks: int = 85
    h_apply_m: float = .005
    kp_xy: float = 160.
    kd_xy: float = 28.
    ki_xy: float = 12.
    mu_ff: float = 1.05
    force_cap_scale: float = 2.6
    max_tilt_deg: float = 8.
    max_other_shift_mm: float = 3.
    settle_lin_speed_m_s: float = .005
    settle_ang_speed_rad_s: float = .05
    settle_confirm_ticks: int = 25
    settle_max_ticks: int = 500
    disp_brake_thresh_m: float = .005

@dataclass
class PushState:
    bid: int
    p_start_xy: np.ndarray
    target_xy: np.ndarray
    collision_bottom_actor_m: float
    mass_kg: float
    integral_err: np.ndarray = field(default_factory=lambda: np.zeros(2))
    tick_in_push: int = 0
    finished: bool = False
    aborted_reason: str | None = None
    neighbors: dict = field(default_factory=dict)
    peak_tilt_deg: float = 0.
    peak_other_mm: float = 0.


def window_entered(tcp_dist_hist, lo=.11, hi=.16):
    return len(tcp_dist_hist)>=2 and tcp_dist_hist[-2]>hi>=tcp_dist_hist[-1]>=lo


def mesh_outline(m,d,bid):
    """World XY convex envelope of the collision meshes, including the basket interior."""
    from scipy.spatial import ConvexHull
    points=[]
    for g in np.flatnonzero(m.geom_bodyid==bid):
        if not (m.geom_conaffinity[g] or m.geom_contype[g]): continue
        if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('unexpected non-mesh obstacle '+str(g))
        i=m.geom_dataid[g]
        k=m.mesh_vertadr[i]
        verts=m.mesh_vert[k:k+m.mesh_vertnum[i]]
        world=verts @ d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        points.extend(world[:,:2])
    xy=np.asarray(points)
    return xy[ConvexHull(xy).vertices]


def check_push_corridor(p_start_xy, target_xy, bin_xy, other_bottle_xys, clutter_xy_r_list,
                        clearance_m=.015, *, bottle_radius=.04, bin_radius=.15, outlines=()):
    a, b = map(np.asarray,(p_start_xy,target_xy))
    delta = b-a
    dd = float(delta@delta)
    if dd == 0:
        return False
    obstacles = list(clutter_xy_r_list)
    if bin_xy is not None: obstacles.append((bin_xy,bin_radius))
    for poly in outlines:
        e=np.roll(poly,-1,axis=0)-poly
        def cross(u,v): return u[...,0]*v[...,1]-u[...,1]*v[...,0]
        l,r=cross(e,a-poly),cross(e,b-poly)
        if np.all(l>=0) or np.all(r>=0): return False
        s=cross(delta,poly-a)
        if np.any((l*r<=0)&(s*np.roll(s,-1)<=0)): return False
        def point_edge(p):
            t=np.clip(np.sum((p-poly)*e,axis=1)/np.sum(e*e,axis=1),0.,1.)
            return np.linalg.norm(p-poly-t[:,None]*e,axis=1).min()
        t=np.clip((poly-a)@delta/dd,0.,1.)
        if min(point_edge(a),point_edge(b),np.linalg.norm(poly-a-t[:,None]*delta,axis=1).min()) < bottle_radius+clearance_m:
            return False
    for xy in other_bottle_xys:
        obstacles.append(xy if np.ndim(xy[0]) else (xy,.04))
    for xy,r in obstacles:
        xy = np.asarray(xy)
        proj = a + delta*np.clip((xy-a)@delta/dd,0.,1.)
        if np.linalg.norm(xy-proj) < r + bottle_radius + clearance_m:
            return False
    return True


def velocity(m, d, bid):
    v = np.empty(6)
    mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,bid,v,0)
    return v


def guard_push(d, st, cfg):
    up = d.xmat[st.bid].reshape(3,3)[:,1]
    tilt = np.rad2deg(np.arccos(np.clip(up[2],-1.,1.)))
    shift = max((np.linalg.norm(d.xpos[b]-x)*1000 for b,x in st.neighbors.items()),default=0.)
    st.peak_tilt_deg = max(st.peak_tilt_deg,float(tilt))
    st.peak_other_mm = max(st.peak_other_mm,float(shift))
    if tilt >= cfg.max_tilt_deg or shift > cfg.max_other_shift_mm:
        st.aborted_reason = 'tipped' if tilt >= cfg.max_tilt_deg else 'other_moved'
        raise ValueError(f'fault {st.aborted_reason}: tilt_deg={tilt:.5f}, neighbor_mm={shift:.5f}')


def adc_push_step(m,d,bid,st,cfg):
    if bid != st.bid or st.finished or st.aborted_reason:
        raise ValueError('invalid push state')
    guard_push(d,st,cfg)
    u = (1+st.tick_in_push)/cfg.duration_ticks
    dur = cfg.duration_ticks*DT
    delta = st.target_xy-st.p_start_xy
    ref = st.p_start_xy + delta*(u**3*(10-15*u+6*u*u))
    ref_v = delta * (30*u*u*(1-u)**2 / dur)
    e = ref - d.xpos[bid,:2]
    v = velocity(m,d,bid)[3:5]
    weight = st.mass_kg*np.linalg.norm(m.opt.gravity)
    ff = cfg.mu_ff*weight*delta/np.linalg.norm(delta)
    trial = st.integral_err + DT*e
    f = ff + cfg.kp_xy*e + cfg.kd_xy*(ref_v-v) + cfg.ki_xy*trial
    cap = cfg.force_cap_scale*weight
    norm = np.linalg.norm(f)
    if norm <= cap or e@f <= 0:
        st.integral_err[:] = trial
    if norm > cap:
        f *= cap/norm
    F = np.r_[f,0.]
    up = d.xmat[bid].reshape(3,3)[:,1]
    p = d.xpos[bid] + (st.collision_bottom_actor_m + cfg.h_apply_m)*up
    st.tick_in_push += 1
    st.finished = st.tick_in_push == cfg.duration_ticks
    return np.r_[F,np.cross(p-d.xipos[bid],F)]


def brake_along_path(hist3,remaining_qs,arm_col,limits=None):
    """Reparameterize sampled joint curve; include entry and terminal holds in FD checks."""
    from common_parameters import LIMITS
    limits = np.asarray(list(LIMITS.values()) if limits is None else limits)
    hist = np.asarray(hist3,float)
    if hist.shape == (3,12):
        i = 0 if arm_col==0 else 6
        hist = hist[:,i:i+6]
    elif hist.shape == (3,14):
        hist = hist[:,arm_col:arm_col+6]
    qs = np.asarray(remaining_qs,float)
    if hist.shape != (3,6) or qs.ndim!=2 or qs.shape[1]!=6 or not len(qs):
        raise ValueError('fault missing path history')
    curve = CubicSpline(np.arange(-2,len(qs)+1), np.vstack([hist,qs]),axis=0)
    for n in range(4,2*len(qs)+1):
        # ds/dt = 1 - smoothstep(t/n), with zero acceleration at both boundaries.
        u = np.arange(1,n+1)/n
        path = curve(n*(u - u**3 + .5*u**4))
        full = np.vstack([hist,path,path[-1],path[-1]])
        if all(np.max(abs(np.diff(full,n=k,axis=0))) <= (bound+1e-7)*DT**k
               for k,bound in enumerate(limits,1)):
            return path
    raise ValueError('fault no legal brake before end of approach')
