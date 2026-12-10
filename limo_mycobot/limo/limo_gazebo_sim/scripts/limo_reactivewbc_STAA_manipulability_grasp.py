#!/usr/bin/env python3
"""
Reactive Whole-Body Controller — Limo + MyCobot (Advanced MotM Architecture)
=============================================================================
Implements Burgess (2024) "Manipulation On-The-Move" methodology with:
  1. Whole-Body Manipulability gradient in QP (w_m term)
  2. Slack variables in QP for soft constraint relaxation
  3. Hard velocity-damper obstacle constraints (Eq. 2.7/2.8 from thesis)
  4. Circular ring candidate base-pose sampling
  5. Multi-phase failure recovery (pre-failure, confirmed, re-attempt)
  6. STAA* local planner for obstacle-aware base navigation
  7. Global A* path planner with PathRTR heuristic
  8. Full RViz visualisation (same topics/markers as limo_reactive_wbc.py)

Usage:
    ros2 run limo_gazebo_sim limo_reactive_STAA_wbc_manipulability.py \\
        --target-x 1.5 --target-y 0.5 --target-z 0.3

Reference: Burgess-Limerick B. (2024). PhD Thesis, QUT.
           Missura et al. (2022). STAA* (IROS 2022).
"""

import argparse, math, time, heapq
import numpy as np
import PyKDL

import rclpy, rclpy.executors, rclpy.parameter
from rclpy.node import Node

from geometry_msgs.msg import Twist, Point, TransformStamped
from sensor_msgs.msg import JointState, LaserScan
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
from builtin_interfaces.msg import Duration
from nav_msgs.msg import Odometry
import tf2_ros

try:
    import osqp
    from scipy import sparse
    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False

# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════
JOINT_LIMITS = [
    (-2.88,  2.88), (-2.36,  2.36), (-2.53,  2.53),
    (-2.88,  2.88), (-2.88,  2.88), (-3.05,  3.05),
]
MAX_QDOT   = [2.0]*6
CARRY_POSE = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',    'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1',   'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3',   'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2',   'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller',  1.0),
]

# Velocity-damper tuning (Burgess thesis §6 / Eq. 2.7)
OBS_DS   = 0.20   # safety margin (hard stop)
OBS_DI   = 0.55   # influence distance (damper activates)
OBS_XI   = 0.6    # damper gain ξ

# Candidate ring sampling
RING_RADII   = [0.30, 0.40, 0.50]   # metres from target
RING_N_THETA = 12                    # angles per ring

# ═══════════════════════════════════════════════════════════════════════
# Kinematics
# ═══════════════════════════════════════════════════════════════════════
def build_mycobot_chain(tcp_z: float = 0.082) -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(0,0,1.57079633), PyKDL.Vector(0,0,0.15))))
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),  PyKDL.Frame(R(0,0,0),           PyKDL.Vector(0,0,0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),  PyKDL.Frame(R(0,1.5708,-1.5708),PyKDL.Vector(0,0,0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),  PyKDL.Frame(R(0,0,0),           PyKDL.Vector(-0.1104,0,0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),  PyKDL.Frame(R(0,0,-1.5708),     PyKDL.Vector(-0.096,0,0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),  PyKDL.Frame(R(1.5708,-1.5708,0),PyKDL.Vector(0,-0.07318,0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),  PyKDL.Frame(R(-1.5708,0,0),     PyKDL.Vector(0,0.0456,0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("tcp",PyKDL.Joint(PyKDL.Joint.Fixed),  PyKDL.Frame(PyKDL.Rotation.Identity(), PyKDL.Vector(0,0,tcp_z))))
    return chain


class WholeBodyKinematics:
    """3×8 Jacobian: u=[v, ω, q̇₁..q̇₆] → TCP velocity (world frame)."""

    def __init__(self, chain: PyKDL.Chain):
        self.chain = chain
        self.n_arm = chain.getNrOfJoints()
        self.fk  = PyKDL.ChainFkSolverPos_recursive(chain)
        self.jac = PyKDL.ChainJntToJacSolver(chain)

    def _qa(self, q):
        qa = PyKDL.JntArray(self.n_arm)
        for i in range(self.n_arm): qa[i] = float(q[i])
        return qa

    def forward_world(self, q, bx, by, bth):
        f = PyKDL.Frame(); self.fk.JntToCart(self._qa(q), f)
        c, s = math.cos(bth), math.sin(bth)
        lx, ly, lz = f.p.x(), f.p.y(), f.p.z()
        return np.array([bx+c*lx-s*ly, by+s*lx+c*ly, lz])

    def jacobian_world(self, q, bx, by, bth):
        jk = PyKDL.Jacobian(self.n_arm); self.jac.JntToJac(self._qa(q), jk)
        Jal = np.array([[jk[r,c] for c in range(self.n_arm)] for r in range(3)])
        c, s = math.cos(bth), math.sin(bth)
        Rbw  = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        Jaw  = Rbw @ Jal
        tcp  = self.forward_world(q, bx, by, bth)
        px, py = tcp[0]-bx, tcp[1]-by
        Jb = np.array([[c,-py],[s,px],[0,0]])
        return np.hstack([Jb, Jaw])   # (3,8)

    def manipulability(self, q, bx, by, bth):
        """Yoshikawa manipulability index μ = sqrt(det(J J^T))."""
        J = self.jacobian_world(q, bx, by, bth)
        val = float(np.linalg.det(J @ J.T))
        return math.sqrt(max(val, 0.0))

    def manipulability_gradient(self, q, bx, by, bth, eps=1e-4):
        """Numerical gradient ∂μ/∂u (n_u=8,)."""
        grad = np.zeros(8)
        mu0 = self.manipulability(q, bx, by, bth)
        # perturb each DOF and finite-difference
        # For base (v, ω) we perturb the robot pose
        dt_fd = eps
        poses = [
            (bx + eps*math.cos(bth), by + eps*math.sin(bth), bth),  # +v
            (bx - eps*math.cos(bth), by - eps*math.sin(bth), bth),  # -v
            (bx, by, bth+eps),   # +ω
            (bx, by, bth-eps),   # -ω
        ]
        grad[0] = (self.manipulability(q, *poses[0]) - self.manipulability(q, *poses[1])) / (2*eps)
        grad[1] = (self.manipulability(q, *poses[2]) - self.manipulability(q, *poses[3])) / (2*eps)
        for i in range(self.n_arm):
            qp = list(q); qm = list(q)
            qp[i] += eps; qm[i] -= eps
            grad[2+i] = (self.manipulability(qp, bx, by, bth) -
                         self.manipulability(qm, bx, by, bth)) / (2*eps)
        return grad


# ═══════════════════════════════════════════════════════════════════════
# Advanced QP Solver with Slack Variables + Manipulability
# ═══════════════════════════════════════════════════════════════════════
class QPSolverAdvanced:
    """
    Solves the whole-body QP (Burgess thesis §2, Reactive_MOTM.md §2):

      min  ½·xᵀWx  −  wₘ·∇μᵀ·q̇  +  (ρ/2)·|s|²
      s.t. J·u = ν_des + s        (EE task, s = slack)
           u_min ≤ u ≤ u_max      (velocity bounds)
           Jd·u ≤ ξ·(d−ds)/(di−ds)  (velocity damper per obstacle)

    Decision variable: x = [u (8,), s (3,)]   n_total = 11
    """
    N_U   = 8   # base (2) + arm (6)
    N_S   = 3   # slack on EE task (x,y,z)
    N_TOT = N_U + N_S

    def __init__(self, w_track=50.0, w_m=2.0, w_reg=0.5, w_vis=5.0, rho_slack=1e4):
        self.w_track  = w_track
        self.w_m      = w_m       # manipulability weight
        self.w_reg    = w_reg
        self.w_vis    = w_vis
        self.rho_s    = rho_slack  # slack penalty

    def solve(self, J, x_dot_des, u_min, u_max,
              manip_grad=None, vis_grad=None,
              damper_constraints=None):
        """
        Returns u (8,) — optimal joint/base velocities.
        damper_constraints: list of (Jd_row (8,), rhs_scalar) from velocity damper.
        """
        n, ns, nt = self.N_U, self.N_S, self.N_TOT

        # ── Build cost matrices ────────────────────────────────────────
        # Tracking: w_track·‖J u − ν_des + s‖² expanded with slack
        # Variables: [u(8), s(3)]
        # (J u - ν + s)ᵀ(J u - ν + s) = [u;s]ᵀ·[JᵀJ, Jᵀ; J, I]·[u;s] - ...
        JtJ = J.T @ J          # (8,8)
        P_uu = self.w_track * JtJ + self.w_reg * np.eye(n)
        P_us = self.w_track * J.T    # (8,3)
        P_su = P_us.T                # (3,8)
        P_ss = self.w_track * np.eye(ns) + self.rho_s * np.eye(ns)
        P = np.block([[P_uu, P_us], [P_su, P_ss]])  # (11,11)

        q_u = -self.w_track * (J.T @ x_dot_des)
        if manip_grad is not None:
            q_u -= self.w_m * manip_grad   # pull toward higher manipulability
        if vis_grad is not None:
            q_u += self.w_vis * vis_grad
        q_s = -self.w_track * x_dot_des   # −wt·ν_des for slack part
        q_vec = np.concatenate([q_u, q_s])

        # ── Bounds ────────────────────────────────────────────────────
        # u bounds; slack is unbounded (penalised by rho_s in cost)
        x_min = np.concatenate([u_min, -1e6*np.ones(ns)])
        x_max = np.concatenate([u_max,  1e6*np.ones(ns)])

        # ── Solve ─────────────────────────────────────────────────────
        if HAS_OSQP:
            return self._solve_osqp(P, q_vec, x_min, x_max, damper_constraints, n)
        return self._solve_scipy(P, q_vec, x_min, x_max, damper_constraints, n)

    def _solve_osqp(self, P, q_vec, x_min, x_max, dampers, n_u):
        nt = self.N_TOT
        # Box constraint on all variables
        A_list = [sparse.eye(nt, format='csc')]
        l_list, u_list = [x_min], [x_max]
        # Velocity damper: Jd·u ≤ rhs  →  written as −∞ ≤ [Jd, 0]·x ≤ rhs
        if dampers:
            for jd_row, rhs in dampers:
                row = np.zeros(nt); row[:n_u] = jd_row
                A_list.append(sparse.csc_matrix(row.reshape(1,-1)))
                l_list.append(np.array([-1e10]))
                u_list.append(np.array([float(rhs)]))
        A = sparse.vstack(A_list, format='csc')
        l = np.concatenate(l_list)
        u = np.concatenate(u_list)
        sol = osqp.OSQP()
        sol.setup(sparse.csc_matrix(P), q_vec, A, l, u,
                  verbose=False, eps_abs=1e-4, eps_rel=1e-4,
                  max_iter=300, polish=False, warm_starting=True)
        res = sol.solve()
        if res.info.status in ('solved', 'solved_inaccurate'):
            return res.x[:n_u]
        return np.zeros(n_u)

    def _solve_scipy(self, P, q_vec, x_min, x_max, dampers, n_u):
        from scipy.optimize import minimize
        nt = self.N_TOT
        cons = []
        if dampers:
            for jd_row, rhs in dampers:
                row = np.zeros(nt); row[:n_u] = jd_row
                cons.append({'type':'ineq','fun': lambda x,r=row,b=rhs: b - r@x,
                             'jac': lambda x,r=row: -r})
        res = minimize(
            lambda x: 0.5*x@P@x + q_vec@x,
            np.zeros(nt), jac=lambda x: P@x+q_vec,
            method='SLSQP',
            bounds=list(zip(x_min, x_max)),
            constraints=cons, options={'maxiter':80})
        return res.x[:n_u] if res.success else np.zeros(n_u)


# ═══════════════════════════════════════════════════════════════════════
# Local Occupancy Grid
# ═══════════════════════════════════════════════════════════════════════
class LocalOccupancyGrid:
    def __init__(self, size=6.0, resolution=0.1, inflation=0.25):
        self.size = size; self.res = resolution
        self.n = int(size/resolution)
        self.grid = np.zeros((self.n, self.n), dtype=bool)
        self.inf_c = int(inflation/resolution)

    def update_from_scan(self, ranges, angle_min, angle_inc, range_max):
        self.grid[:] = False
        lim = self.size/2.0
        for i, r in enumerate(ranges):
            if r <= 0.12 or r >= range_max: continue
            a = angle_min + i*angle_inc
            lx, ly = r*math.cos(a), r*math.sin(a)
            if abs(lx) >= lim or abs(ly) >= lim: continue
            gx = int((lx+lim)/self.res); gy = int((ly+lim)/self.res)
            x0,x1 = max(0,gx-self.inf_c), min(self.n,gx+self.inf_c+1)
            y0,y1 = max(0,gy-self.inf_c), min(self.n,gy+self.inf_c+1)
            self.grid[x0:x1, y0:y1] = True

    def is_free(self, lx, ly):
        lim = self.size/2.0
        gx = int((lx+lim)/self.res); gy = int((ly+lim)/self.res)
        if 0 <= gx < self.n and 0 <= gy < self.n:
            return not self.grid[gx, gy]
        return True   # Assume free if outside the local laser range


# ═══════════════════════════════════════════════════════════════════════
# Planners
# ═══════════════════════════════════════════════════════════════════════
def wrap_angle(a):
    return (a + math.pi) % (2*math.pi) - math.pi

def rtr_time(x1, y1, th1, x2, y2, th2, v_max, w_max):
    dx, dy = x2-x1, y2-y1; d = math.hypot(dx, dy)
    if d < 0.01: return abs(wrap_angle(th2-th1))/w_max
    ang = math.atan2(dy, dx)
    cf = (abs(wrap_angle(ang-th1))+abs(wrap_angle(th2-ang)))/w_max + d/v_max
    cb = (abs(wrap_angle(wrap_angle(ang+math.pi)-th1))+abs(wrap_angle(th2-wrap_angle(ang+math.pi))))/w_max + d/v_max
    return min(cf, cb)


class GlobalPlanner:
    def __init__(self, v_max, w_max, res=0.2):
        self.v_max, self.w_max, self.res = v_max, w_max, res

    def _to_local(self, wx, wy, bx, by, bth):
        dx, dy = wx-bx, wy-by
        c, s = math.cos(-bth), math.sin(-bth)
        return c*dx-s*dy, s*dx+c*dy

    def plan(self, start, goal, occ_grid, robot_pose=None):
        sx, sy, sth = start; gx, gy, gth = goal
        bx, by, bth = robot_pose if robot_pose else (sx, sy, sth)
        pq = [(0, sx, sy, sth, [])]
        visited = set()
        dirs = [(self.res,0),(-self.res,0),(0,self.res),(0,-self.res),
                (self.res,self.res),(self.res,-self.res),(-self.res,self.res),(-self.res,-self.res)]
        while pq:
            c, x, y, th, path = heapq.heappop(pq)
            if math.hypot(x-gx, y-gy) < self.res:
                return path + [(gx, gy, gth)]
            gp = (round(x/self.res), round(y/self.res))
            if gp in visited: continue
            visited.add(gp)
            for ddx, ddy in dirs:
                nx, ny = x+ddx, y+ddy
                lx, ly = self._to_local(nx, ny, bx, by, bth)
                if not occ_grid.is_free(lx, ly): continue
                nth = math.atan2(ny-y, nx-x)
                h = rtr_time(nx, ny, nth, gx, gy, gth, self.v_max, self.w_max)
                heapq.heappush(pq, (c+rtr_time(x,y,th,nx,ny,nth,self.v_max,self.w_max)+h,
                                    nx, ny, nth, path+[(x,y,th)]))
        return []


class STAAStarPlanner:
    def __init__(self, v_max, w_max, a_max=0.5, b_max=2.5, budget=0.15, dt=0.25):
        self.v_max, self.w_max, self.a_max, self.b_max = v_max, w_max, a_max, b_max
        self.budget, self.dt = budget, dt
        self.actions = [(a,b) for a in np.linspace(-a_max, a_max, 7)
                               for b in np.linspace(-b_max, b_max, 7)]

    def plan(self, start, goal, occ_grid):
        t0 = time.time()
        sx, sy, sth, sv, sw = start
        gx, gy, gth = goal
        bx, by, bth = sx, sy, sth
        pq = [(rtr_time(sx,sy,sth,gx,gy,gth,self.v_max,self.w_max), 0, sx,sy,sth,sv,sw,None)]
        best = pq[0]
        while pq:
            if time.time()-t0 > self.budget: break
            f, g, x, y, th, v, w, first = heapq.heappop(pq)
            if f < best[0]: best = (f,g,x,y,th,v,w,first)
            if math.hypot(x-gx, y-gy) < 0.15:
                return first if first else (sv, sw)
            for a, b in self.actions:
                nv = float(np.clip(v+a*self.dt, -0.05, self.v_max))
                nw = float(np.clip(w+b*self.dt, -self.w_max, self.w_max))
                if abs(nw) < 1e-3:
                    nx = x+nv*self.dt*math.cos(th); ny = y+nv*self.dt*math.sin(th); nth = th
                else:
                    nth = th+nw*self.dt
                    nx = x+(nv/nw)*(math.sin(nth)-math.sin(th))
                    ny = y-(nv/nw)*(math.cos(nth)-math.cos(th))
                lx = math.cos(-bth)*(nx-bx)-math.sin(-bth)*(ny-by)
                ly = math.sin(-bth)*(nx-bx)+math.cos(-bth)*(ny-by)
                if not occ_grid.is_free(lx, ly): continue
                ng = g+self.dt; nh = rtr_time(nx,ny,nth,gx,gy,gth,self.v_max,self.w_max)
                act = (nv, nw) if first is None else first
                heapq.heappush(pq, (ng+nh, ng, nx, ny, nth, nv, nw, act))
        return best[-1] if best[-1] else (0.0, 0.0)


# ═══════════════════════════════════════════════════════════════════════
# Circular Ring Candidate Sampler (Burgess thesis §3A / Reactive_MOTM §6)
# ═══════════════════════════════════════════════════════════════════════
class CandidateSampler:
    """
    Samples base poses on concentric rings around the manipulation target.
    Scores each by: path_cost, placement_quality (manipulability + visibility),
    and risk (obstacle proximity).
    Weights: C(c) = α·path_cost − β·placement_quality + γ·risk
    """
    ALPHA = 1.0   # path cost weight
    BETA  = 2.0   # placement quality weight (negative → higher = better)
    GAMMA = 1.5   # risk weight

    def __init__(self, wbk: WholeBodyKinematics, v_max, w_max,
                 radii=None, n_theta=RING_N_THETA):
        self.wbk = wbk
        self.v_max, self.w_max = v_max, w_max
        self.radii   = radii or RING_RADII
        self.n_theta = n_theta

    def sample_candidates(self, target_xy, robot_pose, occ_grid, obs_dist, obs_angle):
        """Returns best (cx, cy, cth) candidate base pose."""
        tx, ty = target_xy
        bx, by, bth = robot_pose
        best_cost = float('inf')
        best_candidate = None

        for r in self.radii:
            for k in range(self.n_theta):
                theta = -math.pi + 2*math.pi*k/self.n_theta
                cx = tx + r*math.cos(theta)
                cy = ty + r*math.sin(theta)
                cth = math.atan2(ty-cy, tx-cx)  # face the target

                # Transform candidate to local frame for collision check
                dx, dy = cx-bx, cy-by
                c, s = math.cos(-bth), math.sin(-bth)
                lx, ly = c*dx-s*dy, s*dx+c*dy
                if not occ_grid.is_free(lx, ly): continue

                # path cost = RTR time from current pose to candidate
                pc = rtr_time(bx, by, bth, cx, cy, cth, self.v_max, self.w_max)

                # placement quality = manipulability at candidate pose
                pq = self.wbk.manipulability(CARRY_POSE, cx, cy, cth)

                # risk = proximity to nearest obstacle
                risk = max(0.0, 1.0/(obs_dist+0.01)) if obs_dist < OBS_DI else 0.0

                cost = self.ALPHA*pc - self.BETA*pq + self.GAMMA*risk
                if cost < best_cost:
                    best_cost = cost
                    best_candidate = (cx, cy, cth)

        return best_candidate  # None if all blocked

# ═══════════════════════════════════════════════════════════════════════
# Main ROS 2 Node (Advanced MotM)
# ═══════════════════════════════════════════════════════════════════════

class MotMWBC(Node):
    JOINT_NAMES = ['joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
                   'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6']
    N_ARM, N_TOTAL = 6, 8
    
    # Advanced Failure Recovery Phases
    PHASE_WAIT     = 0
    PHASE_REACH    = 1  # Base drives past target; arm reaches
    PHASE_GRASP    = 2  # Close gripper
    PHASE_RETRACT  = 3  # Retract arm
    PHASE_DONE     = 4
    PHASE_RECOVER  = 5  # Slow/stop for re-attempt
    PHASE_INIT_DELAY = 6
    PHASE_NAMES = ['WAIT', 'REACH', 'GRASP', 'RETRACT', 'DONE', 'RECOVER', 'INIT_DELAY']

    def __init__(self, target, v_max=0.15, w_max=1.0, precision=0.012, z_off=0.082):
        super().__init__('motm_staa_wbc', parameter_overrides=[
            rclpy.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])
        self.get_logger().info(f'Advanced MotM STAA* Controller starting. Target: {target}')
        self.target = np.array(target)
        self.v_max, self.w_max, self.precision = v_max, w_max, precision
        self.z_off = z_off
        
        # Planners and Solver
        self.grid = LocalOccupancyGrid()
        self.global_p = GlobalPlanner(v_max, w_max)
        self.staa_p = STAAStarPlanner(v_max, w_max)
        self.wbk = WholeBodyKinematics(build_mycobot_chain(z_off))
        
        # Advanced QP with Manipulability and Slack
        self.qp = QPSolverAdvanced(w_track=50.0, w_m=2.0, w_vis=5.0, w_reg=0.5, rho_slack=1e4)
        self.sampler = CandidateSampler(self.wbk, v_max, w_max)
        
        # State
        self.phase = self.PHASE_WAIT
        self.bx = self.by = self.bth = 0.0
        self.q_arm = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q_measured = [0.0]*self.N_ARM
        self.global_path = []
        self.candidate_pose = None
        self.last_global_update = 0.0
        self.odom_ok = False
        self.grip_sent = False
        self.retract_start = None
        self.ee_trail, self.base_trail = [], []
        self.consecutive_failures = 0
        self.avoid_direction = 0.0   # committed turn direction: +1 or -1, 0 = undecided
        self.avoid_lock_time = 0.0   # time when direction was committed
        
        # Subs/Pubs
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.create_subscription(JointState, '/joint_states', self._js_cb, 10)
        self.create_subscription(LaserScan, '/limo/scan', self._scan_cb, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub = self.create_publisher(JointTrajectory, '/mycobot_gripper_controller/joint_trajectory', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/staa_markers', 10)
        self.mimic_pub = self.create_publisher(JointState, '/joint_states_mimic_fix', 10)
        
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        self.dt = 0.05
        self.create_timer(self.dt, self.control_loop)

    def _odom_cb(self, msg):
        if not self.odom_ok: self.get_logger().info('First odom received.')
        self.odom_ok = True
        self.bx, self.by = msg.pose.pose.position.x, msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.bth = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        t = TransformStamped(header=Header(stamp=self.get_clock().now().to_msg(), frame_id='odom'), child_frame_id='base_footprint')
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = self.bx, self.by, 0.0
        t.transform.rotation = q
        self.tf_broadcaster.sendTransform(t)

    def _js_cb(self, msg):
        try:
            self.q_measured = [msg.position[msg.name.index(n)] for n in self.JOINT_NAMES]
            idx_g = msg.name.index('gripper_controller')
            js = JointState(header=Header(stamp=self.get_clock().now().to_msg()))
            for name, _, mult in MIMIC_JOINTS:
                js.name.append(name); js.position.append(msg.position[idx_g] * mult)
            self.mimic_pub.publish(js)
        except: pass

    def _scan_cb(self, msg):
        ranges_filtered = list(msg.ranges)
        for i, r in enumerate(msg.ranges):
            if r <= 0.12 or r >= msg.range_max: continue
            angle = msg.angle_min + i * msg.angle_increment
            obs_x = self.bx + r * math.cos(self.bth + angle)
            obs_y = self.by + r * math.sin(self.bth + angle)
            if math.hypot(obs_x - self.target[0], obs_y - self.target[1]) < 0.3:
                ranges_filtered[i] = msg.range_max + 1.0 # Ignore points near target
                
        self.grid.update_from_scan(ranges_filtered, msg.angle_min, msg.angle_increment, msg.range_max)
        self.closest_obstacle_dist = 999.0
        self.closest_obstacle_angle = 0.0
        for i, r in enumerate(ranges_filtered):
            if 0.12 < r < self.grid.size / 2.0:
                if r < self.closest_obstacle_dist:
                    self.closest_obstacle_dist = r
                    self.closest_obstacle_angle = msg.angle_min + i * msg.angle_increment

    def _publish_markers(self, tcp_w=None, current_ee_err=999.0):
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()
        tx, ty, tz = self.target

        def mk(ns, mid, mtype):
            m = Marker(header=Header(stamp=now, frame_id='odom'), ns=ns, id=mid, type=mtype, action=Marker.ADD)
            m.pose.orientation.w = 1.0
            return m

        # Target sphere
        tgt = mk('target', 0, Marker.SPHERE)
        tgt.scale.x = tgt.scale.y = tgt.scale.z = 0.04
        tgt.color = ColorRGBA(r=0.0, g=1.0, b=0.2, a=1.0)
        tgt.pose.position = Point(x=tx, y=ty, z=tz)
        ma.markers.append(tgt)

        # Precision ring (yellow)
        ring = mk('precision', 0, Marker.CYLINDER)
        ring.scale.x = ring.scale.y = self.precision * 2
        ring.scale.z = 0.001
        ring.color = ColorRGBA(r=1.0, g=0.9, b=0.0, a=0.7)
        ring.pose.position = Point(x=tx, y=ty, z=tz)
        ma.markers.append(ring)

        # Camera FOV cone (two lines)
        fov_len = 0.5
        for sign in [-1, 1]:
            fov = mk('fov', sign+2, Marker.LINE_STRIP)
            fov.scale.x = 0.005
            fov.color = ColorRGBA(r=0.8, g=0.8, b=0.2, a=0.5)
            fov_angle = self.bth + sign * 1.089 / 2
            fov.points.append(Point(x=self.bx, y=self.by, z=0.15))
            fov.points.append(Point(
                x=self.bx + fov_len * math.cos(fov_angle),
                y=self.by + fov_len * math.sin(fov_angle),
                z=0.15))
            ma.markers.append(fov)

        # Candidate pose (ring sampling target)
        if self.candidate_pose:
            cx, cy, cth = self.candidate_pose
            cand = mk('candidate', 0, Marker.CYLINDER)
            cand.scale.x = cand.scale.y = 0.3; cand.scale.z = 0.002
            cand.color = ColorRGBA(r=0.0, g=0.5, b=1.0, a=0.3)
            cand.pose.position = Point(x=cx, y=cy, z=0.01)
            ma.markers.append(cand)

        # Global Path
        if self.global_path:
            path = mk('path', 0, Marker.LINE_STRIP)
            path.scale.x = 0.02
            path.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.5)
            for x, y, th in self.global_path:
                path.points.append(Point(x=x, y=y, z=0.02))
            ma.markers.append(path)

        # Obstacle marker (red sphere if close)
        obs_dist = getattr(self, 'closest_obstacle_dist', 999.0)
        if obs_dist < OBS_DI:
            obs_angle_w = self.bth + getattr(self, 'closest_obstacle_angle', 0.0)
            obs = mk('obstacle', 0, Marker.SPHERE)
            obs.scale.x = obs.scale.y = obs.scale.z = 0.06
            obs.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.8)
            obs.pose.position = Point(
                x=self.bx + obs_dist * math.cos(obs_angle_w),
                y=self.by + obs_dist * math.sin(obs_angle_w),
                z=0.15)
            ma.markers.append(obs)

        # Base trail
        self.base_trail.append((self.bx, self.by))
        if len(self.base_trail) > 200: self.base_trail.pop(0)
        if len(self.base_trail) > 1:
            bt = mk('base_trail', 0, Marker.LINE_STRIP)
            bt.scale.x = 0.006; bt.color = ColorRGBA(r=0.3, g=0.5, b=1.0, a=0.8)
            for bx, by in self.base_trail: bt.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(bt)

        # EE trail
        if tcp_w is not None:
            self.ee_trail.append((tcp_w[0], tcp_w[1], tcp_w[2]))
            if len(self.ee_trail) > 200: self.ee_trail.pop(0)
        if len(self.ee_trail) > 1:
            et = mk('ee_trail', 0, Marker.LINE_STRIP)
            et.scale.x = 0.004; et.color = ColorRGBA(r=0.3, g=1.0, b=0.0, a=0.9)
            for ex, ey, ez in self.ee_trail: et.points.append(Point(x=ex, y=ey, z=ez))
            ma.markers.append(et)

        # TCP dot
        if self.ee_trail:
            ex, ey, ez = self.ee_trail[-1]
            ee = mk('tcp', 0, Marker.SPHERE)
            ee.scale.x = ee.scale.y = ee.scale.z = 0.018
            ee.color = (ColorRGBA(r=0.0, g=1.0, b=1.0, a=1.0)
                        if self.grip_sent
                        else ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0))
            ee.pose.position = Point(x=ex, y=ey, z=ez)
            ma.markers.append(ee)

        # Velocity arrow
        va = mk('vel_arrow', 0, Marker.ARROW)
        va.scale.x = 0.008; va.scale.y = 0.018; va.scale.z = 0.018
        va.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.9)
        va.points.append(Point(x=self.bx, y=self.by, z=0.05))
        va.points.append(Point(
            x=self.bx + 0.18*math.cos(self.bth),
            y=self.by + 0.18*math.sin(self.bth),
            z=0.05))
        ma.markers.append(va)

        # Info text
        info = mk('info', 0, Marker.TEXT_VIEW_FACING)
        info.scale.z = 0.04; info.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        info.pose.position = Point(x=tx, y=ty, z=tz + 0.20)
        err_s = f'{current_ee_err*1e3:.1f}mm' if current_ee_err < 9999 else '–'
        obs_s = f'{obs_dist:.2f}m' if obs_dist < 5.0 else '∞'
        info.text = f'{self.PHASE_NAMES[self.phase]} | TCP={err_s} | obs={obs_s} | {"GRASPED" if self.grip_sent else "open"}'
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    def _get_visibility_gradient(self):
        """Pushes angular velocity to keep target in forward FOV."""
        dx, dy = self.target[0]-self.bx, self.target[1]-self.by
        c, s = math.cos(-self.bth), math.sin(-self.bth)
        lx, ly = c*dx-s*dy, s*dx+c*dy
        bearing = math.atan2(ly, max(lx, 0.01))
        if abs(bearing) < math.radians(86.0)/4.0: return np.zeros(self.N_TOTAL)
        grad = np.zeros(self.N_TOTAL); grad[1] = -2.0*bearing
        return grad

    def _get_damper_constraints(self):
        """Hard velocity damper constraints (Eq 2.8)."""
        d = getattr(self, 'closest_obstacle_dist', 999.0)
        if d > OBS_DI: return []
        angle = getattr(self, 'closest_obstacle_angle', 0.0)
        # J_d = [-cos(angle), -sin(angle)] in local frame. We only control v, w for base.
        # Actually, for differential drive, local v direction is X.
        # Velocity of base footprint towards obstacle is v * cos(angle).
        # We need: v * cos(angle) <= ξ * (d - d_s)/(d_i - d_s)
        # So: cos(angle)*v + 0*w + 0*q <= rhs
        rhs = OBS_XI * max(0.0, d - OBS_DS) / (OBS_DI - OBS_DS)
        jd = np.zeros(self.N_TOTAL)
        jd[0] = math.cos(angle)
        return [(jd, rhs)]

    def _get_avoid_direction(self, obs_angle, target_node):
        """
        Returns a committed turn direction (+1 or -1) that is held
        for at least 1.5 seconds to prevent left-right oscillation
        when the obstacle is directly ahead.
        """
        now = time.time()
        # If we already have a committed direction and it hasn't expired, keep it
        if self.avoid_direction != 0.0 and (now - self.avoid_lock_time) < 1.5:
            return self.avoid_direction

        # Dead-zone: if obstacle is nearly dead-ahead (|angle| < 0.15 rad ≈ 9°),
        # choose the side that moves us toward the goal instead of relying on noisy angle
        if abs(obs_angle) < 0.15:
            # Which side of the robot is the goal on?
            dx, dy = target_node[0] - self.bx, target_node[1] - self.by
            goal_bearing = wrap_angle(math.atan2(dy, dx) - self.bth)
            direction = 1.0 if goal_bearing >= 0 else -1.0
        else:
            # Obstacle clearly to one side — turn away from it
            direction = -1.0 if obs_angle > 0 else 1.0

        self.avoid_direction = direction
        self.avoid_lock_time = now
        return direction

    def _release_avoid_direction(self, obs_dist):
        """Release the committed direction once the obstacle is far enough away."""
        if obs_dist > OBS_DI:
            self.avoid_direction = 0.0

    def control_loop(self):
        try: self._control_loop_impl()
        except Exception as e:
            import traceback; self.get_logger().error(f'Loop error: {e}\n{traceback.format_exc()}')

    def _control_loop_impl(self):
        if self.phase == self.PHASE_WAIT:
            if self.odom_ok:
                self.get_logger().info('First odom received. Opening gripper and moving to CARRY_POSE.')
                
                # Open gripper
                traj_g = JointTrajectory(joint_names=['gripper_controller'])
                traj_g.points.append(JointTrajectoryPoint(positions=[0.15], time_from_start=Duration(sec=2)))
                self.grip_pub.publish(traj_g)
                
                # Move arm to CARRY_POSE
                traj_a = JointTrajectory(joint_names=self.JOINT_NAMES)
                traj_a.points.append(JointTrajectoryPoint(positions=CARRY_POSE, time_from_start=Duration(sec=2)))
                self.arm_pub.publish(traj_a)
                
                self.phase = self.PHASE_INIT_DELAY
                self.init_start_time = self.get_clock().now()
            return
            
        if self.phase == self.PHASE_INIT_DELAY:
            if (self.get_clock().now() - self.init_start_time).nanoseconds > 2.5e9:
                self.get_logger().info('Transitioning to REACH phase.')
                self.phase = self.PHASE_REACH
            return

        q_fb = self.q_measured
        tcp_w = self.wbk.forward_world(q_fb, self.bx, self.by, self.bth)
        current_ee_err = np.linalg.norm(self.target - tcp_w)
        dist_2d = math.hypot(self.target[0]-self.bx, self.target[1]-self.by)
        obs_dist = getattr(self, 'closest_obstacle_dist', 999.0)
        obs_angle = getattr(self, 'closest_obstacle_angle', 0.0)

        self._publish_markers(tcp_w, current_ee_err)

        if self.phase in (self.PHASE_REACH, self.PHASE_RECOVER):
            now = time.time()
            # 1. Update Candidate Base Pose & Global Path
            if now - self.last_global_update > 1.0 or self.candidate_pose is None:
                self.candidate_pose = self.sampler.sample_candidates(
                    (self.target[0], self.target[1]), (self.bx, self.by, self.bth),
                    self.grid, obs_dist, obs_angle)
                if self.candidate_pose:
                    self.global_path = self.global_p.plan(
                        (self.bx, self.by, self.bth), self.candidate_pose, self.grid,
                        robot_pose=(self.bx, self.by, self.bth))
                    if not self.global_path:
                        self.get_logger().warn('Global Plan failed to find path to candidate.')
                else:
                    self.get_logger().warn('CandidateSampler failed to find any free base pose.')
                self.last_global_update = now

            if not self.global_path:
                self.cmd_pub.publish(Twist()); return

            # 2. Local Base Planning (STAA*)
            target_node = self.global_path[-1]
            for node in self.global_path:
                if math.hypot(node[0]-self.bx, node[1]-self.by) > 1.0: target_node = node; break
            
            # 3. Handle Failure Recovery (Slow/Stop Policy)
            staa_v_max, staa_w_max = self.v_max, self.w_max
            if self.phase == self.PHASE_RECOVER:
                staa_v_max *= 0.2  # Slow down base to allow arm to catch up
                self.get_logger().info(f'RECOVER: slowing base. EE err: {current_ee_err*1e3:.1f}mm', throttle_duration_sec=1.0)

            staa_vel = self.staa_p.plan((self.bx, self.by, self.bth, 0.1, 0.0), target_node, self.grid)
            v_staa, w_staa = float(staa_vel[0]), float(staa_vel[1])

            # Proportional fallback
            if abs(v_staa) < 1e-6 and abs(w_staa) < 1e-6:
                if obs_dist < OBS_DI and abs(obs_angle) < math.pi/2:
                    # Determine committed avoidance direction
                    turn_dir = self._get_avoid_direction(obs_angle, target_node)
                    v_staa = 0.0
                    w_staa = turn_dir * staa_w_max * 0.7
                else:
                    self._release_avoid_direction(obs_dist)
                    dx, dy = target_node[0]-self.bx, target_node[1]-self.by
                    angle_err = wrap_angle(math.atan2(dy, dx) - self.bth)
                    if abs(angle_err) > 0.3: v_staa = 0.0; w_staa = float(np.clip(1.5*angle_err, -staa_w_max, staa_w_max))
                    else: v_staa = float(np.clip(0.5*math.hypot(dx,dy), 0.05, staa_v_max)); w_staa = float(np.clip(1.0*angle_err, -staa_w_max, staa_w_max))

            # 4. Whole-Body QP for arm (and base adjustments)
            is_near = dist_2d < 0.6
            u_min = np.array([-0.05, -staa_w_max] + ([-2.0]*6 if is_near else [0.0]*6))
            u_max = np.array([staa_v_max, staa_w_max] + ([2.0]*6 if is_near else [0.0]*6))
            J = self.wbk.jacobian_world(q_fb, self.bx, self.by, self.bth)

            # TCP error tracking
            error = self.target - tcp_w
            x_dot_des = 1.5 * error
            speed = np.linalg.norm(x_dot_des)
            if speed > 0.15: x_dot_des *= 0.15 / speed

            # Gradients and Constraints
            manip_g = self.wbk.manipulability_gradient(q_fb, self.bx, self.by, self.bth) if is_near else None
            vis_g   = self._get_visibility_gradient()
            dampers = self._get_damper_constraints()

            u = self.qp.solve(J, x_dot_des, u_min, u_max, manip_grad=manip_g, vis_grad=vis_g, damper_constraints=dampers)

            # 5. Base & Arm Command
            tw = Twist()
            if is_near:
                tw.linear.x = float(np.clip(u[0], -0.05, staa_v_max))
                tw.angular.z = float(np.clip(u[1], -staa_w_max, staa_w_max))
            else:
                tw.linear.x = v_staa
                tw.angular.z = w_staa

            # Emergency Stop Layer
            if obs_dist < OBS_DS: tw.linear.x = min(0.0, tw.linear.x)

            self.cmd_pub.publish(tw)

            new_q = [self.q_arm[i] + u[2+i]*self.dt for i in range(6)]
            for i in range(6): new_q[i] = float(np.clip(new_q[i], JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
            self.q_arm = new_q
            traj = JointTrajectory(joint_names=self.JOINT_NAMES)
            traj.points.append(JointTrajectoryPoint(positions=new_q, time_from_start=Duration(nanosec=80000000)))
            self.arm_pub.publish(traj)

            # 6. Phase Transitions
            if current_ee_err < self.precision:
                self.phase = self.PHASE_GRASP; self.cmd_pub.publish(Twist())
                self.get_logger().info('✓ REACHED → GRASP')
                self.consecutive_failures = 0
            elif is_near and dist_2d < 0.2 and current_ee_err > 0.1:
                # We drove past but arm couldn't reach
                self.consecutive_failures += 1
                if self.consecutive_failures > 10 and self.phase != self.PHASE_RECOVER:
                    self.phase = self.PHASE_RECOVER
                    self.get_logger().warn('Grasp failure detected. Switching to RECOVER phase.')
            elif self.phase == self.PHASE_RECOVER and current_ee_err < 0.05:
                # Arm is catching up — return to REACH
                self.phase = self.PHASE_REACH
                self.consecutive_failures = 0
                self.get_logger().info('RECOVER → REACH: arm catching up.')

        elif self.phase == self.PHASE_GRASP:
            if not self.grip_sent:
                traj = JointTrajectory(joint_names=['gripper_controller'])
                traj.points.append(JointTrajectoryPoint(positions=[-0.7], time_from_start=Duration(sec=1)))
                self.grip_pub.publish(traj); self.grip_sent = True; self.retract_start = self.get_clock().now()
                self.retract_sent = False
            if (self.get_clock().now() - self.retract_start).nanoseconds > 1.5e9: self.phase = self.PHASE_RETRACT
        elif self.phase == self.PHASE_RETRACT:
            if not getattr(self, 'retract_sent', False):
                traj = JointTrajectory(joint_names=self.JOINT_NAMES)
                traj.points.append(JointTrajectoryPoint(positions=CARRY_POSE, time_from_start=Duration(sec=2)))
                self.arm_pub.publish(traj)
                self.retract_sent = True
            if (self.get_clock().now() - self.retract_start).nanoseconds > 4e9:
                self.phase = self.PHASE_DONE; self.get_logger().info('DONE')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target-x', type=float, default=1.0)
    parser.add_argument('--target-y', type=float, default=0.0)
    parser.add_argument('--target-z', type=float, default=0.3)
    args, _ = parser.parse_known_args()
    rclpy.init()

    # --- SPAWN TARGET OBJECT IN GAZEBO ---
    import subprocess
    import time

    tz = args.target_z
    base_h = tz - 0.015
    if base_h < 0.01:
        base_h = 0.01

    subprocess.run(['ros2', 'run', 'ros_gz_sim', 'delete', '-name', 'target_base'], capture_output=True)
    subprocess.run(['ros2', 'run', 'ros_gz_sim', 'delete', '-name', 'target_cube'], capture_output=True)
    time.sleep(0.5)

    sdf_base = f"""<sdf version='1.9'>
    <model name='target_base'>
      <static>true</static>
      <link name='link'>
        <collision name='col'>
          <geometry><box><size>0.1 0.1 {base_h}</size></box></geometry>
        </collision>
        <visual name='vis'>
          <geometry><box><size>0.1 0.1 {base_h}</size></box></geometry>
          <material><ambient>0.4 0.2 0.1 1</ambient><diffuse>0.4 0.2 0.1 1</diffuse></material>
        </visual>
      </link>
    </model>
    </sdf>"""

    subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create',
                    '-name', 'target_base',
                    '-x', str(args.target_x),
                    '-y', str(args.target_y),
                    '-z', str(base_h / 2.0),
                    '-string', sdf_base], capture_output=True)
    time.sleep(1.0)

    cube_spawn_z = tz + 0.05
    sdf_cube = f"""<sdf version='1.9'>
    <model name='target_cube'>
      <link name='link'>
        <inertial>
          <mass>0.05</mass>
          <inertia><ixx>0.000001</ixx><iyy>0.000001</iyy><izz>0.000001</izz></inertia>
        </inertial>
        <collision name='col'>
          <geometry><box><size>0.03 0.03 0.03</size></box></geometry>
          <surface><friction><ode><mu>1.5</mu><mu2>1.5</mu2></ode></friction></surface>
        </collision>
        <visual name='vis'>
          <geometry><box><size>0.03 0.03 0.03</size></box></geometry>
          <material><ambient>0 1 0 1</ambient><diffuse>0 1 0 1</diffuse></material>
        </visual>
      </link>
    </model>
    </sdf>"""

    subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create',
                    '-name', 'target_cube',
                    '-x', str(args.target_x),
                    '-y', str(args.target_y),
                    '-z', str(cube_spawn_z),
                    '-string', sdf_cube], capture_output=True)
    time.sleep(0.5)
    # ---------------------------------------

    node = MotMWBC(target=(args.target_x, args.target_y, args.target_z))
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        try: rclpy.shutdown()
        except Exception: pass

if __name__ == '__main__': main()
