#!/usr/bin/env python3
"""
Reactive Whole-Body Controller (WBC) for Limo + MyCobot with STAA* Planning.

Architecture (Hierarchical Global/Local):
  1. Global Planner (A* + PathRTR): Coarse path to goal, avoiding local minima.
  2. Local Planner (STAA*): 25ms time-bounded search with sampled accelerations.
  3. QP Solver: Tracks STAA* reference velocity while managing EE tasks.

Reference: 
  - Missura et al. 2022 (STAA*)
  - Burgess et al. 2024 (Hierarchical MOM-WBC)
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

# Try OSQP first, fall back to scipy SLSQP
try:
    import osqp
    from scipy import sparse
    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False
    from scipy.optimize import minimize as scipy_minimize

# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════
JOINT_LIMITS = [
    (-2.88,  2.88), (-2.36,  2.36), (-2.53,  2.53),
    (-2.88,  2.88), (-2.88,  2.88), (-3.05,  3.05),
]
MAX_QDOT = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
CARRY_POSE = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]

MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',  'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2', 'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller', 1.0),
]

# ═══════════════════════════════════════════════════════════════════════
# Kinematics & Optimization
# ═══════════════════════════════════════════════════════════════════════

def build_mycobot_chain(tcp_z_offset: float = 0.082) -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
    # Footprint to joint1
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(0,0,1.57079633), PyKDL.Vector(0,0,0.15))))
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(0,0,0), PyKDL.Vector(0,0,0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(0,1.5708,-1.5708), PyKDL.Vector(0,0,0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(0,0,0), PyKDL.Vector(-0.1104,0,0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(0,0,-1.5708), PyKDL.Vector(-0.096,0,0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(1.5708,-1.5708,0), PyKDL.Vector(0,-0.07318,0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(-1.5708,0,0), PyKDL.Vector(0,0.0456,0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("tcp", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(PyKDL.Rotation.Identity(), PyKDL.Vector(0,0,tcp_z_offset))))
    return chain

class WholeBodyKinematics:
    def __init__(self, chain: PyKDL.Chain):
        self.chain = chain
        self.n_arm = chain.getNrOfJoints()
        self.fk = PyKDL.ChainFkSolverPos_recursive(chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(chain)

    def _qa(self, q):
        qa = PyKDL.JntArray(self.n_arm)
        for i in range(self.n_arm): qa[i] = float(q[i])
        return qa

    def forward_world(self, q_arm, bx, by, bth):
        f = PyKDL.Frame()
        self.fk.JntToCart(self._qa(q_arm), f)
        c, s = math.cos(bth), math.sin(bth)
        lx, ly, lz = f.p.x(), f.p.y(), f.p.z()
        return np.array([bx + c*lx - s*ly, by + s*lx + c*ly, lz])

    def jacobian_world(self, q_arm, bx, by, bth):
        jac_kdl = PyKDL.Jacobian(self.n_arm)
        self.jac_solver.JntToJac(self._qa(q_arm), jac_kdl)
        J_arm_local = np.array([[jac_kdl[r, c] for c in range(self.n_arm)] for r in range(3)])
        c, s = math.cos(bth), math.sin(bth)
        R_bw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        J_arm_world = R_bw @ J_arm_local
        tcp_w = self.forward_world(q_arm, bx, by, bth)
        px, py = tcp_w[0] - bx, tcp_w[1] - by
        J_base = np.array([[c, -py], [s, px], [0, 0]])
        return np.hstack([J_base, J_arm_world])

class QPSolver:
    def __init__(self, n_u=8, w_track=50.0, w_vis=5.0, w_reg=0.5):
        self.n_u, self.w_track, self.w_vis, self.w_reg = n_u, w_track, w_vis, w_reg

    def solve(self, J, x_dot_des, u_min, u_max, vis_grad=None, obstacle_constraints=None):
        P = self.w_track * (J.T @ J) + self.w_reg * np.eye(self.n_u)
        q_vec = -self.w_track * (J.T @ x_dot_des)
        if vis_grad is not None: q_vec += self.w_vis * vis_grad
        if HAS_OSQP: return self._solve_osqp(P, q_vec, u_min, u_max, obstacle_constraints)
        return self._solve_scipy(P, q_vec, u_min, u_max, obstacle_constraints)

    def _solve_osqp(self, P, q_vec, u_min, u_max, obs_constraints):
        A_list = [sparse.eye(self.n_u)]
        l_list, u_list = [u_min], [u_max]
        if obs_constraints:
            for a_i, b_i in obs_constraints:
                A_list.append(sparse.csc_matrix(a_i.reshape(1, -1)))
                l_list.append(np.array([b_i])); u_list.append(np.array([1e10]))
        A, l, u = sparse.vstack(A_list, format='csc'), np.concatenate(l_list), np.concatenate(u_list)
        solver = osqp.OSQP()
        solver.setup(sparse.csc_matrix(P), q_vec, A, l, u, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=200, polish=False)
        res = solver.solve()
        return res.x if res.info.status in ['solved', 'solved_inaccurate'] else np.zeros(self.n_u)

    def _solve_scipy(self, P, q_vec, u_min, u_max, obs_constraints):
        from scipy.optimize import minimize
        cons = [{'type': 'ineq', 'fun': lambda u, a=a, b=b: a @ u - b, 'jac': lambda u, a=a: a} for a, b in (obs_constraints or [])]
        res = minimize(lambda u: 0.5 * u @ P @ u + q_vec @ u, np.zeros(self.n_u), jac=lambda u: P @ u + q_vec,
                       method='SLSQP', bounds=list(zip(u_min, u_max)), constraints=cons, options={'maxiter': 50})
        return res.x if res.success else np.zeros(self.n_u)

# ═══════════════════════════════════════════════════════════════════════
# Local Map (2D Occupancy Grid)
# ═══════════════════════════════════════════════════════════════════════

class LocalOccupancyGrid:
    def __init__(self, size=6.0, resolution=0.1, inflation_radius=0.25):
        self.size = size
        self.res = resolution
        self.n = int(size / resolution)
        self.grid = np.zeros((self.n, self.n), dtype=bool)
        self.inflation_cells = int(inflation_radius / resolution)

    def update_from_scan(self, ranges, angle_min, angle_inc, range_max):
        self.grid[:] = False
        limit = self.size / 2.0
        for i, r in enumerate(ranges):
            if r <= 0.12 or r >= range_max: continue
            angle = angle_min + i * angle_inc
            lx, ly = r * math.cos(angle), r * math.sin(angle)
            if abs(lx) >= limit or abs(ly) >= limit: continue
            gx, gy = int((lx+limit)/self.res), int((ly+limit)/self.res)
            x0, x1 = max(0, gx-self.inflation_cells), min(self.n, gx+self.inflation_cells+1)
            y0, y1 = max(0, gy-self.inflation_cells), min(self.n, gy+self.inflation_cells+1)
            self.grid[x0:x1, y0:y1] = True

    def is_free(self, lx, ly):
        limit = self.size / 2.0
        gx, gy = int((lx+limit)/self.res), int((ly+limit)/self.res)
        if 0 <= gx < self.n and 0 <= gy < self.n:
            return not self.grid[gx, gy]
        return False

# ═══════════════════════════════════════════════════════════════════════
# Planners (PathRTR, Global A*, Local STAA*)
# ═══════════════════════════════════════════════════════════════════════

def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def rtr_time(x1, y1, th1, x2, y2, th2, v_max, w_max):
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 0.01: return abs(wrap_angle(th2 - th1)) / w_max
    ang = math.atan2(dy, dx)
    # Forward
    cost_f = (abs(wrap_angle(ang - th1)) + abs(wrap_angle(th2 - ang))) / w_max + dist / v_max
    # Backward
    ang_b = wrap_angle(ang + math.pi)
    cost_b = (abs(wrap_angle(ang_b - th1)) + abs(wrap_angle(th2 - ang_b))) / w_max + dist / v_max
    return min(cost_f, cost_b)

class GlobalPlanner:
    def __init__(self, v_max, w_max, res=0.2):
        self.v_max, self.w_max, self.res = v_max, w_max, res

    def _world_to_local(self, wx, wy, bx, by, bth):
        """Transform world (wx, wy) to robot-local frame."""
        dx, dy = wx - bx, wy - by
        c, s = math.cos(-bth), math.sin(-bth)
        return c * dx - s * dy, s * dx + c * dy

    def plan(self, start, goal, occ_grid, robot_pose=None):
        """A* in world frame, checking occupancy in robot-local frame."""
        sx, sy, sth = start; gx, gy, gth = goal
        # robot current pose for frame transform (use start if not provided)
        bx, by, bth = (robot_pose if robot_pose else (sx, sy, sth))
        pq = [(0, sx, sy, sth, [])]
        visited = set()
        while pq:
            c, x, y, th, path = heapq.heappop(pq)
            if math.hypot(x - gx, y - gy) < self.res:
                return path + [(gx, gy, gth)]
            gp = (round(x/self.res), round(y/self.res))
            if gp in visited: continue
            visited.add(gp)
            for dx, dy in [(self.res, 0), (-self.res, 0), (0, self.res), (0, -self.res),
                           (self.res, self.res), (self.res, -self.res),
                           (-self.res, self.res), (-self.res, -self.res)]:
                nx, ny = x + dx, y + dy
                # Transform world (nx, ny) → robot-local frame for collision check
                lx, ly = self._world_to_local(nx, ny, bx, by, bth)
                if not occ_grid.is_free(lx, ly):
                    continue
                nth = math.atan2(ny - y, nx - x)
                h = rtr_time(nx, ny, nth, gx, gy, gth, self.v_max, self.w_max)
                heapq.heappush(pq, (c + rtr_time(x,y,th,nx,ny,nth,self.v_max,self.w_max) + h,
                                    nx, ny, nth, path + [(x,y,th)]))
        return []

class STAAStarPlanner:
    def __init__(self, v_max, w_max, a_max=0.5, b_max=2.5, budget=0.08, dt=0.25):
        self.v_max, self.w_max, self.a_max, self.b_max, self.budget, self.dt = v_max, w_max, a_max, b_max, budget, dt
        # Increase action density for smoother paths
        self.actions = [(a, b) for a in np.linspace(-a_max, a_max, 7) for b in np.linspace(-b_max, b_max, 7)]

    def plan(self, start, goal, occ_grid):
        """STAA* in robot-local frame. start/goal expected in world frame; collision in local."""
        t0 = time.time()
        sx, sy, sth, sv, sw = start
        gx, gy, gth = goal
        bx, by, bth = sx, sy, sth  # current robot pose
        pq = [(rtr_time(sx,sy,sth,gx,gy,gth, self.v_max, self.w_max), 0, sx, sy, sth, sv, sw, None)]
        best = pq[0]
        while pq:
            if time.time() - t0 > self.budget: break
            f, g, x, y, th, v, w, first = heapq.heappop(pq)
            if f < best[0]: best = (f, g, x, y, th, v, w, first)
            if math.hypot(x - gx, y - gy) < 0.15:
                return first if first else (sv, sw)
            for a, b in self.actions:
                nv = float(np.clip(v + a * self.dt, -0.05, self.v_max))
                nw = float(np.clip(w + b * self.dt, -self.w_max, self.w_max))
                if abs(nw) < 1e-3:
                    nx = x + nv * self.dt * math.cos(th)
                    ny = y + nv * self.dt * math.sin(th)
                    nth = th
                else:
                    nth = th + nw * self.dt
                    nx = x + (nv/nw) * (math.sin(nth) - math.sin(th))
                    ny = y - (nv/nw) * (math.cos(nth) - math.cos(th))
                # Transform world (nx, ny) → robot-local frame for collision check
                dx_l = math.cos(-bth) * (nx-bx) - math.sin(-bth) * (ny-by)
                dy_l = math.sin(-bth) * (nx-bx) + math.cos(-bth) * (ny-by)
                if not occ_grid.is_free(dx_l, dy_l): continue
                ng = g + self.dt
                nh = rtr_time(nx, ny, nth, gx, gy, gth, self.v_max, self.w_max)
                act = (nv, nw) if first is None else first
                heapq.heappush(pq, (ng + nh, ng, nx, ny, nth, nv, nw, act))
        return best[-1] if best[-1] else (0.0, 0.0)

# ═══════════════════════════════════════════════════════════════════════
# Main ROS 2 Node
# ═══════════════════════════════════════════════════════════════════════

class ReactiveWBC(Node):
    JOINT_NAMES = ['joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
                   'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6']
    N_ARM, N_TOTAL = 6, 8
    PHASE_WAIT, PHASE_INIT_DELAY, PHASE_REACH, PHASE_GRASP, PHASE_RETRACT, PHASE_DONE = 0, 5, 1, 2, 3, 4
    PHASE_NAMES = ['WAIT', 'REACH', 'GRASP', 'RETRACT', 'DONE', 'INIT_DELAY']

    def __init__(self, target, v_max=0.15, w_max=1.0, precision=0.012, z_off=0.082, w_track=50.0, w_vis=5.0):
        super().__init__('staa_reactive_wbc', parameter_overrides=[
            rclpy.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])
        self.get_logger().info(f'STAA* Controller starting. Target: {target}')
        self.target = np.array(target)
        self.v_max, self.w_max, self.precision = v_max, w_max, precision
        self.z_off = z_off
        
        # Planners and Solver
        self.grid = LocalOccupancyGrid()
        self.global_p = GlobalPlanner(v_max, w_max)
        self.staa_p = STAAStarPlanner(v_max, w_max)
        self.wbk = WholeBodyKinematics(build_mycobot_chain(z_off))
        self.qp = QPSolver(n_u=self.N_TOTAL, w_track=w_track, w_vis=w_vis)
        
        # State
        self.phase = self.PHASE_WAIT
        self.bx, self.by, self.bth = 0.0, 0.0, 0.0
        self.q_arm = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q_measured = [0.0]*self.N_ARM
        self.global_path = []
        self.last_global_update = 0.0
        self.odom_ok = False
        self.grip_sent = False
        self.retract_start = None
        self.ee_trail, self.base_trail = [], []
        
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
        if not self.odom_ok:
            self.get_logger().info('First odom received.')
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
            old_q = self.q_measured
            self.q_measured = [msg.position[msg.name.index(n)] for n in self.JOINT_NAMES]
            if not any(old_q):
                self.get_logger().info('Joint states received.')
            idx_g = msg.name.index('gripper_controller')
            js = JointState(header=Header(stamp=self.get_clock().now().to_msg()))
            for name, _, mult in MIMIC_JOINTS:
                js.name.append(name); js.position.append(msg.position[idx_g] * mult)
            self.mimic_pub.publish(js)
        except: pass

    def _scan_cb(self, msg):
        self.grid.update_from_scan(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_max)
        self.closest_obstacle_dist = 999.0
        self.closest_obstacle_angle = 0.0
        for i, r in enumerate(msg.ranges):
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

        # Target sphere (green)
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

        # Global Path
        if self.global_path:
            path = mk('path', 0, Marker.LINE_STRIP)
            path.scale.x = 0.02
            path.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.5)
            for x, y, th in self.global_path:
                path.points.append(Point(x=x, y=y, z=0.02))
            ma.markers.append(path)

        # Obstacle marker (red sphere if close)
        if getattr(self, 'closest_obstacle_dist', 999.0) < 0.35: # Using 0.35 as obstacle_margin
            obs_angle_w = self.bth + self.closest_obstacle_angle
            obs = mk('obstacle', 0, Marker.SPHERE)
            obs.scale.x = obs.scale.y = obs.scale.z = 0.06
            obs.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.8)
            obs.pose.position = Point(
                x=self.bx + self.closest_obstacle_dist * math.cos(obs_angle_w),
                y=self.by + self.closest_obstacle_dist * math.sin(obs_angle_w),
                z=0.15)
            ma.markers.append(obs)

        # Base trail (blue)
        self.base_trail.append((self.bx, self.by))
        if len(self.base_trail) > 200: self.base_trail.pop(0)
        if len(self.base_trail) > 1:
            bt = mk('base_trail', 0, Marker.LINE_STRIP)
            bt.scale.x = 0.006
            bt.color = ColorRGBA(r=0.3, g=0.5, b=1.0, a=0.8)
            for bx, by in self.base_trail:
                bt.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(bt)

        # EE trail (green)
        if tcp_w is not None:
            self.ee_trail.append((tcp_w[0], tcp_w[1], tcp_w[2]))
            if len(self.ee_trail) > 200: self.ee_trail.pop(0)

        if len(self.ee_trail) > 1:
            et = mk('ee_trail', 0, Marker.LINE_STRIP)
            et.scale.x = 0.004
            et.color = ColorRGBA(r=0.3, g=1.0, b=0.0, a=0.9)
            for ex, ey, ez in self.ee_trail:
                et.points.append(Point(x=ex, y=ey, z=ez))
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
        info.scale.z = 0.04
        info.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        info.pose.position = Point(x=tx, y=ty, z=tz + 0.20)
        err_s = f'{current_ee_err*1e3:.1f}mm' \
            if current_ee_err < 9999 else '–'
        obs_dist = getattr(self, 'closest_obstacle_dist', 999.0)
        obs_s = f'{obs_dist:.2f}m' \
            if obs_dist < 5.0 else '∞'
        info.text = (f'{self.PHASE_NAMES[self.phase]} | '
                     f'TCP={err_s} | obs={obs_s} | '
                     f'{"GRASPED" if self.grip_sent else "open"}')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    def control_loop(self):
        try:
            self._control_loop_impl()
        except Exception as e:
            import traceback
            self.get_logger().error(f'control_loop EXCEPTION: {e}\n{traceback.format_exc()}')

    def _control_loop_impl(self):
        if self.phase == self.PHASE_WAIT:
            if self.odom_ok:
                self.get_logger().info('First odom received. Rotating arm to forward CARRY_POSE.')
                traj = JointTrajectory(joint_names=self.JOINT_NAMES)
                traj.points.append(JointTrajectoryPoint(positions=[-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0], time_from_start=Duration(sec=2)))
                self.arm_pub.publish(traj)
                self.phase = self.PHASE_INIT_DELAY
                self.init_start_time = self.get_clock().now()
            return

        if self.phase == self.PHASE_INIT_DELAY:
            if (self.get_clock().now() - self.init_start_time).nanoseconds > 2.5e9:
                self.get_logger().info('Transitioning to REACH phase.')
                self.phase = self.PHASE_REACH
                self.global_path = self.global_p.plan((self.bx, self.by, self.bth), (self.target[0], self.target[1], 0.0), self.grid)
                if not self.global_path:
                    self.get_logger().error('Initial Global Plan FAILED!')
            else:
                # Log odom status occasionally
                if not hasattr(self, '_last_wait_log'): self._last_wait_log = 0.0
                if time.time() - self._last_wait_log > 5.0:
                    self.get_logger().info('Waiting for /odom...')
                    self._last_wait_log = time.time()
            return
        q_fb = self.q_measured
        tcp_w = self.wbk.forward_world(q_fb, self.bx, self.by, self.bth)
        current_ee_err = np.linalg.norm(self.target - tcp_w)
        self._publish_markers(tcp_w, current_ee_err)
        if self.phase == self.PHASE_REACH:
            now = time.time()
            if now - self.last_global_update > 2.0:
                self.global_path = self.global_p.plan(
                    (self.bx, self.by, self.bth),
                    (self.target[0], self.target[1], 0.0),
                    self.grid,
                    robot_pose=(self.bx, self.by, self.bth))
                self.last_global_update = now
                path_len = len(self.global_path)
                self.get_logger().info(f'Global path updated: {path_len} nodes')
            if not self.global_path:
                self.get_logger().warn('No global path — publishing zero vel')
                self.cmd_pub.publish(Twist()); return
            target_node = self.global_path[-1]
            for node in self.global_path:
                if math.hypot(node[0]-self.bx, node[1]-self.by) > 1.5: target_node = node; break
            staa_vel = self.staa_p.plan((self.bx, self.by, self.bth, 0.1, 0.0), target_node, self.grid)
            v_staa, w_staa = float(staa_vel[0]), float(staa_vel[1])

            # ── Obstacle info ──────────────────────────────────────────
            obs_dist = getattr(self, 'closest_obstacle_dist', 999.0)
            obs_angle = getattr(self, 'closest_obstacle_angle', 0.0)
            obstacle_margin = 0.45  # start reacting at this distance

            # ── Fallback when STAA* returns zero ───────────────────────
            if abs(v_staa) < 1e-6 and abs(w_staa) < 1e-6:
                if obs_dist < obstacle_margin and abs(obs_angle) < math.pi / 2:
                    # Obstacle ahead & close — steer away, do NOT drive forward
                    v_staa = 0.0
                    w_staa = -math.copysign(self.w_max * 0.7, obs_angle)
                    self.get_logger().info(
                        f'STAA* fallback: AVOIDING obs@{obs_dist:.2f}m '
                        f'angle={math.degrees(obs_angle):.0f}° → w={w_staa:.2f}')
                else:
                    # No immediate danger — proportional drive to target
                    dx = target_node[0] - self.bx
                    dy = target_node[1] - self.by
                    goal_angle = math.atan2(dy, dx)
                    angle_err = wrap_angle(goal_angle - self.bth)
                    dist = math.hypot(dx, dy)
                    if abs(angle_err) > 0.3:
                        v_staa = 0.0
                        w_staa = float(np.clip(1.5 * angle_err, -self.w_max, self.w_max))
                    else:
                        v_staa = float(np.clip(0.5 * dist, 0.05, self.v_max))
                        w_staa = float(np.clip(1.0 * angle_err, -self.w_max, self.w_max))

            error = self.target - tcp_w
            dist_2d = math.hypot(self.target[0]-self.bx, self.target[1]-self.by)
            is_near = dist_2d < 0.5
            u_min = np.array([-0.05, -self.w_max] + ([-2.0]*6 if is_near else [0.0]*6))
            u_max = np.array([self.v_max, self.w_max] + ([2.0]*6 if is_near else [0.0]*6))
            J = self.wbk.jacobian_world(q_fb, self.bx, self.by, self.bth)

            # Desired TCP velocity (with clamping to match original script)
            k_p = 1.5
            x_dot_des = k_p * error
            speed = np.linalg.norm(x_dot_des)
            if speed > 0.10:
                x_dot_des *= 0.10 / speed

            # ── Build obstacle constraint for QP ──────────────────────
            obs_constraints = None
            if obs_dist < obstacle_margin:
                # Prevent QP from commanding velocity toward the obstacle.
                # In robot frame the obstacle direction is (cos(obs_angle), sin(obs_angle)).
                # For a diff-drive robot the instantaneous velocity toward the obstacle
                # is  v · cos(obs_angle).  We require  -v·cos(obs_angle) ≥ 0  (don't approach).
                a_obs = np.zeros(self.N_TOTAL)
                a_obs[0] = -math.cos(obs_angle)          # v component
                repulsive = 0.03 * max(0.0, obstacle_margin - obs_dist) / obstacle_margin
                obs_constraints = [(a_obs, repulsive)]

            u = self.qp.solve(J, x_dot_des, u_min, u_max,
                              obstacle_constraints=obs_constraints)

            tw = Twist()
            if is_near:
                tw.linear.x = float(np.clip(u[0], -0.05, self.v_max))
                tw.angular.z = float(np.clip(u[1], -self.w_max, self.w_max))
            else:
                tw.linear.x = v_staa
                tw.angular.z = w_staa

            # ── Emergency safety layer (always active) ────────────────
            if obs_dist < obstacle_margin:
                # Only react to obstacles in the forward arc (±90 degrees)
                if abs(obs_angle) < 1.6: 
                    # 1. Scale forward speed down smoothly
                    # Stop completely at 0.18m, start slowing at obstacle_margin
                    safety_scale = np.clip((obs_dist - 0.18) / (obstacle_margin - 0.18), 0.0, 1.0)
                    if tw.linear.x > 0:
                        tw.linear.x *= (safety_scale ** 2) # Quadratic drop for smoothness
                    
                    # 2. Blend in lateral repulsion (steering)
                    # The closer the obstacle, the stronger we steer away.
                    repulsion_strength = (1.0 - safety_scale) * math.cos(obs_angle)
                    avoid_w = -math.copysign(self.w_max * 1.2, obs_angle) * repulsion_strength
                    
                    # Smoothly blend the target steering and avoidance steering
                    tw.angular.z = float(np.clip(tw.angular.z * safety_scale + avoid_w, 
                                                 -self.w_max, self.w_max))

            self.cmd_pub.publish(tw)
            
            # Log velocity periodically
            if not hasattr(self, '_last_vel_log'): self._last_vel_log = 0.0
            if time.time() - self._last_vel_log > 2.0:
                mode_str = "QP" if is_near else "STAA"
                self.get_logger().info(f'REACH ({mode_str}): dist={dist_2d:.2f}m ee={np.linalg.norm(error)*1e3:.0f}mm v={tw.linear.x:.3f} w={tw.angular.z:.3f} obs={obs_dist:.2f}m')
                self._last_vel_log = time.time()
            new_q = [self.q_arm[i] + u[2+i]*self.dt for i in range(6)]
            for i in range(6): new_q[i] = float(np.clip(new_q[i], JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
            self.q_arm = new_q
            traj = JointTrajectory(joint_names=self.JOINT_NAMES)
            traj.points.append(JointTrajectoryPoint(positions=new_q, time_from_start=Duration(nanosec=80000000)))
            self.arm_pub.publish(traj)
            if np.linalg.norm(error) < self.precision:
                self.phase = self.PHASE_GRASP; self.cmd_pub.publish(Twist())
                self.get_logger().info('✓ REACHED → GRASP')
        elif self.phase == self.PHASE_GRASP:
            if not self.grip_sent:
                traj = JointTrajectory(joint_names=['gripper_controller'])
                traj.points.append(JointTrajectoryPoint(positions=[-0.7], time_from_start=Duration(sec=1)))
                self.grip_pub.publish(traj); self.grip_sent = True; self.retract_start = self.get_clock().now()
            if (self.get_clock().now() - self.retract_start).nanoseconds > 1.5e9: self.phase = self.PHASE_RETRACT
        elif self.phase == self.PHASE_RETRACT:
            traj = JointTrajectory(joint_names=self.JOINT_NAMES)
            traj.points.append(JointTrajectoryPoint(positions=CARRY_POSE, time_from_start=Duration(sec=2)))
            self.arm_pub.publish(traj)
            if (self.get_clock().now() - self.retract_start).nanoseconds > 4e9: self.phase = self.PHASE_DONE; self.get_logger().info('DONE')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target-x', type=float, default=1.0)
    parser.add_argument('--target-y', type=float, default=0.0)
    parser.add_argument('--target-z', type=float, default=0.3)
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = ReactiveWBC(target=(args.target_x, args.target_y, args.target_z))
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: rclpy.shutdown()

if __name__ == '__main__': main()
