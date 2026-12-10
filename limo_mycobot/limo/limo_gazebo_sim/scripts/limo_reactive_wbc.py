#!/usr/bin/env python3
"""
Reactive Whole-Body Controller (WBC) for Limo + MyCobot.

Inspired by Ben Burgess-Limerick's thesis: "Manipulation on-the-move:
Mobile manipulation in dynamic, unstructured environments" (QUT, 2024).

CORE CONCEPT:
  At every control tick (20 Hz), a Quadratic Program (QP) simultaneously
  optimises base velocities (v, ω) and arm joint velocities (qdot_1..6)
  to:
     1. Drive the TCP toward a world-frame target (task tracking).
     2. Keep the target inside the depth camera's field of view
        (visibility maximisation).
     3. Avoid obstacles detected by the on-board 2-D LiDAR
        (reactive collision avoidance).
     4. Minimise control effort (regularisation).

  The result is smooth, simultaneous base+arm motion with no
  "stop-then-reach" phases.

Usage:
    ros2 run limo_gazebo_sim limo_reactive_wbc.py \\
        --target-x 1.5 --target-y 0.5 --target-z 0.3

    Optional:
        --drive-speed      <m/s>  max base forward speed (default 0.15)
        --turn-rate        <r/s>  max base turn rate     (default 1.0)
        --grasp-precision  <m>    TCP error to trigger grasp (default 0.012)
        --tcp-z-offset     <m>    flange→fingertip offset (default 0.082)
        --w-track          <f>    tracking weight   (default 50.0)
        --w-vis            <f>    visibility weight (default 5.0)
        --w-reg            <f>    regularisation wt (default 0.5)
        --obstacle-margin  <m>    collision margin  (default 0.30)
"""

import argparse, math, time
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

# Try OSQP first (fast, warm-startable), fall back to scipy SLSQP
try:
    import osqp
    from scipy import sparse
    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False
    from scipy.optimize import minimize as scipy_minimize


# ═══════════════════════════════════════════════════════════════════════
# Kinematic constants (from URDF / proven in gripper_pick.py)
# ═══════════════════════════════════════════════════════════════════════
JOINT_LIMITS = [
    (-2.88,  2.88),   # j1
    (-2.36,  2.36),   # j2
    (-2.53,  2.53),   # j3
    (-2.88,  2.88),   # j4
    (-2.88,  2.88),   # j5
    (-3.05,  3.05),   # j6
]

# Max joint velocities (rad/s) — conservative for the small MyCobot 280
MAX_QDOT = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]

MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',  'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2', 'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller', 1.0),
]

CARRY_POSE = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]


# ═══════════════════════════════════════════════════════════════════════
# KDL chain builder (reused from gripper_pick.py)
# ═══════════════════════════════════════════════════════════════════════
def build_mycobot_chain(tcp_z_offset: float = 0.082) -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
    # Footprint to joint1
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed), PyKDL.Frame(R(0,0,1.57079633), PyKDL.Vector(0,0,0.15))))
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0,0,0), PyKDL.Vector(0,0,0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0,1.5708,-1.5708), PyKDL.Vector(0,0,0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0,0,0), PyKDL.Vector(-0.1104,0,0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0,0,-1.5708), PyKDL.Vector(-0.096,0,0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(1.5708,-1.5708,0), PyKDL.Vector(0,-0.07318,0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(-1.5708,0,0), PyKDL.Vector(0,0.0456,0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("tcp", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(PyKDL.Rotation.Identity(),
                    PyKDL.Vector(0,0,tcp_z_offset))))
    return chain


# ═══════════════════════════════════════════════════════════════════════
# Whole-Body Kinematics: combined base + arm Jacobian
# ═══════════════════════════════════════════════════════════════════════
class WholeBodyKinematics:
    """
    Computes the 3×8 whole-body Jacobian that maps
    u = [v, ω, qdot_1..6]^T  →  TCP velocity in the WORLD frame.

    The base contributes two columns (differential-drive):
       col 0 (v):  direction the base currently faces  [cosθ, sinθ, 0]
       col 1 (ω):  cross product  [-p_y, p_x, 0]  where p is the vector
                    from the base origin to TCP in the world frame.
    The arm contributes six columns from the standard PyKDL Jacobian,
    rotated into the world frame.
    """

    def __init__(self, chain: PyKDL.Chain):
        self.chain      = chain
        self.n_arm      = chain.getNrOfJoints()  # 6
        self.n_total    = 2 + self.n_arm          # 8
        self.fk         = PyKDL.ChainFkSolverPos_recursive(chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(chain)

    def _qa(self, q):
        qa = PyKDL.JntArray(self.n_arm)
        for i in range(self.n_arm):
            qa[i] = float(q[i])
        return qa

    def forward_world(self, q_arm, base_x, base_y, base_theta):
        """TCP position in world frame."""
        f = PyKDL.Frame()
        self.fk.JntToCart(self._qa(q_arm), f)
        c, s = math.cos(base_theta), math.sin(base_theta)
        # Arm FK is in the arm-base (joint1) frame
        lx, ly, lz = f.p.x(), f.p.y(), f.p.z()
        wx = base_x + c * lx - s * ly
        wy = base_y + s * lx + c * ly
        wz = lz
        return np.array([wx, wy, wz])

    def jacobian_world(self, q_arm, base_x, base_y, base_theta):
        """
        Returns (3, 8) Jacobian mapping u = [v, ω, qdot1..6]
        to world-frame TCP velocity.
        """
        # ── Arm Jacobian in arm-local frame (position rows only) ──
        jac_kdl = PyKDL.Jacobian(self.n_arm)
        self.jac_solver.JntToJac(self._qa(q_arm), jac_kdl)
        J_arm_local = np.zeros((3, self.n_arm))
        for r in range(3):
            for c in range(self.n_arm):
                J_arm_local[r, c] = jac_kdl[r, c]

        # Rotation matrix base → world  (yaw only)
        c, s = math.cos(base_theta), math.sin(base_theta)
        R_bw = np.array([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ])

        # Arm Jacobian in world frame
        J_arm_world = R_bw @ J_arm_local   # (3, 6)

        # ── Base Jacobian columns ──
        # TCP position in world frame
        tcp_w = self.forward_world(q_arm, base_x, base_y, base_theta)
        # Vector from base origin to TCP in world frame
        px = tcp_w[0] - base_x
        py = tcp_w[1] - base_y

        # col for linear velocity v: direction the base faces
        J_base = np.zeros((3, 2))
        J_base[0, 0] = c          # dx/dv
        J_base[1, 0] = s          # dy/dv
        J_base[2, 0] = 0.0        # dz/dv (planar)
        # col for angular velocity ω: cross [0,0,1] × [px,py,pz]
        J_base[0, 1] = -py        # dx/dω
        J_base[1, 1] =  px        # dy/dω
        J_base[2, 1] = 0.0        # dz/dω

        # ── Combined 3×8 ──
        J = np.hstack([J_base, J_arm_world])
        return J


# ═══════════════════════════════════════════════════════════════════════
# QP Solver wrapper
# ═══════════════════════════════════════════════════════════════════════
class QPSolver:
    """
    Solves the whole-body QP at every tick:

        min  w_track * || J u - x_dot_des ||^2
           + w_vis   * f_vis(u)
           + w_reg   * || u ||^2
        s.t. u_min <= u <= u_max
             obstacle constraints (if any)
    """

    def __init__(self, n_u=8, w_track=50.0, w_vis=5.0, w_reg=0.5):
        self.n_u    = n_u
        self.w_track = w_track
        self.w_vis   = w_vis
        self.w_reg   = w_reg
        self._osqp_solver = None

    def solve(self, J, x_dot_des, u_min, u_max,
              vis_grad=None, obstacle_constraints=None):
        """
        J:          (3, n_u) Jacobian
        x_dot_des:  (3,) desired EE velocity
        u_min/max:  (n_u,) velocity bounds
        vis_grad:   (n_u,) gradient of visibility cost (optional)
        obstacle_constraints: list of (a_i, b_i) tuples where a_i^T u >= b_i

        Returns: u (n_u,) optimal velocity command
        """
        n = self.n_u

        # ── Build QP: min 0.5 u^T P u + q^T u ──
        # Tracking: w_track * (Ju - xd)^T (Ju - xd)
        #         = w_track * (u^T J^T J u - 2 xd^T J u + xd^T xd)
        P = self.w_track * (J.T @ J) + self.w_reg * np.eye(n)
        q_vec = -self.w_track * (J.T @ x_dot_des)

        # Visibility gradient (linear term pushing toward better visibility)
        if vis_grad is not None:
            q_vec += self.w_vis * vis_grad

        if HAS_OSQP:
            return self._solve_osqp(P, q_vec, u_min, u_max,
                                    obstacle_constraints)
        else:
            return self._solve_scipy(P, q_vec, u_min, u_max,
                                     obstacle_constraints)

    def _solve_osqp(self, P, q_vec, u_min, u_max, obs_constraints):
        n = self.n_u

        # Bounds as inequality constraints: I u >= u_min, I u <= u_max
        A_list = [sparse.eye(n)]
        l_list = [u_min.copy()]
        u_list = [u_max.copy()]

        # Obstacle constraints: a^T u >= b  →  a^T u in [b, +inf]
        if obs_constraints:
            for a_i, b_i in obs_constraints:
                A_list.append(sparse.csc_matrix(a_i.reshape(1, -1)))
                l_list.append(np.array([b_i]))
                u_list.append(np.array([1e10]))

        A = sparse.vstack(A_list, format='csc')
        l = np.concatenate(l_list)
        u = np.concatenate(u_list)

        P_sparse = sparse.csc_matrix(P)

        # Recreate the solver each tick to handle changing constraint
        # dimensions (obstacle constraints appear/disappear).
        # OSQP setup is fast enough at 20 Hz for our 8-variable problem.
        solver = osqp.OSQP()
        solver.setup(P_sparse, q_vec, A, l, u,
                     warm_starting=True,
                     verbose=False,
                     eps_abs=1e-4, eps_rel=1e-4,
                     max_iter=200,
                     polish=False)

        result = solver.solve()
        if result.info.status == 'solved' or \
           result.info.status == 'solved_inaccurate':
            return result.x
        else:
            # Fallback: zero command
            return np.zeros(self.n_u)

    def _solve_scipy(self, P, q_vec, u_min, u_max, obs_constraints):
        from scipy.optimize import minimize as _min
        n = self.n_u

        def objective(u):
            return 0.5 * u @ P @ u + q_vec @ u

        def gradient(u):
            return P @ u + q_vec

        bounds = list(zip(u_min, u_max))

        constraints = []
        if obs_constraints:
            for a_i, b_i in obs_constraints:
                constraints.append({
                    'type': 'ineq',
                    'fun': lambda u, a=a_i, b=b_i: a @ u - b,
                    'jac': lambda u, a=a_i: a,
                })

        res = _min(objective, np.zeros(n), jac=gradient,
                   method='SLSQP', bounds=bounds,
                   constraints=constraints,
                   options={'maxiter': 50, 'ftol': 1e-6})
        return res.x if res.success else np.zeros(n)


# ═══════════════════════════════════════════════════════════════════════
# Main ROS 2 Node
# ═══════════════════════════════════════════════════════════════════════
class ReactiveWBC(Node):

    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_ARM    = 6
    N_TOTAL  = 8    # v, ω, q1..q6
    BASE_TO_JOINT1_Z = 0.15

    # State Machine Phases
    PHASE_WAIT_ODOM   = 0
    PHASE_INIT_DELAY  = 5
    PHASE_WBC_REACH   = 1    # whole-body reactive reaching
    PHASE_GRASP       = 2    # close gripper
    PHASE_RETRACT     = 3    # retract arm
    PHASE_DONE        = 4

    PHASE_NAMES = ['WAIT', 'WBC_REACH', 'GRASP', 'RETRACT', 'DONE', 'INIT_DELAY']

    # Camera FOV for visibility cost (Limo depth camera ≈ 86° horizontal)
    CAMERA_HFOV_RAD = math.radians(86.0)

    def __init__(self, target_world,
                 drive_speed=0.15, turn_rate=1.0,
                 grasp_precision=0.012, tcp_z_offset=0.082,
                 w_track=50.0, w_vis=5.0, w_obs=10.0, w_reg=0.5,
                 obstacle_margin=0.30):
        super().__init__('reactive_wbc',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time',
                                 rclpy.Parameter.Type.BOOL, True),
                         ])

        self.target_world    = np.array(target_world, dtype=float)
        self.drive_speed     = drive_speed
        self.turn_rate       = turn_rate
        self.grasp_precision = grasp_precision
        self.tcp_z_offset    = tcp_z_offset
        self.obstacle_margin = obstacle_margin
        self.w_vis           = w_vis
        self.w_obs           = w_obs

        self.get_logger().info(
            f'Reactive WBC | target=({target_world[0]:.2f},'
            f'{target_world[1]:.2f},{target_world[2]:.2f}) | '
            f'OSQP={"YES" if HAS_OSQP else "NO (scipy fallback)"}')

        # Kinematics + solver
        chain = build_mycobot_chain(tcp_z_offset)
        self.wbk    = WholeBodyKinematics(chain)
        self.qp     = QPSolver(n_u=self.N_TOTAL,
                               w_track=w_track, w_vis=w_vis, w_reg=w_reg)

        # State
        self.phase         = self.PHASE_WAIT_ODOM
        self.odom_received = False
        self.base_x = self.base_y = self.base_theta = 0.0
        self.q_arm         = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q_measured    = [0.0] * self.N_ARM
        self.gripper_closed = False
        self.grip_sent     = False
        self.retract_start = None
        self.ee_trail      = []
        self.base_trail    = []
        self.current_ee_err = float('inf')

        # Obstacle data from LiDAR
        self.closest_obstacle_dist  = float('inf')
        self.closest_obstacle_angle = 0.0
        self.scan_ranges = []
        self.scan_angle_min = 0.0
        self.scan_angle_increment = 0.0

        # ── Publishers ──
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub     = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub    = self.create_publisher(
            JointTrajectory,
            '/mycobot_gripper_controller/joint_trajectory', 10)
        self.marker_pub  = self.create_publisher(
            MarkerArray, '/wbc_markers', 10)
        self.mimic_js_pub = self.create_publisher(
            JointState, '/joint_states_mimic_fix', 10)

        # TF
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer      = tf2_ros.Buffer()
        self.tf_listener    = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── Subscribers ──
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, '/limo/scan', self._scan_cb, 10)

        # Control timer at 20 Hz
        self.dt = 0.05
        self.timer = self.create_timer(self.dt, self.control_loop)

    # ── Callbacks ────────────────────────────────────────────────────
    def _odom_cb(self, msg: Odometry):
        self.odom_received = True
        self.base_x = msg.pose.pose.position.x
        self.base_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny = 2*(q.w*q.z + q.x*q.y)
        cosy = 1 - 2*(q.y*q.y + q.z*q.z)
        self.base_theta = math.atan2(siny, cosy)
        # Broadcast TF
        t = TransformStamped()
        t.header.stamp    = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id  = 'base_footprint'
        t.transform.translation.x = self.base_x
        t.transform.translation.y = self.base_y
        t.transform.translation.z = 0.0
        t.transform.rotation      = q
        self.tf_broadcaster.sendTransform(t)

    def _joint_state_cb(self, msg: JointState):
        try:
            current_q = []
            for name in self.JOINT_NAMES:
                idx = msg.name.index(name)
                current_q.append(msg.position[idx])
            self.q_measured = current_q
        except (ValueError, IndexError):
            pass
        # Mimic joint publishing
        try:
            idx_g = msg.name.index('gripper_controller')
            drv = msg.position[idx_g]
        except (ValueError, IndexError):
            return
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        for mimic_name, _, mult in MIMIC_JOINTS:
            js.name.append(mimic_name)
            js.position.append(drv * mult)
        self.mimic_js_pub.publish(js)

    def _scan_cb(self, msg: LaserScan):
        """Process LiDAR scan — find closest obstacle."""
        self.scan_ranges = list(msg.ranges)
        self.scan_angle_min = msg.angle_min
        self.scan_angle_increment = msg.angle_increment
        min_dist = float('inf')
        min_angle = 0.0
        for i, r in enumerate(msg.ranges):
            if msg.range_min < r < msg.range_max and r < min_dist:
                min_dist = r
                min_angle = msg.angle_min + i * msg.angle_increment
        self.closest_obstacle_dist  = min_dist
        self.closest_obstacle_angle = min_angle

    # ── Helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _wrap(a):
        while a >  math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a

    def _base_to_world(self, lx, ly, lz):
        c, s = math.cos(self.base_theta), math.sin(self.base_theta)
        return (self.base_x + c*lx - s*ly,
                self.base_y + s*lx + c*ly, lz)

    # ── Gripper ──────────────────────────────────────────────────────
    def _send_gripper(self, pos, dur=1.5):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_controller']
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        pt.time_from_start = Duration(sec=int(dur),
                                      nanosec=int((dur % 1)*1e9))
        traj.points.append(pt)
        self.grip_pub.publish(traj)

    def _open_gripper(self):  self._send_gripper(0.15)
    def _close_gripper(self): self._send_gripper(-0.7)

    # ── Arm ──────────────────────────────────────────────────────────
    def _send_arm(self, positions, duration_ns=80_000_000):
        traj = JointTrajectory()
        traj.joint_names = self.JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = list(positions)
        pt.time_from_start = Duration(sec=0, nanosec=duration_ns)
        traj.points.append(pt)
        self.arm_pub.publish(traj)

    # ── TCP tracking via TF ──────────────────────────────────────────
    def _track_ee(self):
        """Returns TCP world position as np.array or None."""
        try:
            tf = self.tf_buffer.lookup_transform(
                'base_footprint', 'joint6_flange', rclpy.time.Time())
            lx = tf.transform.translation.x
            ly = tf.transform.translation.y
            lz = tf.transform.translation.z
            qx = tf.transform.rotation.x
            qy = tf.transform.rotation.y
            qz = tf.transform.rotation.z
            qw = tf.transform.rotation.w
            # TCP offset along flange Z
            tx_l = 2*(qx*qz + qw*qy) * self.tcp_z_offset
            ty_l = 2*(qy*qz - qw*qx) * self.tcp_z_offset
            tz_l = (1 - 2*(qx*qx + qy*qy)) * self.tcp_z_offset
            wx, wy, wz = self._base_to_world(lx+tx_l, ly+ty_l, lz+tz_l)
            self.ee_trail.append((wx, wy, wz))
            if len(self.ee_trail) > 3000:
                self.ee_trail.pop(0)
            return np.array([wx, wy, wz])
        except Exception:
            return None

    # ── Visibility cost gradient ──────────────────────────────────────
    def _visibility_gradient(self, q_arm):
        """
        Gradient of a visibility cost w.r.t. u = [v, ω, qdot1..6].

        The cost penalises the target being far from the camera's optical
        axis. The depth camera is mounted on the base facing forward, so
        the "bearing to target" in the base frame determines visibility.

        We want the target to stay at bearing ≈ 0 (straight ahead).
        cost = bearing^2
        d(cost)/dω = 2 * bearing * d(bearing)/dω
        d(bearing)/dω ≈ -1  (turning right reduces left-side bearing)
        """
        # Target in base frame
        dx = self.target_world[0] - self.base_x
        dy = self.target_world[1] - self.base_y
        c, s = math.cos(-self.base_theta), math.sin(-self.base_theta)
        local_x = c*dx - s*dy
        local_y = s*dx + c*dy
        bearing = math.atan2(local_y, max(local_x, 0.01))

        half_fov = self.CAMERA_HFOV_RAD / 2.0

        # If target is in FOV, no visibility cost
        if abs(bearing) < half_fov * 0.5:
            return np.zeros(self.N_TOTAL)

        # Gradient: penalise ω that moves bearing away from centre
        grad = np.zeros(self.N_TOTAL)
        # d(bearing)/dω ≈ -1
        grad[1] = -2.0 * bearing   # push ω to reduce bearing
        return grad

    # ── Obstacle avoidance ────────────────────────────────────────────
    def _repulsive_gradient(self):
        """
        Gradient of a repulsive potential field: pushes base away from obstacles.
        Cost = 0.5 * (1/d - 1/d_max)^2  if d < d_max
        """
        d = self.closest_obstacle_dist
        d_max = self.obstacle_margin
        if d >= d_max or d <= 0.05:
            return np.zeros(self.N_TOTAL)

        # Direction of obstacle in base frame
        angle = self.closest_obstacle_angle
        # Add a dead-center bias to prevent getting stuck facing the obstacle
        if abs(angle) < 0.2:
            angle = 0.2 if angle >= 0 else -0.2

        grad = np.zeros(self.N_TOTAL)

        # Repulsive magnitude
        mag = (1.0/d - 1.0/d_max) * (1.0/(d*d))

        # Push angular velocity ω to turn away.
        grad[0] = mag * math.cos(angle)  # push back on v
        grad[1] = mag * math.sin(angle)  # push ω away from obstacle
        return grad

    def _obstacle_constraints(self):
        """
        Build linear constraints from LiDAR data:
            ∇d^T u >= -α * (d - d_min) / (d_max - d_min)
        """
        constraints = []
        d = self.closest_obstacle_dist
        d_min = 0.18   # hard stop
        d_max = self.obstacle_margin

        if d >= d_max or d <= 0.0:
            return constraints

        obs_angle = self.closest_obstacle_angle
        alpha = 1.0
        safety_ratio = (d - d_min) / max(d_max - d_min, 0.01)
        safety_ratio = max(0.0, min(1.0, safety_ratio))

        # Prevent velocity into the obstacle
        a = np.zeros(self.N_TOTAL)
        a[0] = -math.cos(obs_angle)
        a[1] = 0.0  # ω handled by potential field
        b = -alpha * safety_ratio
        constraints.append((a, b))
        return constraints

    # ── RViz markers ─────────────────────────────────────────────────
    def _publish_markers(self):
        ma  = MarkerArray()
        now = self.get_clock().now().to_msg()
        tx, ty, tz = self.target_world

        def mk(ns, mid, mtype):
            m = Marker()
            m.header = Header(stamp=now, frame_id='odom')
            m.ns = ns; m.id = mid
            m.type = mtype; m.action = Marker.ADD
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
        ring.scale.x = ring.scale.y = self.grasp_precision * 2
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
            fov_angle = self.base_theta + sign * self.CAMERA_HFOV_RAD / 2
            fov.points.append(Point(
                x=self.base_x, y=self.base_y, z=0.15))
            fov.points.append(Point(
                x=self.base_x + fov_len * math.cos(fov_angle),
                y=self.base_y + fov_len * math.sin(fov_angle),
                z=0.15))
            ma.markers.append(fov)

        # Obstacle marker (red sphere if close)
        if self.closest_obstacle_dist < self.obstacle_margin:
            obs_angle_w = self.base_theta + self.closest_obstacle_angle
            obs = mk('obstacle', 0, Marker.SPHERE)
            obs.scale.x = obs.scale.y = obs.scale.z = 0.06
            obs.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.8)
            obs.pose.position = Point(
                x=self.base_x + self.closest_obstacle_dist * math.cos(obs_angle_w),
                y=self.base_y + self.closest_obstacle_dist * math.sin(obs_angle_w),
                z=0.15)
            ma.markers.append(obs)

        # Base trail (blue)
        if len(self.base_trail) > 1:
            bt = mk('base_trail', 0, Marker.LINE_STRIP)
            bt.scale.x = 0.006
            bt.color = ColorRGBA(r=0.3, g=0.5, b=1.0, a=0.8)
            for bx, by in self.base_trail:
                bt.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(bt)

        # EE trail (green)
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
                        if self.gripper_closed
                        else ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0))
            ee.pose.position = Point(x=ex, y=ey, z=ez)
            ma.markers.append(ee)

        # Velocity arrow
        va = mk('vel_arrow', 0, Marker.ARROW)
        va.scale.x = 0.008; va.scale.y = 0.018; va.scale.z = 0.018
        va.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.9)
        va.points.append(Point(x=self.base_x, y=self.base_y, z=0.05))
        va.points.append(Point(
            x=self.base_x + 0.18*math.cos(self.base_theta),
            y=self.base_y + 0.18*math.sin(self.base_theta),
            z=0.05))
        ma.markers.append(va)

        # Info text
        info = mk('info', 0, Marker.TEXT_VIEW_FACING)
        info.scale.z = 0.04
        info.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        info.pose.position = Point(x=tx, y=ty, z=tz + 0.20)
        err_s = f'{self.current_ee_err*1e3:.1f}mm' \
            if self.current_ee_err < 9999 else '–'
        obs_s = f'{self.closest_obstacle_dist:.2f}m' \
            if self.closest_obstacle_dist < 5.0 else '∞'
        info.text = (f'{self.PHASE_NAMES[self.phase]} | '
                     f'TCP={err_s} | obs={obs_s} | '
                     f'{"GRASPED" if self.gripper_closed else "open"}')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    # ═══════════════════════════════════════════════════════════════════
    # CONTROL LOOP (20 Hz)
    # ═══════════════════════════════════════════════════════════════════
    def control_loop(self):

        # ── WAIT ODOM ─────────────────────────────────────────────────
        if self.phase == self.PHASE_WAIT_ODOM:
            if not self.odom_received:
                return
            self.get_logger().info('First odom received. Rotating arm to forward CARRY_POSE.')
            self._send_arm([-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0], duration_ns=2_000_000_000)
            self.phase = self.PHASE_INIT_DELAY
            self.init_start_time = self.get_clock().now()
            return
            
        if self.phase == self.PHASE_INIT_DELAY:
            if (self.get_clock().now() - self.init_start_time).nanoseconds > 2.5e9:
                self._open_gripper()
                self.get_logger().info(
                    f'Odom at ({self.base_x:.3f},{self.base_y:.3f}) '
                    f'→ WBC_REACH')
                self.phase = self.PHASE_WBC_REACH
            return

        # Record trails
        self.base_trail.append((self.base_x, self.base_y))
        if len(self.base_trail) > 3000:
            self.base_trail.pop(0)

        # ── WBC_REACH ─────────────────────────────────────────────────
        if self.phase == self.PHASE_WBC_REACH:
            # Use measured joint state as feedback (not commanded)
            q_fb = list(self.q_measured) if any(
                abs(q) > 1e-6 for q in self.q_measured) else self.q_arm

            # Current TCP position from FK
            tcp_w = self.wbk.forward_world(
                q_fb, self.base_x, self.base_y, self.base_theta)

            # Error vector
            error = self.target_world - tcp_w
            dist  = np.linalg.norm(error)
            self.current_ee_err = dist

            # Desired TCP velocity: proportional controller with saturation
            k_p   = 1.5     # proportional gain
            v_max = 0.10    # max TCP speed (m/s)
            x_dot_des = k_p * error
            speed = np.linalg.norm(x_dot_des)
            if speed > v_max:
                x_dot_des *= v_max / speed

            # Whole-body Jacobian (using measured joint state)
            J = self.wbk.jacobian_world(
                q_fb, self.base_x, self.base_y, self.base_theta)

            # ── Phased arm activation ──
            # Only let the arm move when the base is close to the target.
            # This prevents the arm from lowering prematurely.
            base_to_target_2d = math.hypot(
                self.target_world[0] - self.base_x,
                self.target_world[1] - self.base_y)
            ARM_ACTIVATION_DIST = 0.50  # metres

            if base_to_target_2d > ARM_ACTIVATION_DIST:
                # Freeze arm: set arm velocity bounds to zero
                u_min = np.array([-0.05, -self.turn_rate] +
                                 [0.0] * self.N_ARM)
                u_max = np.array([self.drive_speed, self.turn_rate] +
                                 [0.0] * self.N_ARM)
            else:
                # Arm unlocked: full velocity bounds
                u_min = np.array([-0.05, -self.turn_rate] +
                                 [-mq for mq in MAX_QDOT])
                u_max = np.array([self.drive_speed, self.turn_rate] +
                                 [mq for mq in MAX_QDOT])

            # Visibility gradient
            vis_grad = self._visibility_gradient(q_fb)
            # Repulsive obstacle gradient
            rep_grad = self._repulsive_gradient()
            
            # Reduce visibility pull near obstacles so they don't fight swerving
            adaptive_w_vis = self.w_vis
            if self.closest_obstacle_dist < self.obstacle_margin:
                dist_ratio = self.closest_obstacle_dist / max(self.obstacle_margin, 0.01)
                adaptive_w_vis *= max(0.0, dist_ratio)
            
            # Combined gradient
            total_grad = adaptive_w_vis * vis_grad + self.w_obs * rep_grad

            # Obstacle constraints (hard barriers)
            obs_con = self._obstacle_constraints()

            # ── Solve QP ──
            u = self.qp.solve(J, x_dot_des, u_min, u_max,
                              vis_grad=total_grad,
                              obstacle_constraints=obs_con if obs_con else None)

            # ── Apply base command ──
            tw = Twist()
            tw.linear.x  = float(np.clip(u[0], -0.05, self.drive_speed))
            tw.angular.z = float(np.clip(u[1], -self.turn_rate,
                                         self.turn_rate))
            self.cmd_vel_pub.publish(tw)

            # ── Apply arm command (integrate velocities → positions) ──
            qdot = u[2:]
            new_q = []
            for i in range(self.N_ARM):
                qi = self.q_arm[i] + qdot[i] * self.dt
                qi = float(np.clip(qi, JOINT_LIMITS[i][0],
                                   JOINT_LIMITS[i][1]))
                new_q.append(qi)
            self.q_arm = new_q
            self._send_arm(new_q)

            # Track actual TCP (from TF)
            tcp_actual = self._track_ee()
            if tcp_actual is not None:
                actual_err = np.linalg.norm(tcp_actual - self.target_world)
                self.current_ee_err = actual_err
            else:
                actual_err = dist

            self.get_logger().info(
                f'WBC: err={actual_err*1e3:.1f}mm | '
                f'v={u[0]:.3f} ω={u[1]:.3f} | '
                f'obs={self.closest_obstacle_dist:.2f}m',
                throttle_duration_sec=0.3)

            # ── Check grasp condition ──
            if actual_err < self.grasp_precision:
                self.phase = self.PHASE_GRASP
                self.cmd_vel_pub.publish(Twist())  # stop base
                self.get_logger().info(
                    f'✓ TCP within {self.grasp_precision*1e3:.0f}mm '
                    f'→ GRASP')

            self._publish_markers()
            return

        # ── GRASP ─────────────────────────────────────────────────────
        if self.phase == self.PHASE_GRASP:
            if not self.grip_sent:
                self._close_gripper()
                self.grip_sent      = True
                self.gripper_closed = True
                self.get_logger().info('Gripper CLOSE sent → RETRACT')
                self.retract_start = self.get_clock().now()
                self.phase = self.PHASE_RETRACT
            self.cmd_vel_pub.publish(Twist())
            self._track_ee()
            self._publish_markers()
            return

        # ── RETRACT ───────────────────────────────────────────────────
        if self.phase == self.PHASE_RETRACT:
            elapsed = (self.get_clock().now()
                       - self.retract_start).nanoseconds / 1e9
            if elapsed < 0.1:
                self._send_arm(CARRY_POSE, duration_ns=2_000_000_000)
            self.cmd_vel_pub.publish(Twist())
            if elapsed > 2.5:
                self.phase = self.PHASE_DONE
                self.get_logger().info('→ DONE')
            self._track_ee()
            self._publish_markers()
            return

        # ── DONE ──────────────────────────────────────────────────────
        if self.phase == self.PHASE_DONE:
            self.cmd_vel_pub.publish(Twist())
            self.get_logger().info(
                'Reactive WBC complete!', throttle_duration_sec=5.0)
            self._track_ee()
            self._publish_markers()
            return


# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Reactive Whole-Body Controller — Limo MyCobot.')
    parser.add_argument('--target-x', type=float, default=1.0)
    parser.add_argument('--target-y', type=float, default=0.0)
    parser.add_argument('--target-z', type=float, default=0.3)
    parser.add_argument('--drive-speed', type=float, default=0.15,
                        help='Max base forward speed (m/s)')
    parser.add_argument('--turn-rate', type=float, default=1.0,
                        help='Max base turn rate (rad/s)')
    parser.add_argument('--grasp-precision', type=float, default=0.012,
                        help='TCP error to trigger gripper close (m)')
    parser.add_argument('--tcp-z-offset', type=float, default=0.082,
                        help='TCP offset from flange (m)')
    parser.add_argument('--w-track', type=float, default=50.0,
                        help='Tracking task weight')
    parser.add_argument('--w-vis', type=float, default=5.0,
                        help='Visibility weight')
    parser.add_argument('--w-reg', type=float, default=0.5,
                        help='Regularisation weight')
    parser.add_argument('--w-obs',         type=float, default=10.0,
                        help='obstacle avoidance weight (default 10.0)')
    parser.add_argument('--obstacle-margin', type=float, default=0.30,
                        help='Obstacle avoidance activation distance (m)')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = ReactiveWBC(
        target_world    = (args.target_x, args.target_y, args.target_z),
        drive_speed     = args.drive_speed,
        turn_rate       = args.turn_rate,
        grasp_precision = args.grasp_precision,
        tcp_z_offset    = args.tcp_z_offset,
        w_track         = args.w_track,
        w_vis           = args.w_vis,
        w_obs           = args.w_obs,
        w_reg           = args.w_reg,
        obstacle_margin = args.obstacle_margin,
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        # Stop base
        try:
            tw = Twist()
            node.cmd_vel_pub.publish(tw)
        except: pass

        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
