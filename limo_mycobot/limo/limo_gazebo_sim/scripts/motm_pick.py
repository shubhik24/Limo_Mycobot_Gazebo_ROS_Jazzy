#!/usr/bin/env python3
"""
Manipulation On-The-Move  —  Lateral-Pass Pick-and-Place Controller.

CORE CONCEPT (from Burgess-Limerick et al.):
  The robot does NOT drive toward the object.  Instead, it drives a
  LATERAL PATH so that the pick/place points are BESIDE the robot —
  not in front.  The arm reaches SIDEWAYS while the base keeps moving.

  Path geometry (bird's-eye view):
                  ← pick point (P) →
       [WP_before] ——————————— [WP_after]
      (approach)    base drives →→→   (exit)

  The base drives from WP_before (behind+offset from P) through and past
  WP_after (ahead+offset), while the arm reaches laterally to P.

  The standoff (lateral distance from the driving line to the target)
  is set so that the arm can comfortably reach without extreme
  joint configurations.

Usage:
    ros2 run limo_gazebo_sim motm_pick.py \\
        --pick-x 1.0 --pick-y 0.0 --pick-z 0.3 \\
        --place-x 2.5 --place-y 0.0 --place-z 0.3

    Optional:
        --lateral-offset  <m>   distance from driving line to target (default 0.22)
        --drive-speed     <m/s> base speed along the path (default 0.10)
        --pick-precision  <m>   TCP threshold for grasp/place (default 0.012)
        --tcp-z-offset    <m>   TCP offset from flange (default 0.082)
        --wp-ahead        <m>   waypoint ahead of pick target (default 0.30)
        --wp-behind       <m>   waypoint behind pick target (default 0.30)
"""

import argparse, math
import numpy as np
import PyKDL

import rclpy, rclpy.executors, rclpy.parameter
from rclpy.node import Node

from geometry_msgs.msg import Twist, Point, TransformStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
from builtin_interfaces.msg import Duration
from nav_msgs.msg import Odometry
import tf2_ros


# ═══════════════════════════════════════════════════════════════════════
# Kinematic constants
# ═══════════════════════════════════════════════════════════════════════
JOINT_LIMITS = [
    (-2.88,  2.88),  # j1
    (-2.36,  2.36),  # j2
    (-2.53,  2.53),  # j3
    (-2.88,  2.88),  # j4
    (-2.88,  2.88),  # j5
    (-3.05,  3.05),  # j6
]

MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',  'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2', 'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller', 1.0),
]

# Carry pose: arm compact, tucked forward along robot +X
# With the 90° arm mount, j1 = -π/2 aligns the arm forward (robot +X)
CARRY_POSE = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]

# Candidate j1 seeds for lateral reach.
# With the 90° arm mount: j1=0 → arm points to robot's LEFT (+Y),
#                          j1=-π → arm points to robot's RIGHT (-Y).
# Left-side reach (+Y of robot) → j1 ≈ 0
LATERAL_SEEDS_LEFT = [
    [ 0.0,   0.30, -0.50,  0.0, -0.50, 0.0],
    [ 0.0,  -0.50,  0.80,  0.0,  0.30, 0.0],
    [ 0.0,   0.80, -1.20,  0.0, -0.30, 0.0],
    [-0.37,  0.30, -0.50,  0.0, -0.50, 0.0],
    [ 0.43,  0.30, -0.50,  0.0, -0.50, 0.0],
]
# Right-side reach (-Y of robot) → j1 ≈ -π (within ±2.88 limit)
LATERAL_SEEDS_RIGHT = [
    [-2.88,  0.30, -0.50,  0.0, -0.50, 0.0],
    [-2.88, -0.50,  0.80,  0.0,  0.30, 0.0],
    [-2.88,  0.80, -1.20,  0.0, -0.30, 0.0],
    [-2.50,  0.30, -0.50,  0.0, -0.50, 0.0],
    [-2.50, -0.50,  0.80,  0.0,  0.30, 0.0],
]

# ═══════════════════════════════════════════════════════════════════════
# KDL chain with TCP segment
# ═══════════════════════════════════════════════════════════════════════
def build_mycobot_chain(tcp_z_offset: float = 0.082) -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
    # 0. base_footprint to joint1
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 1.57079633), PyKDL.Vector(0, 0, 0.15))))
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(0, 0, 0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 1.5708, -1.5708), PyKDL.Vector(0, 0, 0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(-0.1104, 0, 0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, -1.5708), PyKDL.Vector(-0.096, 0, 0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(1.5708, -1.5708, 0), PyKDL.Vector(0, -0.07318, 0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(-1.5708, 0, 0), PyKDL.Vector(0, 0.0456, 0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("tcp", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(PyKDL.Rotation.Identity(),
                    PyKDL.Vector(0, 0, tcp_z_offset))))
    return chain


# ═══════════════════════════════════════════════════════════════════════
# Position-only DLS IK with manipulability maximisation
# ═══════════════════════════════════════════════════════════════════════
class ManipIK:
    def __init__(self, chain, damping=0.01, max_iter=500, eps=1e-3):
        self.chain      = chain
        self.n          = chain.getNrOfJoints()
        self.fk         = PyKDL.ChainFkSolverPos_recursive(chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(chain)
        self.damping    = damping
        self.max_iter   = max_iter
        self.eps        = eps

    def _clamp(self, q):
        return [float(np.clip(q[i], JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
                for i in range(self.n)]

    def _qa(self, q):
        qa = PyKDL.JntArray(self.n)
        for i in range(self.n): qa[i] = float(q[i])
        return qa

    def forward_xyz(self, q):
        f = PyKDL.Frame()
        self.fk.JntToCart(self._qa(q), f)
        return f.p.x(), f.p.y(), f.p.z()

    def jacobian(self, q):
        jac = PyKDL.Jacobian(self.n)
        self.jac_solver.JntToJac(self._qa(q), jac)
        J = np.zeros((3, self.n))
        for r in range(3):
            for c in range(self.n):
                J[r, c] = jac[r, c]
        return J

    def manipulability(self, q):
        J = self.jacobian(q)
        return math.sqrt(max(np.linalg.det(J @ J.T), 0.0))

    def manip_gradient(self, q, delta=1e-4):
        grad = np.zeros(self.n)
        mu0  = self.manipulability(q)
        for i in range(self.n):
            qp = list(q); qp[i] += delta
            grad[i] = (self.manipulability(qp) - mu0) / delta
        return grad

    def solve(self, target, q_seed, k_null=0.1):
        """Position-only DLS IK with null-space manipulability maximisation."""
        q    = self._qa(q_seed)
        lam2 = self.damping ** 2
        for _ in range(self.max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            e   = np.array([target[0]-f.p.x(), target[1]-f.p.y(), target[2]-f.p.z()])
            err = np.linalg.norm(e)
            if err < self.eps:
                ql    = [q[i] for i in range(self.n)]
                J     = self.jacobian(ql)
                Jpinv = J.T @ np.linalg.inv(J @ J.T + lam2*np.eye(3))
                N     = np.eye(self.n) - Jpinv @ J
                dqn   = k_null * N @ self.manip_gradient(ql)
                for i in range(self.n):
                    q[i] = float(np.clip(q[i]+dqn[i],
                                          JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
                return self._clamp([q[i] for i in range(self.n)]), err

            jac = PyKDL.Jacobian(self.n)
            self.jac_solver.JntToJac(q, jac)
            J = np.zeros((3, self.n))
            for r in range(3):
                for c in range(self.n): J[r, c] = jac[r, c]
            Jpinv  = J.T @ np.linalg.solve(J @ J.T + lam2*np.eye(3), np.eye(3))
            ql     = [q[i] for i in range(self.n)]
            N      = np.eye(self.n) - Jpinv @ J
            dq     = Jpinv @ e + k_null * N @ self.manip_gradient(ql)
            md     = np.max(np.abs(dq))
            if md > 0.15: dq *= 0.15 / md
            for i in range(self.n):
                q[i] = float(np.clip(q[i]+dq[i],
                                      JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))

        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        e_f = np.linalg.norm([target[0]-f.p.x(), target[1]-f.p.y(), target[2]-f.p.z()])
        return (self._clamp([q[i] for i in range(self.n)]) if e_f < 0.015 else None), e_f

    def solve_multi_seed(self, target, seeds, k_null=0.1):
        """Try multiple seeds and return the best solution."""
        best_sol, best_err = None, float('inf')
        for seed in seeds:
            sol, err = self.solve(target, seed, k_null=k_null)
            if sol is not None and err < best_err:
                best_sol, best_err = sol, err
                if best_err < self.eps:
                    break
        return best_sol, best_err


# ═══════════════════════════════════════════════════════════════════════
# Lateral-pass waypoint planner
# ═══════════════════════════════════════════════════════════════════════
def compute_lateral_waypoints(target_x, target_y,
                               lateral_offset, wp_behind, wp_ahead,
                               travel_dir_x, travel_dir_y,
                               side: int = 1):
    """
    Compute the driving lane waypoints for a lateral-pass pick/place.

    Args:
        target_x/y      : world-frame pick/place point
        lateral_offset  : perpendicular distance from target to lane
        wp_behind/ahead : metres before and after the abeam point
        travel_dir_x/y  : normalised direction from pick to place
        side            : +1 = lane on the LEFT of travel, -1 = RIGHT
    """
    d = math.hypot(travel_dir_x, travel_dir_y)
    if d < 1e-6: travel_dir_x, travel_dir_y = 1.0, 0.0
    else: travel_dir_x /= d; travel_dir_y /= d

    # Left-perpendicular = rotate travel dir by +90°
    perp_x = -travel_dir_y * side
    perp_y =  travel_dir_x * side

    # Lane point is offset from target by lateral_offset in the perp direction
    lane_x = target_x - perp_x * lateral_offset
    lane_y = target_y - perp_y * lateral_offset

    wp_before = (lane_x - travel_dir_x * wp_behind,
                 lane_y - travel_dir_y * wp_behind)
    wp_after  = (lane_x + travel_dir_x * wp_ahead,
                 lane_y + travel_dir_y * wp_ahead)

    heading = math.atan2(travel_dir_y, travel_dir_x)
    return wp_before, wp_after, (lane_x, lane_y), heading


# ═══════════════════════════════════════════════════════════════════════
# Main Node
# ═══════════════════════════════════════════════════════════════════════
class MotmPick(Node):

    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_JOINTS = 6
    BASE_TO_JOINT1_Z = 0.15

    # ── State machine ──────────────────────────────────────────────────
    # APPROACH_PICK   : drive to WP_before_pick on the lane
    # PICK_ON_MOVE    : drive along lane past pick point; arm reaches sideways
    # RETRACT_PICK    : arm retracts while driving to WP_before_place
    # APPROACH_PLACE  : drive to WP_before_place on the lane
    # PLACE_ON_MOVE   : drive along lane past place point; arm reaches sideways
    # RETRACT_PLACE   : arm returns home; base stops
    # DONE

    PHASE_WAIT_ODOM     = 0
    PHASE_INIT_DELAY    = 8
    PHASE_APPROACH_PICK = 1
    PHASE_PICK_ON_MOVE  = 2
    PHASE_RETRACT_PICK  = 3
    PHASE_APPROACH_PLACE= 4
    PHASE_PLACE_ON_MOVE = 5
    PHASE_RETRACT_PLACE = 6
    PHASE_DONE          = 7

    PHASE_NAMES = [
        'WAIT', 'APPROACH→PICK', 'PICK_OTM',
        'RETRACT', 'APPROACH→PLACE', 'PLACE_OTM',
        'RETRACT', 'DONE',
    ]

    def __init__(self, pick_world, place_world,
                 lateral_offset=0.20, wp_behind=0.40, wp_ahead=0.55,
                 drive_speed=0.07, pick_precision=0.0145,
                 tcp_z_offset=0.115):
        super().__init__('motm_pick',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time',
                                 rclpy.Parameter.Type.BOOL, True),
                         ])

        self.pick_world     = pick_world
        self.place_world    = place_world
        self.lateral_offset = lateral_offset
        self.wp_behind      = wp_behind
        self.wp_ahead       = wp_ahead
        self.drive_speed    = drive_speed
        self.pick_precision = pick_precision
        self.tcp_z_offset   = tcp_z_offset

        self.get_logger().info(
            f'MotM lateral-pass | pick=({pick_world[0]:.2f},{pick_world[1]:.2f},'
            f'{pick_world[2]:.2f}) | place=({place_world[0]:.2f},'
            f'{place_world[1]:.2f},{place_world[2]:.2f}) | '
            f'offset={lateral_offset:.2f}m | speed={drive_speed}m/s')

        self.ik = ManipIK(build_mycobot_chain(tcp_z_offset))

        # State
        self.phase          = self.PHASE_WAIT_ODOM
        self.odom_received  = False
        self.base_x = self.base_y = self.base_theta = 0.0
        self.last_sol       = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.ee_trail_world = []
        self.base_trail     = []
        self.current_ee_err = float('inf')
        self.last_measured_q= [0.0] * self.N_JOINTS
        self.gripper_closed = False
        self.grip_sent      = False
        self.retract_start  = None
        self.object_grasped = False

        # Lane waypoints + pre-solved reach seeds (computed after first odom)
        self.pick_wp_before  = None
        self.pick_wp_after   = None
        self.pick_lane_pt    = None
        self.pick_heading    = None
        self.pick_reach_seed = [0.0] * self.N_JOINTS   # pre-solved lateral seed
        self.place_wp_before = None
        self.place_wp_after  = None
        self.place_lane_pt   = None
        self.place_heading   = None
        self.place_reach_seed= [0.0] * self.N_JOINTS
        # Abeam hover state
        self.abeam_hover_start = None   # time when base entered abeam window

        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub     = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub    = self.create_publisher(
            JointTrajectory,
            '/mycobot_gripper_controller/joint_trajectory', 10)
        self.marker_pub  = self.create_publisher(
            MarkerArray, '/motm_markers', 10)
        self.mimic_js_pub = self.create_publisher(
            JointState, '/joint_states_mimic_fix', 10)

        # TF
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer      = tf2_ros.Buffer()
        self.tf_listener    = tf2_ros.TransformListener(self.tf_buffer, self)

        # Subscribers
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 10)

        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz

    # ── Helpers ────────────────────────────────────────────────────────
    def _base_to_world(self, lx, ly, lz):
        c, s = math.cos(self.base_theta), math.sin(self.base_theta)
        return (self.base_x + c*lx - s*ly,
                self.base_y + s*lx + c*ly, lz)

    def _world_to_base(self, wx, wy, wz):
        dx, dy = wx - self.base_x, wy - self.base_y
        c, s   = math.cos(-self.base_theta), math.sin(-self.base_theta)
        return c*dx - s*dy, s*dx + c*dy, wz

    @staticmethod
    def _wrap(a):
        while a >  math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a

    def _dist_to(self, wx, wy):
        return math.hypot(wx - self.base_x, wy - self.base_y)

    # ── Callbacks ─────────────────────────────────────────────────────
    def _odom_cb(self, msg: Odometry):
        self.odom_received = True
        self.base_x = msg.pose.pose.position.x
        self.base_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny = 2*(q.w*q.z + q.x*q.y)
        cosy = 1 - 2*(q.y*q.y + q.z*q.z)
        self.base_theta = math.atan2(siny, cosy)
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
            # Current arm positions
            current_q = []
            for name in self.JOINT_NAMES:
                idx = msg.name.index(name)
                current_q.append(msg.position[idx])
            self.last_measured_q = current_q

            # Gripper mimic logic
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

    # ── Gripper ───────────────────────────────────────────────────────
    def _send_gripper(self, pos, dur=1.5):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_controller']
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        pt.time_from_start = Duration(sec=int(dur),
                                      nanosec=int((dur % 1) * 1e9))
        traj.points.append(pt)
        self.grip_pub.publish(traj)

    def _open_gripper(self):  self._send_gripper(0.15)
    def _close_gripper(self): self._send_gripper(-0.7)

    # ── Arm ───────────────────────────────────────────────────────────
    def _send_arm(self, positions, duration_ns=80_000_000):
        traj = JointTrajectory()
        traj.joint_names = self.JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = positions
        pt.time_from_start = Duration(sec=0, nanosec=duration_ns)
        traj.points.append(pt)
        self.arm_pub.publish(traj)

    # ── TCP tracking ──────────────────────────────────────────────────
    def _track_ee(self):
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
            tx_l = 2*(qx*qz + qw*qy) * self.tcp_z_offset
            ty_l = 2*(qy*qz - qw*qx) * self.tcp_z_offset
            tz_l = (1 - 2*(qx*qx + qy*qy)) * self.tcp_z_offset
            wx, wy, wz = self._base_to_world(lx+tx_l, ly+ty_l, lz+tz_l)
            self.ee_trail_world.append((wx, wy, wz))
            if len(self.ee_trail_world) > 3000:
                self.ee_trail_world.pop(0)
            return wx, wy, wz
        except Exception:
            return None, None, None

    def _ee_error_to(self, tgt):
        r = self._track_ee()
        if r[0] is None:
            return float('inf')
        return math.sqrt((r[0]-tgt[0])**2 + (r[1]-tgt[1])**2 + (r[2]-tgt[2])**2)

    # ── Reactive IK — tries lateral seeds when default seed diverges ──
    def _reactive_reach(self, target_world, reach_seed=None):
        """IK toward target_world every tick using the live base pose.
        Uses last_sol as first seed; falls back to lateral seeds if IK error > 3cm."""
        lx, ly, lz = self._world_to_base(
            target_world[0], target_world[1], target_world[2])
        ik_target = (lx, ly, lz)

        # Determine which side the target is on (local-frame Y)
        # positive ly → target is to the LEFT (+Y) of the robot
        if ly >= 0:
            fallback_seeds = LATERAL_SEEDS_LEFT
        else:
            fallback_seeds = LATERAL_SEEDS_RIGHT

        # First try last_sol (warm start)
        sol, err = self.ik.solve(ik_target, self.last_sol, k_null=0.1)

        # If warm-start diverges and we have a better seed, try that
        if (sol is None or err > 0.030) and reach_seed is not None:
            sol2, err2 = self.ik.solve(ik_target, reach_seed, k_null=0.1)
            if err2 < err:
                sol, err = sol2, err2

        # If still poor, try all lateral seeds
        if sol is None or err > 0.025:
            seeds = ([reach_seed] if reach_seed is not None else []) + fallback_seeds
            sol2, err2 = self.ik.solve_multi_seed(ik_target, seeds, k_null=0.1)
            if err2 < err:
                sol, err = sol2, err2

        if sol is not None:
            self.last_sol = sol
            self._send_arm(sol)
        return err, sol

    # ── Lane-track driving (constant heading along lane) ──────────────
    def _drive_lane(self, wp_target, lane_heading, near_m=0.08):
        """Drive the base toward wp_target, then align to lane_heading.

        Strategy:
          - Far (dist > ALIGN_START): steer purely at the waypoint.
          - Close (dist <= ALIGN_START): cosine-ease from wp-heading to
            lane_heading. No jump, guaranteed to hit the waypoint first.
        Returns distance to wp_target."""
        dist = self._dist_to(wp_target[0], wp_target[1])
        if dist < near_m:
            return dist

        hd_to_wp = math.atan2(wp_target[1] - self.base_y,
                               wp_target[0] - self.base_x)

        ALIGN_START = 0.25   # metres: start blending to lane_heading here
        if dist > ALIGN_START:
            # Pure waypoint steering: always hits the target
            hd_target = hd_to_wp
        else:
            # Cosine blend from hd_to_wp (far) to lane_heading (closed)
            t = dist / ALIGN_START             # 1 = at ALIGN_START, 0 = at wp
            ease = 0.5 * (1.0 - math.cos(math.pi * t))  # 0→1 smooth
            delta = self._wrap(hd_to_wp - lane_heading)
            hd_target = lane_heading + ease * delta

        herr = self._wrap(hd_target - self.base_theta)
        tw = Twist()
        tw.linear.x  = min(self.drive_speed, 0.8 * dist)
        tw.angular.z = max(min(2.5 * herr, 1.2), -1.2)
        self.cmd_vel_pub.publish(tw)
        return dist

    def _cruise_lane_at(self, lane_heading, speed):
        """Drive along lane_heading at a specific speed (m/s)."""
        herr = self._wrap(lane_heading - self.base_theta)
        tw = Twist()
        tw.linear.x  = max(speed, 0.0)
        tw.angular.z = max(min(2.5 * herr, 1.2), -1.2)
        self.cmd_vel_pub.publish(tw)

    def _cruise_lane(self, lane_heading):
        """Keep driving forward at full speed along lane_heading."""
        herr = self._wrap(lane_heading - self.base_theta)
        tw = Twist()
        tw.linear.x  = self.drive_speed
        tw.angular.z = max(min(2.5 * herr, 1.2), -1.2)
        self.cmd_vel_pub.publish(tw)

    def _stop(self):
        self.cmd_vel_pub.publish(Twist())

    # ── Plan lateral waypoints (call once after odom ready) ───────────
    def _plan_lanes(self):
        px, py, _ = self.pick_world
        plx, ply, _ = self.place_world

        # Travel direction = pick → place
        dx, dy = plx - px, ply - py
        d = math.hypot(dx, dy)
        if d < 0.01:
            dx, dy = 1.0, 0.0
        else:
            dx /= d; dy /= d

        # Choose the lane side (+1 = left of travel, -1 = right) that places
        # wp_before closest to the robot's current starting position.
        # The arm can reach both sides: j1≈0 for left, j1≈-π for right.
        def _wpb_dist(side):
            wpb, _, _, _ = compute_lateral_waypoints(
                px, py, self.lateral_offset, self.wp_behind, self.wp_ahead, dx, dy, side)
            return math.hypot(wpb[0] - self.base_x, wpb[1] - self.base_y)

        side = 1 if _wpb_dist(1) <= _wpb_dist(-1) else -1
        self.get_logger().info(f'Lane side: {"LEFT" if side==1 else "RIGHT"} '
                               f'(robot at {self.base_x:.2f},{self.base_y:.2f})')

        (self.pick_wp_before, self.pick_wp_after,
         self.pick_lane_pt,   self.pick_heading) = compute_lateral_waypoints(
            px, py, self.lateral_offset, self.wp_behind, self.wp_ahead, dx, dy, side)

        (self.place_wp_before, self.place_wp_after,
         self.place_lane_pt,   self.place_heading) = compute_lateral_waypoints(
            plx, ply, self.lateral_offset, self.wp_behind, self.wp_ahead, dx, dy, side)

        # ── Pre-solve a good lateral IK seed for pick & place ──────────
        # Simulate the base standing at the lane abeam point and solve IK.
        # This gives us a warm-start that avoids the forward-pointing local minimum.
        def preseed(lane_pt, lane_heading, target_world):
            # Temporarily simulate base at the lane point facing lane_heading
            fake_bx, fake_by, fake_bth = lane_pt[0], lane_pt[1], lane_heading
            # Target in that fake base frame
            dx2 = target_world[0] - fake_bx
            dy2 = target_world[1] - fake_by
            c, s = math.cos(-fake_bth), math.sin(-fake_bth)
            tlx = c*dx2 - s*dy2
            tly = s*dx2 + c*dy2
            tlz = target_world[2]
            ik_tgt = (tlx, tly, tlz)
            # Determine side and pick seeds
            seeds = LATERAL_SEEDS_LEFT if tly >= 0 else LATERAL_SEEDS_RIGHT
            sol, err = self.ik.solve_multi_seed(ik_tgt, seeds, k_null=0.1)
            if sol is not None:
                self.get_logger().info(
                    f'Pre-solved IK seed | err={err*1e3:.1f}mm | j1={math.degrees(sol[0]):.1f}°')
                return sol
            else:
                self.get_logger().warn(f'Pre-solve failed (err={err*1e3:.1f}mm) — using default seed')
                return [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.pick_reach_seed  = preseed(self.pick_lane_pt,  self.pick_heading,  self.pick_world)
        self.place_reach_seed = preseed(self.place_lane_pt, self.place_heading, self.place_world)

        self.get_logger().info(
            f'Lanes planned. Pick lane: {self.pick_wp_before} → {self.pick_wp_after} '
            f'(heading {math.degrees(self.pick_heading):.1f}°) '
            f'lateral offset = {self.lateral_offset:.2f}m')

    # ── RViz markers ──────────────────────────────────────────────────
    def _publish_markers(self):
        ma  = MarkerArray()
        now = self.get_clock().now().to_msg()

        def mk(ns, mid, mtype):
            m = Marker()
            m.header = Header(stamp=now, frame_id='odom')
            m.ns = ns; m.id = mid
            m.type = mtype; m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            return m

        def sphere(ns, mid, x, y, z, r, g, b, a, s=0.04):
            sp = mk(ns, mid, Marker.SPHERE)
            sp.scale.x = sp.scale.y = sp.scale.z = s
            sp.color = ColorRGBA(r=r, g=g, b=b, a=a)
            sp.pose.position = Point(x=x, y=y, z=z)
            return sp

        px, py, pz   = self.pick_world
        plx, ply, plz = self.place_world

        # Pick sphere (green) and Place sphere (blue)
        ma.markers.append(sphere('pick',  0, px, py, pz, 0.0,1.0,0.2,1.0))
        ma.markers.append(sphere('place', 0, plx,ply,plz,0.2,0.4,1.0,1.0))

        # Precision rings
        for ns, tx, ty, tz, clr in [
            ('pick_ring', px, py, pz, ColorRGBA(r=1.0,g=0.9,b=0.0,a=0.6)),
            ('place_ring', plx, ply, plz, ColorRGBA(r=0.3,g=0.6,b=1.0,a=0.6)),
        ]:
            ring = mk(ns, 0, Marker.CYLINDER)
            ring.scale.x = ring.scale.y = self.pick_precision * 2
            ring.scale.z = 0.001
            ring.color = clr
            ring.pose.position = Point(x=tx, y=ty, z=tz)
            ma.markers.append(ring)

        # Lane waypoints (small cubes)
        if self.pick_wp_before is not None:
            for i, (wx, wy) in enumerate([
                self.pick_wp_before, self.pick_wp_after,
                self.place_wp_before, self.place_wp_after
            ]):
                clr = (0.0,1.0,0.5,0.8) if i < 2 else (0.2,0.4,1.0,0.8)
                wp = mk('waypoints', i, Marker.CUBE)
                wp.scale.x = wp.scale.y = wp.scale.z = 0.06
                wp.color = ColorRGBA(r=clr[0],g=clr[1],b=clr[2],a=clr[3])
                wp.pose.position = Point(x=wx, y=wy, z=0.03)
                ma.markers.append(wp)

            # Lane lines
            for ns, pts, clr in [
                ('pick_lane', [self.pick_wp_before, self.pick_wp_after],
                 ColorRGBA(r=0.0,g=1.0,b=0.4,a=0.7)),
                ('place_lane', [self.place_wp_before, self.place_wp_after],
                 ColorRGBA(r=0.2,g=0.4,b=1.0,a=0.7)),
            ]:
                ln = mk(ns, 0, Marker.LINE_STRIP)
                ln.scale.x = 0.02
                ln.color = clr
                for wx, wy in pts:
                    ln.points.append(Point(x=wx, y=wy, z=0.01))
                ma.markers.append(ln)

            # "Reach" line from lane to pick/place points
            for ns, lpt, tpt in [
                ('pick_reach',  self.pick_lane_pt,  (px, py)),
                ('place_reach', self.place_lane_pt, (plx, ply)),
            ]:
                rl = mk(ns, 0, Marker.LINE_LIST)
                rl.scale.x = 0.012
                rl.color = ColorRGBA(r=1.0,g=1.0,b=0.0,a=0.8)
                rl.points.append(Point(x=lpt[0],y=lpt[1],z=0.05))
                rl.points.append(Point(x=tpt[0],y=tpt[1],z=0.05))
                ma.markers.append(rl)

        # Base trail
        if len(self.base_trail) > 1:
            bt = mk('base_trail', 0, Marker.LINE_STRIP)
            bt.scale.x = 0.006
            bt.color = ColorRGBA(r=0.3,g=0.5,b=1.0,a=0.8)
            for bx, by in self.base_trail:
                bt.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(bt)

        # EE trail
        if len(self.ee_trail_world) > 1:
            et = mk('ee_trail', 0, Marker.LINE_STRIP)
            et.scale.x = 0.004
            et.color = ColorRGBA(r=0.3,g=1.0,b=0.0,a=0.9)
            for ex, ey, ez in self.ee_trail_world:
                et.points.append(Point(x=ex, y=ey, z=ez))
            ma.markers.append(et)

        # TCP dot
        if self.ee_trail_world:
            ex, ey, ez = self.ee_trail_world[-1]
            ee = mk('tcp', 0, Marker.SPHERE)
            ee.scale.x = ee.scale.y = ee.scale.z = 0.018
            ee.color = (ColorRGBA(r=0.0,g=1.0,b=1.0,a=1.0)
                        if self.gripper_closed
                        else ColorRGBA(r=1.0,g=1.0,b=0.0,a=1.0))
            ee.pose.position = Point(x=ex, y=ey, z=ez)
            ma.markers.append(ee)

        # Velocity arrow
        va = mk('vel_arrow', 0, Marker.ARROW)
        va.scale.x = 0.008; va.scale.y = 0.018; va.scale.z = 0.018
        va.color = ColorRGBA(r=1.0,g=0.5,b=0.0,a=0.9)
        va.points.append(Point(x=self.base_x, y=self.base_y, z=0.05))
        va.points.append(Point(
            x=self.base_x + 0.18*math.cos(self.base_theta),
            y=self.base_y + 0.18*math.sin(self.base_theta),
            z=0.05))
        ma.markers.append(va)

        # Info text
        info = mk('info', 0, Marker.TEXT_VIEW_FACING)
        info.scale.z = 0.04
        info.color = ColorRGBA(r=1.0,g=1.0,b=1.0,a=1.0)
        info.pose.position = Point(x=px, y=py, z=pz+0.20)
        err_s = f'{self.current_ee_err*1e3:.1f}mm' \
            if self.current_ee_err < 9999 else '–'
        info.text = (f'{self.PHASE_NAMES[self.phase]} | '
                     f'TCP={err_s} | '
                     f'{"GRASPED" if self.object_grasped else "open"}')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    # ═══════════════════════════════════════════════════════════════════
    # CONTROL LOOP  (20 Hz)
    # ═══════════════════════════════════════════════════════════════════
    def control_loop(self):

        # ── WAIT ODOM ─────────────────────────────────────────────────
        if self.phase == self.PHASE_WAIT_ODOM:
            if not self.odom_received:
                return
            self.get_logger().info('First odom received. Rotating arm to forward CARRY_POSE.')
            self._send_arm(CARRY_POSE, duration_ns=2_000_000_000)
            self.phase = self.PHASE_INIT_DELAY
            self.init_start_time = self.get_clock().now()
            return
            
        if self.phase == self.PHASE_INIT_DELAY:
            if (self.get_clock().now() - self.init_start_time).nanoseconds > 2.5e9:
                self._plan_lanes()
                self._open_gripper()
                self.get_logger().info(
                    f'Odom at ({self.base_x:.3f},{self.base_y:.3f}) '
                    f'→ APPROACH_PICK')
                self.phase = self.PHASE_APPROACH_PICK
            return

        # Record base trail
        self.base_trail.append((self.base_x, self.base_y))
        if len(self.base_trail) > 3000:
            self.base_trail.pop(0)

        # ── APPROACH PICK ──────────────────────────────────────────────
        if self.phase == self.PHASE_APPROACH_PICK:
            dist = self._drive_lane(self.pick_wp_before, self.pick_heading)

            # Pre-extend arm sideways using the pre-solved seed
            if dist < 1.00:
                self._reactive_reach(self.pick_world,
                                     reach_seed=self.pick_reach_seed)

            if dist < 0.08:
                # Use current arm pose as warm start going into PICK_ON_MOVE
                self.last_sol = list(self.last_measured_q)
                self.abeam_hover_start = None
                self.get_logger().info('→ PICK_ON_MOVE')
                self.phase = self.PHASE_PICK_ON_MOVE
                self.grip_sent = False

            self._track_ee(); self._publish_markers()
            return

        # ── PICK ON THE MOVE ──────────────────────────────────────────
        # Base cruises along the lane at pick_heading.
        # Arm reactively tracks pick_world every tick.
        # Gripper closes when TCP is within precision.
        # Transition once past WP_after_pick.
        if self.phase == self.PHASE_PICK_ON_MOVE:
            lx, ly = self.pick_lane_pt
            hx = math.cos(self.pick_heading)
            hy = math.sin(self.pick_heading)
            progress = (self.base_x - lx)*hx + (self.base_y - ly)*hy

            dist_after = self._dist_to(self.pick_wp_after[0],
                                       self.pick_wp_after[1])

            # ── Smooth speed ramp: slowest at abeam, never zero ───────
            RAMP_DIST = 0.25      # full speed beyond this distance from abeam
            MIN_SPEED = 0.015     # minimum crawl speed at abeam point
            ramp_factor = min(1.0, abs(progress) / RAMP_DIST)
            # Use cosine easing: slow ramp in/out
            ramp_factor = 0.5 * (1.0 - math.cos(math.pi * ramp_factor))
            speed = MIN_SPEED + (self.drive_speed - MIN_SPEED) * ramp_factor

            if dist_after > 0.06:
                self._cruise_lane_at(self.pick_heading, speed)
            else:
                self._stop()

            # Reactive reach with pre-solved lateral seed
            ik_err, _ = self._reactive_reach(self.pick_world,
                                              reach_seed=self.pick_reach_seed)
            ee_err    = self._ee_error_to(self.pick_world)
            self.current_ee_err = ee_err

            self.get_logger().info(
                f'PICK_OTM: IK={ik_err*1e3:.1f}mm '
                f'TCP={ee_err*1e3:.1f}mm '
                f'spd={speed*100:.0f}cm/s '
                f'progress={progress*1e3:.0f}mm',
                throttle_duration_sec=0.3)

            if ee_err < self.pick_precision and not self.grip_sent:
                self._close_gripper()
                self.grip_sent      = True
                self.gripper_closed = True
                self.object_grasped = True
                self.get_logger().info(
                    f'✓ GRASPED on-the-move! TCP={ee_err*1e3:.1f}mm '
                    f'spd={speed*100:.0f}cm/s')

            # Transition: past WP_after, or grasped and tiny bit past abeam
            if dist_after < 0.08 or (self.grip_sent and progress > 0.02):
                if not self.grip_sent:
                    self._close_gripper(); self.grip_sent = True
                    self.get_logger().warn('Missed — closing gripper anyway')
                self.phase = self.PHASE_RETRACT_PICK
                self.retract_start = self.get_clock().now()
                self.get_logger().info('→ RETRACT_PICK')

            self._publish_markers()
            return

        # ── RETRACT PICK ──────────────────────────────────────────────
        # Arm retracts to carry pose; base drives toward WP_before_place.
        if self.phase == self.PHASE_RETRACT_PICK:
            if self.retract_start is None:
                self.retract_start = self.get_clock().now()

            elapsed = (self.get_clock().now()
                       - self.retract_start).nanoseconds / 1e9

            # Send retract command once
            if elapsed < 0.1:
                self._send_arm(CARRY_POSE, duration_ns=1_500_000_000)

            # Drive toward approach for place while retracting
            self._drive_lane(self.place_wp_before, self.place_heading)

            if elapsed > 2.0:
                self.last_sol = list(CARRY_POSE)
                self.phase = self.PHASE_APPROACH_PLACE
                self.get_logger().info('→ APPROACH_PLACE')

            self._track_ee(); self._publish_markers()
            return

        # ── APPROACH PLACE ────────────────────────────────────────────
        if self.phase == self.PHASE_APPROACH_PLACE:
            dist = self._drive_lane(self.place_wp_before, self.place_heading)

            if dist < 1.00:
                self._reactive_reach(self.place_world,
                                     reach_seed=self.place_reach_seed)

            if dist < 0.08:
                self.last_sol = list(self.last_measured_q)
                self.abeam_hover_start = None
                self.get_logger().info('→ PLACE_ON_MOVE')
                self.phase = self.PHASE_PLACE_ON_MOVE
                self.grip_sent = False

            self._track_ee(); self._publish_markers()
            return

        # ── PLACE ON THE MOVE ─────────────────────────────────────────
        if self.phase == self.PHASE_PLACE_ON_MOVE:
            lx, ly = self.place_lane_pt
            hx = math.cos(self.place_heading)
            hy = math.sin(self.place_heading)
            progress = (self.base_x - lx)*hx + (self.base_y - ly)*hy
            dist_after = self._dist_to(self.place_wp_after[0],
                                       self.place_wp_after[1])

            # Smooth speed ramp (same as pick)
            RAMP_DIST = 0.25
            MIN_SPEED = 0.025
            ramp_factor = min(1.0, abs(progress) / RAMP_DIST)
            ramp_factor = 0.5 * (1.0 - math.cos(math.pi * ramp_factor))
            speed = MIN_SPEED + (self.drive_speed - MIN_SPEED) * ramp_factor

            if dist_after > 0.06:
                self._cruise_lane_at(self.place_heading, speed)
            else:
                self._stop()

            ik_err, _ = self._reactive_reach(self.place_world,
                                              reach_seed=self.place_reach_seed)
            ee_err    = self._ee_error_to(self.place_world)
            self.current_ee_err = ee_err

            self.get_logger().info(
                f'PLACE_OTM: IK={ik_err*1e3:.1f}mm '
                f'TCP={ee_err*1e3:.1f}mm '
                f'spd={speed*100:.0f}cm/s '
                f'progress={progress*1e3:.0f}mm',
                throttle_duration_sec=0.3)

            if ee_err < self.pick_precision and not self.grip_sent:
                self._open_gripper()
                self.grip_sent      = True
                self.gripper_closed = False
                self.object_grasped = False
                self.get_logger().info('✓ PLACED on-the-move!')

            if dist_after < 0.08 or (self.grip_sent and progress > 0.02):
                if not self.grip_sent:
                    self._open_gripper(); self.grip_sent = True
                    self.get_logger().warn('Missed place — opening gripper anyway')
                self.phase = self.PHASE_RETRACT_PLACE
                self.retract_start = self.get_clock().now()
                self.get_logger().info('→ RETRACT_PLACE')

            self._publish_markers()
            return

        # ── RETRACT PLACE ─────────────────────────────────────────────
        if self.phase == self.PHASE_RETRACT_PLACE:
            elapsed = (self.get_clock().now()
                       - self.retract_start).nanoseconds / 1e9
            if elapsed < 0.1:
                self._send_arm(CARRY_POSE, duration_ns=2_000_000_000)
            self._stop()
            if elapsed > 2.5:
                self.phase = self.PHASE_DONE
                self.get_logger().info('→ DONE')
            self._track_ee(); self._publish_markers()
            return

        # ── DONE ──────────────────────────────────────────────────────
        if self.phase == self.PHASE_DONE:
            self._stop()
            self.get_logger().info(
                'Pick-and-place on-the-move complete!',
                throttle_duration_sec=5.0)
            self._track_ee(); self._publish_markers()
            return


# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Manipulation On-The-Move (lateral-pass) — Limo MyCobot.')
    parser.add_argument('--pick-x',  type=float, default=1.0)
    parser.add_argument('--pick-y',  type=float, default=0.0)
    parser.add_argument('--pick-z',  type=float, default=0.3)
    parser.add_argument('--place-x', type=float, default=2.0)
    parser.add_argument('--place-y', type=float, default=0.0)
    parser.add_argument('--place-z', type=float, default=0.3)
    parser.add_argument('--lateral-offset', type=float, default=0.20,
        help='Perpendicular offset from driving lane to pick/place point (m)')
    parser.add_argument('--wp-behind', type=float, default=0.35,
        help='Waypoint distance before target along lane (m)')
    parser.add_argument('--wp-ahead',  type=float, default=0.50,
        help='Waypoint distance after target along lane (m)')
    parser.add_argument('--drive-speed', type=float, default=0.07,
        help='Base cruising speed (m/s)')
    parser.add_argument('--pick-precision', type=float, default=0.015,
        help='TCP threshold for grasp/place (m)')
    parser.add_argument('--tcp-z-offset', type=float, default=0.082,
        help='TCP offset from flange (m)')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = MotmPick(
        pick_world     = (args.pick_x,  args.pick_y,  args.pick_z),
        place_world    = (args.place_x, args.place_y, args.place_z),
        lateral_offset = args.lateral_offset,
        wp_behind      = args.wp_behind,
        wp_ahead       = args.wp_ahead,
        drive_speed    = args.drive_speed,
        pick_precision = args.pick_precision,
        tcp_z_offset   = args.tcp_z_offset,
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        try:
            node.cmd_vel_pub.publish(Twist())
            node.get_logger().info('Stopped.')
        except Exception:
            pass
    finally:
        try: node.destroy_node()
        except Exception: pass
        try: rclpy.shutdown()
        except Exception: pass


if __name__ == '__main__':
    main()
