#!/usr/bin/env python3
"""
Gripper Pick Controller for Limo + MyCobot with Parallel Gripper.

Key improvements over previous versions:
  1. IK targets the GRASP CENTER (finger tip mid-point) not the flange.
     The KDL chain is extended with a fixed TCP segment that accounts for
     the gripper geometry (flange → gripper base → finger tip midpoint).
  2. RViz asymmetry fix: explicit mimic joint state publisher ensures all
     gripper finger joints are shown correctly in RViz.
  3. Proper MyCobot 280 joint limits (no self-collision).
  4. Proven position-only DLS IK with manipulability maximisation.
  5. Full RViz visualisation (green pick target, EE trail, precision ring).

Usage:
    ros2 run limo_gazebo_sim gripper_pick.py \\
        --target-x 1.0 --target-y 0.0 --target-z 0.3

    Optional:
        --pick-precision <m>   gripper-close threshold (default 0.008 m)
        --tcp-z-offset   <m>   grasp-centre above flange (default 0.082 m)
"""

import argparse
import math
import numpy as np
import PyKDL

import rclpy
import rclpy.executors
import rclpy.parameter
from rclpy.node import Node

from geometry_msgs.msg import Twist, Point, TransformStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
from builtin_interfaces.msg import Duration
import tf2_ros
from nav_msgs.msg import Odometry


# ═════════════════════════════════════════════════════════════════════════
# Kinematic constants from URDF
# ═════════════════════════════════════════════════════════════════════════
# joint6output_to_gripper_base:  xyz="0 0 0.034"  rpy="1.579 0 0"
#   => 34mm forward from flange, then 90° rotation around X.
#   In the rotated frame (gripper_base), the finger tips are ~48mm in local Y
#   The gripper rotates when the joint rotates, so total Z from flange = 0.034m
#   + projected tip distance ≈ 0.048m → TCP offset ≈ 0.082m along flange Z.
# This is exposed as --tcp-z-offset and can be tuned experimentally.

# MyCobot 280 joint limits (rad)
JOINT_LIMITS = [
    (-2.88,  2.88),   # j1  ±165°
    (-2.36,  2.36),   # j2  ±135°
    (-2.53,  2.53),   # j3  ±145°
    (-2.88,  2.88),   # j4  ±165°
    (-2.88,  2.88),   # j5  ±165°
    (-3.05,  3.05),   # j6  ±175°
]

# Mimic joint relationships: (mimic_name, driver_name, multiplier)
MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',  'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2', 'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller', 1.0),
]


# ═════════════════════════════════════════════════════════════════════════
# KDL chain: arm joints + fixed TCP segment for grasp centre
# ═════════════════════════════════════════════════════════════════════════
def build_mycobot_chain(tcp_z_offset: float = 0.082) -> PyKDL.Chain:
    """
    Build the full arm kinematic chain from joint1 to the grasp centre.

    The TCP segment extends `tcp_z_offset` beyond joint6_flange along its
    local Z axis.  This ensures IK drives the *finger midpoint* to the
    target, not the flange.
    """
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY

    # 0. base_footprint to joint1
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 1.57079633), PyKDL.Vector(0, 0, 0.15))))

    # joint2_to_joint1
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(0, 0, 0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    # joint3_to_joint2
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 1.5708, -1.5708), PyKDL.Vector(0, 0, 0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    # joint4_to_joint3
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(-0.1104, 0, 0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    # joint5_to_joint4
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, -1.5708), PyKDL.Vector(-0.096, 0, 0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    # joint6_to_joint5
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(1.5708, -1.5708, 0), PyKDL.Vector(0, -0.07318, 0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    # joint6output_to_joint6
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(-1.5708, 0, 0), PyKDL.Vector(0, 0.0456, 0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ),
        PyKDL.Frame()))
    # Fixed TCP: flange → grasp centre
    chain.addSegment(PyKDL.Segment("tcp", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(PyKDL.Rotation.Identity(),
                    PyKDL.Vector(0, 0, tcp_z_offset))))

    return chain


# ═════════════════════════════════════════════════════════════════════════
# ManipIK (position-only DLS, proven approach)
# ═════════════════════════════════════════════════════════════════════════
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

    def forward(self, q):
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

    def solve_with_manipulability(self, target, q_seed, k_null=0.1):
        q    = self._qa(q_seed)
        lam2 = self.damping ** 2
        for _ in range(self.max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            e   = np.array([target[0]-f.p.x(), target[1]-f.p.y(), target[2]-f.p.z()])
            err = np.linalg.norm(e)
            if err < self.eps:
                ql = [q[i] for i in range(self.n)]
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
        return (self._clamp([q[i] for i in range(self.n)]) if e_f < 0.005 else None), e_f


# ═════════════════════════════════════════════════════════════════════════
# Main Node
# ═════════════════════════════════════════════════════════════════════════
class GripperPick(Node):

    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_JOINTS = 6
    # base_footprint → joint1 Z offset (URDF)
    BASE_TO_JOINT1_Z = 0.15

    PHASE_WAIT_ODOM    = 0
    PHASE_PLAN         = 1
    PHASE_ROTATE_TO    = 2
    PHASE_DRIVE        = 3
    PHASE_ROTATE_FINAL = 4
    PHASE_OPEN_GRIPPER = 5
    PHASE_REACH        = 6
    PHASE_GRIP_CLOSE   = 7
    PHASE_HOLD         = 8

    PHASE_NAMES = [
        'WAIT', 'PLAN', 'ROTATE→', 'DRIVE', 'ALIGN',
        'OPEN_GRIPPER', 'REACH', 'GRIP_CLOSE', 'HOLD',
    ]

    def __init__(self, target_world, pick_precision=0.008, tcp_z_offset=0.082):
        super().__init__('gripper_pick',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time',
                                 rclpy.Parameter.Type.BOOL, True),
                         ])

        self.target_world   = target_world
        self.pick_precision = pick_precision
        self.tcp_z_offset   = tcp_z_offset

        self.get_logger().info(
            f'Pick target: ({target_world[0]:.3f}, {target_world[1]:.3f}, '
            f'{target_world[2]:.3f}) | precision={pick_precision*1e3:.0f}mm | '
            f'TCP offset={tcp_z_offset*1e3:.0f}mm')

        # IK engine with TCP built into the chain
        self.ik = ManipIK(build_mycobot_chain(tcp_z_offset))
        home_ee = self.ik.forward([0.0] * self.N_JOINTS)
        self.get_logger().info(
            f'FK home TCP (base_footprint): x={home_ee[0]:.4f} '
            f'y={home_ee[1]:.4f} z={home_ee[2]:.4f}')

        # State
        self.phase          = self.PHASE_WAIT_ODOM
        self.odom_received  = False
        self.base_x         = 0.0
        self.base_y         = 0.0
        self.base_theta     = 0.0
        self.last_sol       = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.ee_trail_world = []
        self.base_trail     = []
        self.opt_bx         = 0.0
        self.opt_by         = 0.0
        self.opt_bth        = 0.0
        self.opt_manip      = 0.0
        self.candidate_poses= []
        self.total_base_dist   = 0.0
        self.prev_base_x       = 0.0
        self.prev_base_y       = 0.0
        self.final_manip       = 0.0
        self.current_ee_err_mm = float('inf')
        self.gripper_closed    = False
        self.grip_sent         = False
        self.current_grip_pos  = 0.15   # track gripper position for mimic pub

        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub     = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub    = self.create_publisher(
            JointTrajectory,
            '/mycobot_gripper_controller/joint_trajectory', 10)
        self.marker_pub  = self.create_publisher(
            MarkerArray, '/pick_markers', 10)
        # Additional joint state publisher to fix RViz mimic joint display
        self.mimic_js_pub = self.create_publisher(
            JointState, '/joint_states_mimic_fix', 10)

        # Default TF broadcaster
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer      = tf2_ros.Buffer()
        self.tf_listener    = tf2_ros.TransformListener(self.tf_buffer, self)
        self.odom_sub       = self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 10)

        self._last_gripper_driver_val = 0.0

        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info('GripperPick ready. Waiting for odometry...')

    # ── TF / coord helpers ────────────────────────────────────────────────
    def _base_to_world(self, lx, ly, lz):
        c, s = math.cos(self.base_theta), math.sin(self.base_theta)
        return (self.base_x + c*lx - s*ly,
                self.base_y + s*lx + c*ly,
                lz)

    def _world_to_base(self, wx, wy, wz):
        dx, dy = wx - self.base_x, wy - self.base_y
        c, s   = math.cos(-self.base_theta), math.sin(-self.base_theta)
        return c*dx - s*dy, s*dx + c*dy, wz

    @staticmethod
    def _wrap(a):
        while a >  math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a

    # ── Odometry ─────────────────────────────────────────────────────────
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

    # ── Joint state callback — republish mimic joints for RViz ────────────
    def _joint_state_cb(self, msg: JointState):
        """
        RViz shows mimic joints incorrectly because joint_state_broadcaster
        may not publish all mimic joint states.  We read the driver joint
        value and re-publish the correct mimic joint positions so RViz
        renders all fingers symmetrically.
        """
        try:
            idx = msg.name.index('gripper_controller')
            drv = msg.position[idx]
        except (ValueError, IndexError):
            return

        self._last_gripper_driver_val = drv
        now = self.get_clock().now().to_msg()
        js  = JointState()
        js.header.stamp = now
        for mimic_name, _, mult in MIMIC_JOINTS:
            js.name.append(mimic_name)
            js.position.append(drv * mult)
        self.mimic_js_pub.publish(js)



    # ── Gripper commands ──────────────────────────────────────────────────
    def _send_gripper(self, position: float, duration_sec: float = 2.0):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_controller']
        pt = JointTrajectoryPoint()
        pt.positions       = [position]
        pt.time_from_start = Duration(sec=int(duration_sec),
                                      nanosec=int((duration_sec % 1)*1e9))
        traj.points.append(pt)
        self.grip_pub.publish(traj)
        self.current_grip_pos = position

    def _open_gripper(self):
        self._send_gripper(0.15, 1.5)

    def _close_gripper(self):
        self._send_gripper(-0.7, 2.0)

    # ── Optimal base pose search ──────────────────────────────────────────
    def _find_optimal_base_pose(self):
        tx, ty, tz = self.target_world
        bx0, by0   = self.base_x, self.base_y
        r_min, r_max, r_steps, th_steps = 0.10, 0.30, 4, 24
        best_score, best_pose, best_manip = -float('inf'), (bx0, by0, self.base_theta), 0.0
        candidates = []
        for ri in range(r_steps):
            r = r_min + (r_max - r_min)*ri / max(r_steps - 1, 1)
            for ti in range(th_steps):
                angle = 2*math.pi*ti/th_steps
                cbx   = tx - r*math.cos(angle)
                cby   = ty - r*math.sin(angle)
                cbth  = math.atan2(ty - cby, tx - cbx)
                dx, dy = tx - cbx, ty - cby
                c, s   = math.cos(-cbth), math.sin(-cbth)
                lx, ly = c*dx - s*dy, s*dx + c*dy
                # IK target in base_footprint frame
                ik_tgt = (lx, ly, tz)
                sol, err = self.ik.solve_with_manipulability(ik_tgt, self.last_sol)
                if sol is None:
                    candidates.append((cbx, cby, cbth, 0.0, False)); continue
                mu    = self.ik.manipulability(sol)
                dist  = math.hypot(cbx - bx0, cby - by0)
                score = 0.6*mu - 0.4*(dist/3.0)
                candidates.append((cbx, cby, cbth, mu, True))
                if score > best_score:
                    best_score, best_pose, best_manip = score, (cbx, cby, cbth), mu
        self.candidate_poses            = candidates
        self.opt_bx, self.opt_by, self.opt_bth = best_pose
        self.opt_manip                  = best_manip
        self.get_logger().info(
            f'Optimal base: ({self.opt_bx:.3f}, {self.opt_by:.3f}, '
            f'θ={math.degrees(self.opt_bth):.1f}°) | μ={best_manip:.4f}')

    # ── EE / TCP world tracking ───────────────────────────────────────────
    def _track_ee(self):
        """
        Returns distance (m) from current TCP (gripper grasp centre) to target.
        Uses the same TCP offset as the IK chain to ensure consistency.
        """
        try:
            tf  = self.tf_buffer.lookup_transform(
                'base_footprint', 'joint6_flange', rclpy.time.Time())
            lx  = tf.transform.translation.x
            ly  = tf.transform.translation.y
            lz  = tf.transform.translation.z
            # Apply the same TCP Z offset in the flange local frame.
            # We need to rotate the offset by the flange orientation.
            qx = tf.transform.rotation.x
            qy = tf.transform.rotation.y
            qz = tf.transform.rotation.z
            qw = tf.transform.rotation.w
            # TCP is along local Z of flange: rotate [0,0,tcp_z] by quaternion
            tx_l = 2*(qx*qz + qw*qy) * self.tcp_z_offset
            ty_l = 2*(qy*qz - qw*qx) * self.tcp_z_offset
            tz_l = (1 - 2*(qx*qx + qy*qy)) * self.tcp_z_offset
            # TCP position in base_footprint frame
            tcp_lx = lx + tx_l
            tcp_ly = ly + ty_l
            tcp_lz = lz + tz_l
            # Transform to world frame
            wx, wy, wz = self._base_to_world(tcp_lx, tcp_ly, tcp_lz)
            self.ee_trail_world.append((wx, wy, wz))
            if len(self.ee_trail_world) > 2000:
                self.ee_trail_world = self.ee_trail_world[-2000:]
            tx2, ty2, tz2 = self.target_world
            return math.sqrt((wx-tx2)**2 + (wy-ty2)**2 + (wz-tz2)**2)
        except Exception:
            return float('inf')

    # ── RViz markers ──────────────────────────────────────────────────────
    def _publish_markers(self):
        ma  = MarkerArray()
        now = self.get_clock().now().to_msg()
        tx, ty, tz = self.target_world

        def mk(ns, mid, mtype):
            m = Marker()
            m.header  = Header(stamp=now, frame_id='odom')
            m.ns      = ns; m.id = mid
            m.type    = mtype; m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            return m

        # 1. Pick target — green sphere
        tgt = mk('pick_target', 0, Marker.SPHERE)
        tgt.scale.x = tgt.scale.y = tgt.scale.z = 0.030
        tgt.color = ColorRGBA(r=0.0, g=1.0, b=0.1, a=1.0)
        tgt.pose.position = Point(x=tx, y=ty, z=tz)
        ma.markers.append(tgt)

        # 2. Vertical axis through target (green thin cylinder)
        ax = mk('target_axis', 0, Marker.CYLINDER)
        ax.scale.x = ax.scale.y = 0.004; ax.scale.z = 0.08
        ax.color = ColorRGBA(r=0.0, g=1.0, b=0.4, a=0.8)
        ax.pose.position = Point(x=tx, y=ty, z=tz + 0.04)
        ma.markers.append(ax)

        # 3. Precision ring (yellow thin disc showing threshold)
        ring = mk('precision_ring', 0, Marker.CYLINDER)
        ring.scale.x = ring.scale.y = self.pick_precision * 2
        ring.scale.z = 0.001
        ring.color = ColorRGBA(r=1.0, g=0.9, b=0.0, a=0.7)
        ring.pose.position = Point(x=tx, y=ty, z=tz)
        ma.markers.append(ring)

        # 4. Approach arrow (cyan) EE → target
        if self.ee_trail_world:
            ex, ey, ez = self.ee_trail_world[-1]
            d = max(math.sqrt((tx-ex)**2 + (ty-ey)**2 + (tz-ez)**2), 0.001)
            ofs = min(0.06, d)
            arr = mk('approach_arrow', 0, Marker.ARROW)
            arr.scale.x = 0.006; arr.scale.y = 0.014; arr.scale.z = 0.014
            arr.color = ColorRGBA(r=0.0, g=0.9, b=1.0, a=0.9)
            arr.points.append(Point(x=ex+(tx-ex)/d*ofs,
                                    y=ey+(ty-ey)/d*ofs,
                                    z=ez+(tz-ez)/d*ofs))
            arr.points.append(Point(x=tx, y=ty, z=tz))
            ma.markers.append(arr)

        # 5. Optimal base disc (green)
        if self.phase >= self.PHASE_ROTATE_TO:
            opt = mk('optimal_base', 0, Marker.CYLINDER)
            opt.scale.x = opt.scale.y = 0.08; opt.scale.z = 0.005
            opt.color = ColorRGBA(r=0.2, g=1.0, b=0.0, a=0.7)
            opt.pose.position = Point(x=self.opt_bx, y=self.opt_by, z=0.003)
            ma.markers.append(opt)

        # 6. Candidate ring
        for idx, (cx, cy, _, mu, ok) in enumerate(self.candidate_poses):
            cm = mk('candidates', idx, Marker.SPHERE)
            cm.scale.x = cm.scale.y = cm.scale.z = 0.007
            s = min(mu/max(self.opt_manip, 1e-6), 1.0)
            cm.color = (ColorRGBA(r=1.0-s, g=s, b=0.2, a=0.5) if ok
                        else ColorRGBA(r=0.4, g=0.1, b=0.1, a=0.25))
            cm.pose.position = Point(x=cx, y=cy, z=0.01)
            ma.markers.append(cm)

        # 7. Base trail (blue)
        if len(self.base_trail) > 1:
            bt = mk('base_trail', 0, Marker.LINE_STRIP)
            bt.scale.x = 0.006
            bt.color = ColorRGBA(r=0.2, g=0.4, b=1.0, a=0.9)
            for bx, by in self.base_trail:
                bt.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(bt)

        # 8. EE trail (green)
        if len(self.ee_trail_world) > 1:
            et = mk('ee_trail', 0, Marker.LINE_STRIP)
            et.scale.x = 0.004
            et.color = ColorRGBA(r=0.3, g=1.0, b=0.0, a=1.0)
            for ex, ey, ez in self.ee_trail_world:
                et.points.append(Point(x=ex, y=ey, z=ez))
            ma.markers.append(et)

        # 9. Current TCP — yellow (open) / cyan (closed)
        if self.ee_trail_world:
            ex, ey, ez = self.ee_trail_world[-1]
            ee = mk('tcp_now', 0, Marker.SPHERE)
            ee.scale.x = ee.scale.y = ee.scale.z = 0.016
            ee.color = (ColorRGBA(r=0.0, g=1.0, b=1.0, a=1.0)
                        if self.gripper_closed
                        else ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0))
            ee.pose.position = Point(x=ex, y=ey, z=ez)
            ma.markers.append(ee)

        # 10. Info text
        info = mk('info_text', 0, Marker.TEXT_VIEW_FACING)
        info.scale.z = 0.04
        info.color   = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        info.pose.position = Point(x=tx, y=ty, z=tz+0.15)
        err_str = (f'{self.current_ee_err_mm:.1f}mm'
                   if self.current_ee_err_mm < 9999 else '–')
        info.text = (f'{self.PHASE_NAMES[self.phase]} | TCP err: {err_str} | '
                     f'μ={self.final_manip:.4f} | '
                     f'{"GRIP CLOSED" if self.gripper_closed else "gripper open"}')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    # ═════════════════════════════════════════════════════════════════════
    # CONTROL LOOP
    # ═════════════════════════════════════════════════════════════════════
    def control_loop(self):
        if self.phase == self.PHASE_WAIT_ODOM:
            if not self.odom_received: return
            self.prev_base_x, self.prev_base_y = self.base_x, self.base_y
            self.get_logger().info(
                f'Odom ready. Base at ({self.base_x:.3f}, {self.base_y:.3f})')
            self.phase = self.PHASE_PLAN
            return

        step = math.hypot(self.base_x - self.prev_base_x,
                          self.base_y - self.prev_base_y)
        self.total_base_dist += step
        self.prev_base_x, self.prev_base_y = self.base_x, self.base_y
        self.base_trail.append((self.base_x, self.base_y))
        if len(self.base_trail) > 5000:
            self.base_trail = self.base_trail[-5000:]

        # Phase 1: plan
        if self.phase == self.PHASE_PLAN:
            self._find_optimal_base_pose()
            self.phase = self.PHASE_ROTATE_TO
            self.get_logger().info('→ ROTATE_TO optimal base')
            self._publish_markers(); return

        # Phase 2: rotate to face optimal base
        if self.phase == self.PHASE_ROTATE_TO:
            hd  = math.atan2(self.opt_by-self.base_y, self.opt_bx-self.base_x)
            err = self._wrap(hd - self.base_theta)
            if abs(err) < 0.05:
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_DRIVE
                self.get_logger().info('→ DRIVE')
            else:
                tw = Twist(); tw.angular.z = max(min(2.0*err, 0.8), -0.8)
                self.cmd_vel_pub.publish(tw)
            self._track_ee(); self._publish_markers(); return

        # Phase 3: drive to optimal base
        if self.phase == self.PHASE_DRIVE:
            dx, dy = self.opt_bx-self.base_x, self.opt_by-self.base_y
            dist   = math.hypot(dx, dy)
            if dist < 0.02:
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_ROTATE_FINAL
                self.get_logger().info('→ ROTATE_FINAL')
            else:
                hd  = math.atan2(dy, dx)
                err = self._wrap(hd - self.base_theta)
                tw  = Twist()
                tw.linear.x  = min(0.15, 0.8*dist)
                tw.angular.z = max(min(2.0*err, 0.8), -0.8)
                self.cmd_vel_pub.publish(tw)
            self._track_ee(); self._publish_markers(); return

        # Phase 4: final heading alignment
        if self.phase == self.PHASE_ROTATE_FINAL:
            err = self._wrap(self.opt_bth - self.base_theta)
            if abs(err) < 0.05:
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_OPEN_GRIPPER
                self.get_logger().info('→ OPEN_GRIPPER')
            else:
                tw = Twist(); tw.angular.z = max(min(2.0*err, 0.8), -0.8)
                self.cmd_vel_pub.publish(tw)
            self._track_ee(); self._publish_markers(); return

        # Phase 5: open gripper (one-shot)
        if self.phase == self.PHASE_OPEN_GRIPPER:
            self._open_gripper()
            self.get_logger().info('Gripper OPEN sent → REACH')
            self.phase = self.PHASE_REACH
            self._publish_markers(); return

        # Phase 6: reach — position-only IK targeting TCP (grasp centre)
        if self.phase == self.PHASE_REACH:
            tx, ty, tz = self.target_world
            lx, ly, lz = self._world_to_base(tx, ty, tz)
            # IK target in base_footprint frame
            ik_target = (lx, ly, lz)

            sol, err = self.ik.solve_with_manipulability(
                ik_target, self.last_sol, k_null=0.1)

            if sol is not None:
                self.last_sol    = sol
                self.final_manip = self.ik.manipulability(sol)
                traj = JointTrajectory()
                traj.joint_names = self.JOINT_NAMES
                pt = JointTrajectoryPoint()
                pt.positions       = sol
                pt.time_from_start = Duration(sec=0, nanosec=200_000_000)
                traj.points.append(pt)
                self.arm_pub.publish(traj)

                ee_err = self._track_ee()
                self.current_ee_err_mm = ee_err * 1000

                self.get_logger().info(
                    f'REACH: IK={err*1e3:.1f}mm  TCP_world={self.current_ee_err_mm:.1f}mm  '
                    f'μ={self.final_manip:.4f}',
                    throttle_duration_sec=0.5)

                if ee_err < self.pick_precision:
                    self.phase = self.PHASE_GRIP_CLOSE
                    self.get_logger().info(
                        f'✓ TCP within {self.pick_precision*1e3:.0f}mm → GRIP_CLOSE')
            else:
                self.get_logger().warn(
                    f'IK failed (err={err*1e3:.1f}mm) — re-seed from home',
                    throttle_duration_sec=1.0)
                self.last_sol = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
                self._track_ee()

            self.cmd_vel_pub.publish(Twist())
            self._publish_markers(); return

        # Phase 7: close gripper
        if self.phase == self.PHASE_GRIP_CLOSE:
            if not self.grip_sent:
                self._close_gripper()
                self.grip_sent      = True
                self.gripper_closed = True
                self.get_logger().info('Gripper CLOSE sent → HOLD')
                self.phase = self.PHASE_HOLD
            self._track_ee(); self._publish_markers(); return

        # Phase 8: hold
        if self.phase == self.PHASE_HOLD:
            self.cmd_vel_pub.publish(Twist())
            self.current_ee_err_mm = self._track_ee() * 1000
            self._publish_markers(); return


# ═════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Gripper pick controller — Limo MyCobot.')
    parser.add_argument('--target-x', type=float, default=1.0)
    parser.add_argument('--target-y', type=float, default=0.0)
    parser.add_argument('--target-z', type=float, default=0.3)
    parser.add_argument('--pick-precision', type=float, default=0.008,
                        help='TCP precision to trigger gripper close (m)')
    parser.add_argument('--tcp-z-offset', type=float, default=0.082,
                        help='Grasp-centre offset from joint6_flange along local Z (m)')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = GripperPick(
        target_world   = (args.target_x, args.target_y, args.target_z),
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
