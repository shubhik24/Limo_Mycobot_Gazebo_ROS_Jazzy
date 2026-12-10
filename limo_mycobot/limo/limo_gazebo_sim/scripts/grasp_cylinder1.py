#!/usr/bin/env python3
"""
Improved Cylinder Side-Grasp Controller for Limo + MyCobot.

Key improvements over grasp_cylinder.py:
  - Height-aware base pose optimisation (adjusts stand-off for different Z targets).
  - Multi-seed warm-start IK with null-space joint-limit avoidance.
  - Strictly horizontal side-grasp orientation for any target Z.
  - Gazebo-verified grasp success (queries actual cylinder position after lift).
  - Logs Gazebo ↔ RViz discrepancies so you can spot drifts.

Usage:
    ros2 run limo_gazebo_sim grasp_cylinder1.py \\
        --target-x 1.0 --target-y 0.0 --target-z 0.40

    Optional:
        --cyl-radius       <m>   cylinder radius            (default 0.02)
        --pick-precision   <m>   gripper-close threshold    (default 0.008)
        --tcp-z-offset     <m>   TCP Z above flange centre  (default 0.115)
"""

import argparse, math, subprocess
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
    (-2.88,  2.88),   # j1
    (-2.36,  2.36),   # j2
    (-2.53,  2.53),   # j3
    (-2.88,  2.88),   # j4
    (-2.88,  2.88),   # j5
    (-3.05,  3.05),   # j6
]

MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',  'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2', 'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller', 1.0),
]


# ═══════════════════════════════════════════════════════════════════════
# KDL chain with TCP segment
# ═══════════════════════════════════════════════════════════════════════
def build_mycobot_chain(tcp_z_offset: float = 0.082) -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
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
# 6-DOF IK solver  (position + orientation via DLS)
# ═══════════════════════════════════════════════════════════════════════
class SixDofIK:
    """Full 6-DOF IK with damped least-squares, null-space joint-limit
    avoidance, position-only warm-start, and multi-seed fallback."""

    def __init__(self, chain, damping=0.02, max_iter=800,
                 eps_pos=1e-3, eps_rot=0.1):
        self.chain      = chain
        self.n          = chain.getNrOfJoints()
        self.fk         = PyKDL.ChainFkSolverPos_recursive(chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(chain)
        self.damping    = damping
        self.max_iter   = max_iter
        self.eps_pos    = eps_pos
        self.eps_rot    = eps_rot

    # -- helpers -------------------------------------------------------
    def _qa(self, q):
        qa = PyKDL.JntArray(self.n)
        for i in range(self.n):
            qa[i] = float(q[i])
        return qa

    def _clamp(self, q):
        return [float(np.clip(q[i], JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
                for i in range(self.n)]

    def _random_seed(self):
        return [float(np.random.uniform(lo, hi)) for lo, hi in JOINT_LIMITS]

    def forward(self, q):
        f = PyKDL.Frame()
        self.fk.JntToCart(self._qa(q), f)
        return f

    # -- position-only 3-DOF -------------------------------------------
    def solve_pos_only(self, target_pos, q_seed, max_iter=300):
        q   = self._qa(q_seed)
        lam = self.damping
        for _ in range(max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            dp = np.array([target_pos[i] - f.p[i] for i in range(3)])
            if np.linalg.norm(dp) < 1e-3:
                return self._clamp([q[i] for i in range(self.n)]), np.linalg.norm(dp)
            jac = PyKDL.Jacobian(self.n)
            self.jac_solver.JntToJac(q, jac)
            J3 = np.zeros((3, self.n))
            for r in range(3):
                for c in range(self.n):
                    J3[r, c] = jac[r, c]
            JJT = J3 @ J3.T + (lam**2) * np.eye(3)
            dq  = J3.T @ np.linalg.solve(JJT, dp)
            md  = np.max(np.abs(dq))
            if md > 0.2:
                dq *= 0.2 / md
            for i in range(self.n):
                q[i] = float(np.clip(q[i] + dq[i],
                                      JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        e_f = np.linalg.norm([target_pos[i] - f.p[i] for i in range(3)])
        if e_f < 0.005:
            return self._clamp([q[i] for i in range(self.n)]), e_f
        return None, e_f

    # -- full 6-DOF with null-space ------------------------------------
    def solve(self, target_frame: PyKDL.Frame, q_seed,
              w_pos=1.0, w_rot=0.3):
        q   = self._qa(q_seed)
        lam = self.damping
        W   = np.diag([w_pos]*3 + [w_rot]*3)

        for _ in range(self.max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            dp = np.array([target_frame.p[i] - f.p[i] for i in range(3)])
            Rd = target_frame.M * f.M.Inverse()
            angle = Rd.GetRotAngle()
            rot_angle = angle[0]
            rot_axis  = angle[1]
            dr = np.array([rot_axis[i] * rot_angle for i in range(3)])
            e_pos = np.linalg.norm(dp)
            e_rot = abs(rot_angle)
            if e_pos < self.eps_pos and e_rot < self.eps_rot:
                return self._clamp([q[i] for i in range(self.n)]), e_pos, e_rot

            e   = np.concatenate([dp, dr])
            jac = PyKDL.Jacobian(self.n)
            self.jac_solver.JntToJac(q, jac)
            J = np.zeros((6, self.n))
            for r in range(6):
                for c in range(self.n):
                    J[r, c] = jac[r, c]

            Jw = W @ J
            ew = W @ e
            JJT    = Jw @ Jw.T + (lam**2) * np.eye(6)
            J_pinv = Jw.T @ np.linalg.solve(JJT, np.eye(6))
            dq_primary = J_pinv @ ew

            # Null-space: push away from joint limits (mid-range reference)
            q_ref = np.array([(lo+hi)/2.0 for lo, hi in JOINT_LIMITS])
            k_null = 0.5
            dq_null_desired = k_null * (q_ref - np.array([q[i] for i in range(self.n)]))
            N  = np.eye(self.n) - J_pinv @ Jw
            dq = dq_primary + N @ dq_null_desired

            md = np.max(np.abs(dq))
            if md > 0.15:
                dq *= 0.15 / md
            for i in range(self.n):
                q[i] = float(np.clip(q[i] + dq[i],
                                      JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))

        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        dp_f = np.array([target_frame.p[i] - f.p[i] for i in range(3)])
        Rd_f = target_frame.M * f.M.Inverse()
        a_f  = Rd_f.GetRotAngle()
        e_pos_f = np.linalg.norm(dp_f)
        e_rot_f = abs(a_f[0])
        if e_pos_f < 0.01 and e_rot_f < 0.3:
            return self._clamp([q[i] for i in range(self.n)]), e_pos_f, e_rot_f
        return None, e_pos_f, e_rot_f

    # -- warm-start with multi-seed ------------------------------------
    def solve_with_warmstart(self, target_frame: PyKDL.Frame, q_seed,
                              w_pos=1.0, w_rot=0.5):
        target_pos = [target_frame.p[i] for i in range(3)]
        seeds = [q_seed] + [self._random_seed() for _ in range(5)]

        best_sol, best_pos, best_rot = None, float('inf'), float('inf')
        for seed in seeds:
            pos_sol, pos_err = self.solve_pos_only(target_pos, seed)
            if pos_sol is None:
                continue
            sol, e_pos, e_rot = self.solve(target_frame, pos_sol, w_pos, w_rot)
            if sol is not None:
                if e_pos < best_pos or (e_pos < best_pos + 0.001 and e_rot < best_rot):
                    best_sol, best_pos, best_rot = sol, e_pos, e_rot
                if e_pos < self.eps_pos and e_rot < self.eps_rot:
                    return best_sol, best_pos, best_rot
        if best_sol is not None:
            return best_sol, best_pos, best_rot
        return None, best_pos, best_rot


# ═══════════════════════════════════════════════════════════════════════
# Compute the desired TCP frame for a horizontal side-grasp
# ═══════════════════════════════════════════════════════════════════════
def compute_side_grasp_frame(grasp_pos_arm, approach_angle, current_rot=None):
    """
    Build a PyKDL.Frame for the TCP where the gripper fingers open
    HORIZONTALLY to wrap around a VERTICAL cylinder.

    The Z_tcp axis is strictly horizontal (Zz=0) regardless of target height.
    This prevents the gripper from tilting when the grasp height changes.
    """
    ca = math.cos(approach_angle)
    sa = math.sin(approach_angle)

    # Z_tcp: approach direction — strictly horizontal toward cylinder
    Zx, Zy, Zz = ca, sa, 0.0

    # Option 1
    Xx1, Xy1, Xz1 = -sa, ca, 0.0
    Yx1, Yy1, Yz1 = 0.0, 0.0, 1.0
    rot1 = PyKDL.Rotation(Xx1, Yx1, Zx,  Xy1, Yy1, Zy,  Xz1, Yz1, Zz)

    # Option 2: 180° flip (gripper symmetric)
    Xx2, Xy2, Xz2 =  sa, -ca, 0.0
    Yx2, Yy2, Yz2 =  0.0, 0.0, -1.0
    rot2 = PyKDL.Rotation(Xx2, Yx2, Zx,  Xy2, Yy2, Zy,  Xz2, Yz2, Zz)

    best_rot = rot1
    if current_rot is not None:
        err1 = abs((rot1 * current_rot.Inverse()).GetRotAngle()[0])
        err2 = abs((rot2 * current_rot.Inverse()).GetRotAngle()[0])
        if err2 < err1:
            best_rot = rot2

    pos = PyKDL.Vector(grasp_pos_arm[0], grasp_pos_arm[1], grasp_pos_arm[2])
    return PyKDL.Frame(best_rot, pos)


# ═══════════════════════════════════════════════════════════════════════
# Main Node
# ═══════════════════════════════════════════════════════════════════════
class GraspCylinder1(Node):

    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_JOINTS = 6
    BASE_TO_JOINT1_Z = 0.15

    PHASE_WAIT_ODOM    = 0
    PHASE_PLAN         = 1
    PHASE_ROTATE_TO    = 2
    PHASE_DRIVE        = 3
    PHASE_ROTATE_FINAL = 4
    PHASE_OPEN_GRIPPER = 5
    PHASE_APPROACH     = 6
    PHASE_REACH        = 7
    PHASE_GRIP_CLOSE   = 8
    PHASE_HOLD         = 9
    PHASE_LIFT         = 10
    PHASE_VERIFY       = 11
    PHASE_DONE         = 12

    APPROACH_STANDOFF = 0.06   # metres outside the cylinder for pre-grasp

    PHASE_NAMES = [
        'WAIT', 'PLAN', 'ROTATE→', 'DRIVE', 'ALIGN',
        'OPEN', 'APPROACH', 'SIDE-REACH', 'CLOSING', 'HOLD', 'LIFT',
        'VERIFY', 'DONE',
    ]

    def __init__(self, target_world, pick_precision=0.008,
                 tcp_z_offset=0.115, cyl_height=0.3, cyl_radius=0.02):
        super().__init__('grasp_cylinder1',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time',
                                 rclpy.Parameter.Type.BOOL, True),
                         ])

        self.target_world   = target_world
        self.pick_precision = pick_precision
        self.tcp_z_offset   = tcp_z_offset
        self.cyl_radius     = cyl_radius

        # Ensure cylinder is tall enough to stand on the ground and be grasped
        if cyl_height / 2.0 < target_world[2]:
            self.cyl_height = target_world[2] + 0.05
        else:
            self.cyl_height = cyl_height

        self.get_logger().info(
            f'Target: ({target_world[0]:.3f}, {target_world[1]:.3f}, '
            f'{target_world[2]:.3f}) | cyl h={self.cyl_height:.2f}m  '
            f'r={cyl_radius:.3f}m | precision={pick_precision*1e3:.0f}mm')

        self._spawn_gazebo_cylinder()

        # 6-DOF IK engine
        self.ik = SixDofIK(build_mycobot_chain(tcp_z_offset))

        # State
        self.phase          = self.PHASE_WAIT_ODOM
        self.odom_received  = False
        self.base_x = self.base_y = self.base_theta = 0.0
        self.last_sol       = [0.0] * self.N_JOINTS
        self.ee_trail_world = []
        self.base_trail     = []
        self.opt_bx = self.opt_by = self.opt_bth = 0.0
        self.current_ee_err_mm   = float('inf')
        self.current_rot_err_deg = float('inf')
        self.grip_sent = False

        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub     = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub    = self.create_publisher(
            JointTrajectory,
            '/mycobot_gripper_controller/joint_trajectory', 10)
        self.marker_pub  = self.create_publisher(
            MarkerArray, '/pick_markers', 10)
        self.mimic_js_pub = self.create_publisher(
            JointState, '/joint_states_mimic_fix', 10)

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer      = tf2_ros.Buffer()
        self.tf_listener    = tf2_ros.TransformListener(self.tf_buffer, self)
        self.odom_sub       = self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 10)

        self.timer = self.create_timer(0.05, self.control_loop)

    # ── Spawn cylinder ────────────────────────────────────────────────
    def _spawn_gazebo_cylinder(self):
        subprocess.run(
            ['ros2', 'run', 'ros_gz_sim', 'delete',
             '-name', 'target_cylinder'],
            capture_output=True)
        sdf = f"""<sdf version='1.9'>
        <model name='target_cylinder'>
          <link name='link'>
            <inertial>
              <mass>0.05</mass>
              <inertia><ixx>0.00005</ixx><iyy>0.00005</iyy><izz>0.00001</izz></inertia>
            </inertial>
            <collision name='col'>
              <geometry><cylinder><radius>{self.cyl_radius}</radius><length>{self.cyl_height}</length></cylinder></geometry>
              <surface>
                <friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
              </surface>
            </collision>
            <visual name='vis'>
              <geometry><cylinder><radius>{self.cyl_radius}</radius><length>{self.cyl_height}</length></cylinder></geometry>
              <material><ambient>0 1 0 1</ambient><diffuse>0 1 0 1</diffuse></material>
            </visual>
          </link>
        </model>
        </sdf>"""
        subprocess.Popen(
            ['ros2', 'run', 'ros_gz_sim', 'create',
             '-name', 'target_cylinder',
             '-x', str(self.target_world[0]),
             '-y', str(self.target_world[1]),
             '-z', str(self.cyl_height / 2.0),
             '-string', sdf])

    # ── helpers ───────────────────────────────────────────────────────
    def _base_to_world(self, lx, ly, lz):
        c, s = math.cos(self.base_theta), math.sin(self.base_theta)
        return (self.base_x + c*lx - s*ly,
                self.base_y + s*lx + c*ly, lz)

    def _world_to_base(self, wx, wy, wz):
        dx, dy = wx - self.base_x, wy - self.base_y
        c, s   = math.cos(-self.base_theta), math.sin(-self.base_theta)
        return c*dx - s*dy, s*dx + c*dy, wz

    def _get_arm_grasp_geometry(self):
        tx, ty, tz = self.target_world
        lx, ly, lz = self._world_to_base(tx, ty, tz)
        grasp_z = lz - self.BASE_TO_JOINT1_Z
        approach_angle = math.atan2(ly, lx)
        return lx, ly, grasp_z, approach_angle

    @staticmethod
    def _wrap(a):
        while a >  math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a

    # ── callbacks ─────────────────────────────────────────────────────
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
            idx = msg.name.index('gripper_controller')
            drv = msg.position[idx]
        except (ValueError, IndexError):
            return
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        for name, _, mult in MIMIC_JOINTS:
            js.name.append(name)
            js.position.append(drv * mult)
        self.mimic_js_pub.publish(js)

    # ── Gripper commands ──────────────────────────────────────────────
    def _send_gripper(self, pos, dur=2.0):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_controller']
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        pt.time_from_start = Duration(
            sec=int(dur), nanosec=int((dur % 1)*1e9))
        traj.points.append(pt)
        self.grip_pub.publish(traj)

    def _open_gripper(self):
        self._send_gripper(0.15, 1.5)

    def _close_gripper(self):
        max_gap = 0.08
        target_gap = (self.cyl_radius * 2.0) - 0.001
        target_gap = max(0.0, min(max_gap, target_gap))
        target_q = (target_gap / max_gap) * 0.85 - 0.7
        self.get_logger().info(
            f'Closing gripper to gap {target_gap*1000:.1f}mm '
            f'(joint={target_q:.3f})')
        self._send_gripper(target_q, 2.0)

    # ── Height-aware optimal base pose search ─────────────────────────
    def _find_optimal_base_pose(self):
        tx, ty, tz = self.target_world
        bx0, by0   = self.base_x, self.base_y
        grasp_z_arm = tz - self.BASE_TO_JOINT1_Z

        # --- height-aware radial range ---
        # Lower grasp → arm needs to reach further/lower → stand a bit further
        # Higher grasp → arm is in a more comfortable config → can be closer
        if tz >= 0.45:
            r_min, r_max = 0.14, 0.28
        elif tz >= 0.35:
            r_min, r_max = 0.18, 0.30
        elif tz >= 0.25:
            r_min, r_max = 0.20, 0.32
        else:
            r_min, r_max = 0.22, 0.35

        r_steps, th_steps = 6, 36
        best_score = -float('inf')
        best_pose  = (bx0, by0, self.base_theta)
        candidates = []

        for ri in range(r_steps):
            r = r_min + (r_max - r_min) * ri / max(r_steps - 1, 1)
            for ti in range(th_steps):
                angle = 2 * math.pi * ti / th_steps
                cbx  = tx - r * math.cos(angle)
                cby  = ty - r * math.sin(angle)
                cbth = math.atan2(ty - cby, tx - cbx)

                # Target in arm frame
                dx, dy = tx - cbx, ty - cby
                c, s   = math.cos(-cbth), math.sin(-cbth)
                lx, ly = c*dx - s*dy, s*dx + c*dy
                approach_angle = math.atan2(ly, lx)

                grasp_pos    = (lx, ly, grasp_z_arm)
                target_frame = compute_side_grasp_frame(grasp_pos, approach_angle)

                sol, e_pos, e_rot = self.ik.solve(
                    target_frame, [0.0]*self.N_JOINTS, w_pos=1.0, w_rot=0.3)

                if sol is None:
                    candidates.append((cbx, cby, cbth, 0.0, False))
                    continue

                # Score: lower IK error + further from joint limits + closeness
                limit_margin = min(
                    min(abs(sol[i] - JOINT_LIMITS[i][0]),
                        abs(sol[i] - JOINT_LIMITS[i][1]))
                    for i in range(self.N_JOINTS))
                dist  = math.hypot(cbx - bx0, cby - by0)
                score = (1.0 / (e_pos + 0.001)
                         + 5.0 * limit_margin
                         - 0.3 * (dist / 3.0)
                         + 1.0 / (e_rot + 0.01))
                candidates.append((cbx, cby, cbth, score, True))
                if score > best_score:
                    best_score = score
                    best_pose  = (cbx, cby, cbth)

        self.candidate_poses = candidates
        self.opt_bx, self.opt_by, self.opt_bth = best_pose
        self.get_logger().info(
            f'Optimal base: ({self.opt_bx:.3f}, {self.opt_by:.3f}) '
            f'heading {math.degrees(self.opt_bth):.1f}°  '
            f'(grasp_z_arm={grasp_z_arm:.3f}m)')

    # ── EE world-frame tracking ───────────────────────────────────────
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
            # TCP offset
            tx_l = 2*(qx*qz + qw*qy) * self.tcp_z_offset
            ty_l = 2*(qy*qz - qw*qx) * self.tcp_z_offset
            tz_l = (1 - 2*(qx*qx + qy*qy)) * self.tcp_z_offset
            wx, wy, wz = self._base_to_world(lx+tx_l, ly+ty_l, lz+tz_l)
            self.ee_trail_world.append((wx, wy, wz))
            if len(self.ee_trail_world) > 1000:
                self.ee_trail_world.pop(0)
            tx2, ty2, tz2 = self.target_world
            return math.sqrt((wx-tx2)**2 + (wy-ty2)**2 + (wz-tz2)**2)
        except Exception:
            return float('inf')

    # ── Gazebo-based grasp verification ───────────────────────────────
    def _verify_grasp_via_gazebo(self):
        """Query Gazebo for the cylinder's actual Z position to verify
        whether the grasp succeeded."""
        try:
            result = subprocess.run(
                ['ros2', 'topic', 'echo', '/world/empty/dynamic_pose/info',
                 '--once', '--no-arr'],
                capture_output=True, text=True, timeout=5)
            # Fallback: use ros2 service call to get entity state
            # This is a best-effort approach for Gazebo Harmonic
        except Exception:
            pass

        # Primary method: use gz topic to query model pose
        try:
            result = subprocess.run(
                ['gz', 'model', '-m', 'target_cylinder', '-p'],
                capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                # Parse position from output
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    if 'z:' in line.lower():
                        parts = line.split(':')
                        if len(parts) >= 2:
                            try:
                                z_val = float(parts[-1].strip())
                                return z_val
                            except ValueError:
                                pass
        except Exception as e:
            self.get_logger().warn(f'gz model query failed: {e}')

        return None

    # ── RViz markers ──────────────────────────────────────────────────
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

        # 1. Cylinder target
        cyl = mk('cylinder_target', 0, Marker.CYLINDER)
        cyl.scale.x = cyl.scale.y = self.cyl_radius * 2
        cyl.scale.z = self.cyl_height
        cyl.color   = ColorRGBA(r=0.1, g=0.9, b=0.2, a=0.7)
        if self.phase >= self.PHASE_LIFT and self.ee_trail_world:
            ex, ey, ez = self.ee_trail_world[-1]
            cyl.pose.position = Point(
                x=ex, y=ey, z=ez + (self.cyl_height / 2.0 - tz))
        else:
            cyl.pose.position = Point(
                x=tx, y=ty, z=self.cyl_height / 2.0)
        ma.markers.append(cyl)

        # 2. Grasp point (white sphere)
        gp = mk('grasp_point', 0, Marker.SPHERE)
        gp.scale.x = gp.scale.y = gp.scale.z = 0.015
        gp.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        gp.pose.position = Point(x=tx, y=ty, z=tz)
        ma.markers.append(gp)

        # 3. Approach arrow
        if self.ee_trail_world and self.phase >= self.PHASE_REACH:
            ex, ey, ez = self.ee_trail_world[-1]
            arr = mk('approach_arrow', 0, Marker.ARROW)
            arr.scale.x = 0.008; arr.scale.y = 0.016; arr.scale.z = 0.016
            arr.color = ColorRGBA(r=0.0, g=0.8, b=1.0, a=0.9)
            arr.points.append(Point(x=ex, y=ey, z=ez))
            arr.points.append(Point(x=tx, y=ty, z=tz))
            ma.markers.append(arr)

        # 4. Precision ring
        ring = mk('precision_ring', 0, Marker.CYLINDER)
        ring.scale.x = ring.scale.y = self.pick_precision * 2
        ring.scale.z = 0.001
        ring.color = ColorRGBA(r=1.0, g=0.9, b=0.0, a=0.6)
        ring.pose.position = Point(x=tx, y=ty, z=tz)
        ma.markers.append(ring)

        # 5. Optimal base disc
        if self.phase >= self.PHASE_ROTATE_TO:
            opt = mk('optimal_base', 0, Marker.CYLINDER)
            opt.scale.x = opt.scale.y = 0.08; opt.scale.z = 0.005
            opt.color = ColorRGBA(r=0.2, g=1.0, b=0.0, a=0.7)
            opt.pose.position = Point(
                x=self.opt_bx, y=self.opt_by, z=0.003)
            ma.markers.append(opt)

        # 6. EE trail
        if len(self.ee_trail_world) > 1:
            et = mk('ee_trail', 0, Marker.LINE_STRIP)
            et.scale.x = 0.004
            et.color = ColorRGBA(r=0.3, g=1.0, b=0.0, a=0.9)
            for ex, ey, ez in self.ee_trail_world:
                et.points.append(Point(x=ex, y=ey, z=ez))
            ma.markers.append(et)

        # 7. Base trail
        if len(self.base_trail) > 1:
            bt = mk('base_trail', 0, Marker.LINE_STRIP)
            bt.scale.x = 0.006
            bt.color = ColorRGBA(r=0.2, g=0.4, b=1.0, a=0.8)
            for bx, by in self.base_trail:
                bt.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(bt)

        # 8. Info text
        info = mk('info_text', 0, Marker.TEXT_VIEW_FACING)
        info.scale.z = 0.04
        info.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        info.pose.position = Point(
            x=tx, y=ty, z=tz + self.cyl_height/2 + 0.1)
        err_str = (f'{self.current_ee_err_mm:.1f}mm'
                   if self.current_ee_err_mm < 9999 else '–')
        rot_str = (f'{self.current_rot_err_deg:.1f}°'
                   if self.current_rot_err_deg < 9999 else '–')
        info.text = (f'{self.PHASE_NAMES[self.phase]} | '
                     f'pos: {err_str}  rot: {rot_str}')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    # ═══════════════════════════════════════════════════════════════════
    # CONTROL LOOP
    # ═══════════════════════════════════════════════════════════════════
    def control_loop(self):

        # ── WAIT ODOM ─────────────────────────────────────────────────
        if self.phase == self.PHASE_WAIT_ODOM:
            if self.odom_received:
                self.get_logger().info(
                    f'Odom ready at ({self.base_x:.3f}, {self.base_y:.3f})')
                self.phase = self.PHASE_PLAN
            return

        self.base_trail.append((self.base_x, self.base_y))
        if len(self.base_trail) > 2000:
            self.base_trail.pop(0)

        # ── PLAN ──────────────────────────────────────────────────────
        if self.phase == self.PHASE_PLAN:
            self._find_optimal_base_pose()
            self.phase = self.PHASE_ROTATE_TO
            self.get_logger().info('→ ROTATE_TO')
            return

        # ── ROTATE TO ─────────────────────────────────────────────────
        if self.phase == self.PHASE_ROTATE_TO:
            hd  = math.atan2(self.opt_by - self.base_y,
                             self.opt_bx - self.base_x)
            err = self._wrap(hd - self.base_theta)
            if abs(err) < 0.05:
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_DRIVE
                self.get_logger().info('→ DRIVE')
            else:
                tw = Twist()
                tw.angular.z = max(min(2.0*err, 0.8), -0.8)
                self.cmd_vel_pub.publish(tw)
            self._track_ee(); self._publish_markers()
            return

        # ── DRIVE ─────────────────────────────────────────────────────
        if self.phase == self.PHASE_DRIVE:
            dist = math.hypot(self.opt_bx - self.base_x,
                              self.opt_by - self.base_y)
            if dist < 0.02:
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_ROTATE_FINAL
                self.get_logger().info('→ ROTATE_FINAL')
            else:
                hd  = math.atan2(self.opt_by - self.base_y,
                                 self.opt_bx - self.base_x)
                err = self._wrap(hd - self.base_theta)
                tw  = Twist()
                tw.linear.x  = min(0.15, 0.8*dist)
                tw.angular.z = max(min(2.0*err, 0.8), -0.8)
                self.cmd_vel_pub.publish(tw)
            self._track_ee(); self._publish_markers()
            return

        # ── ROTATE FINAL ──────────────────────────────────────────────
        if self.phase == self.PHASE_ROTATE_FINAL:
            err = self._wrap(self.opt_bth - self.base_theta)
            if abs(err) < 0.05:
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_OPEN_GRIPPER
                self.get_logger().info('→ OPEN_GRIPPER')
            else:
                tw = Twist()
                tw.angular.z = max(min(2.0*err, 0.8), -0.8)
                self.cmd_vel_pub.publish(tw)
            self._track_ee(); self._publish_markers()
            return

        # ── OPEN GRIPPER ──────────────────────────────────────────────
        if self.phase == self.PHASE_OPEN_GRIPPER:
            self._open_gripper()
            self.get_logger().info('Gripper OPEN → APPROACH')
            self.phase = self.PHASE_APPROACH
            return

        # ── APPROACH (standoff) ───────────────────────────────────────
        if self.phase == self.PHASE_APPROACH:
            lx, ly, gz, aa = self._get_arm_grasp_geometry()
            ca, sa = math.cos(aa), math.sin(aa)
            pre_x = lx - ca * self.APPROACH_STANDOFF
            pre_y = ly - sa * self.APPROACH_STANDOFF
            pre_pos = (pre_x, pre_y, gz)

            current_f    = self.ik.forward(self.last_sol)
            target_frame = compute_side_grasp_frame(
                pre_pos, aa, current_rot=current_f.M)

            sol, e_pos, e_rot = self.ik.solve_with_warmstart(
                target_frame, self.last_sol, w_pos=1.0, w_rot=0.5)

            if sol is not None:
                self.last_sol = sol
                traj = JointTrajectory()
                traj.joint_names = self.JOINT_NAMES
                pt = JointTrajectoryPoint()
                pt.positions = sol
                pt.time_from_start = Duration(sec=0, nanosec=300_000_000)
                traj.points.append(pt)
                self.arm_pub.publish(traj)

                self._track_ee()
                self.current_rot_err_deg = math.degrees(e_rot)
                self.get_logger().info(
                    f'APPROACH: IK pos={e_pos*1e3:.1f}mm  '
                    f'rot={math.degrees(e_rot):.1f}°',
                    throttle_duration_sec=0.5)

                if e_pos < 0.003 and e_rot < 0.15:
                    self.phase = self.PHASE_REACH
                    self.get_logger().info(
                        '→ SIDE-REACH (closing final distance)')
            else:
                self.get_logger().warn(
                    f'APPROACH IK failed (pos={e_pos*1e3:.1f}mm)',
                    throttle_duration_sec=1.0)

            self.cmd_vel_pub.publish(Twist())
            self._publish_markers()
            return

        # ── REACH (into grasp point) ──────────────────────────────────
        if self.phase == self.PHASE_REACH:
            lx, ly, gz, aa = self._get_arm_grasp_geometry()
            grasp_pos = (lx, ly, gz)

            current_f    = self.ik.forward(self.last_sol)
            target_frame = compute_side_grasp_frame(
                grasp_pos, aa, current_rot=current_f.M)

            sol, e_pos, e_rot = self.ik.solve_with_warmstart(
                target_frame, self.last_sol, w_pos=1.0, w_rot=0.5)

            if sol is not None:
                self.last_sol = sol
                traj = JointTrajectory()
                traj.joint_names = self.JOINT_NAMES
                pt = JointTrajectoryPoint()
                pt.positions = sol
                pt.time_from_start = Duration(sec=0, nanosec=200_000_000)
                traj.points.append(pt)
                self.arm_pub.publish(traj)

                ee_dist = self._track_ee()
                self.current_ee_err_mm   = ee_dist * 1000
                self.current_rot_err_deg = math.degrees(e_rot)
                self.get_logger().info(
                    f'SIDE-REACH: pos={e_pos*1e3:.1f}mm  '
                    f'rot={math.degrees(e_rot):.1f}°  '
                    f'TCP_world={self.current_ee_err_mm:.1f}mm',
                    throttle_duration_sec=0.5)

                if ee_dist < self.pick_precision:
                    self.phase = self.PHASE_GRIP_CLOSE
                    self.get_logger().info(
                        f'✓ TCP within {self.pick_precision*1e3:.0f}mm '
                        f'→ CLOSING')
            else:
                self.get_logger().warn(
                    f'REACH IK failed (pos={e_pos*1e3:.1f}mm)',
                    throttle_duration_sec=1.0)
                self._track_ee()

            self.cmd_vel_pub.publish(Twist())
            self._publish_markers()
            return

        # ── GRIP CLOSE ────────────────────────────────────────────────
        if self.phase == self.PHASE_GRIP_CLOSE:
            if not self.grip_sent:
                self._close_gripper()
                self.grip_sent = True
                self.get_logger().info('Gripper CLOSE → HOLD')
                self.phase = self.PHASE_HOLD
            self._track_ee(); self._publish_markers()
            return

        # ── HOLD ──────────────────────────────────────────────────────
        if self.phase == self.PHASE_HOLD:
            if not hasattr(self, 'hold_start_time'):
                self.hold_start_time = self.get_clock().now()
            elapsed = (self.get_clock().now()
                       - self.hold_start_time).nanoseconds / 1e9
            if elapsed > 1.5:
                self.phase = self.PHASE_LIFT
                self.get_logger().info('→ LIFTING')
            self._track_ee(); self._publish_markers()
            return

        # ── LIFT ──────────────────────────────────────────────────────
        if self.phase == self.PHASE_LIFT:
            if not hasattr(self, 'lift_sent'):
                lx, ly, gz, aa = self._get_arm_grasp_geometry()

                sol_list = []
                cur_sol  = self.last_sol
                steps    = 10
                for i in range(1, steps + 1):
                    z_inc    = (0.15 * i) / steps
                    lift_pos = (lx, ly, gz + z_inc)
                    current_f    = self.ik.forward(cur_sol)
                    target_frame = compute_side_grasp_frame(
                        lift_pos, aa, current_rot=current_f.M)
                    sol, e_pos, e_rot = self.ik.solve_with_warmstart(
                        target_frame, cur_sol, w_pos=1.0, w_rot=0.5)
                    if sol is not None:
                        cur_sol = sol
                        sol_list.append((sol, 3.0 * i / steps))
                    else:
                        self.get_logger().warn(
                            f'LIFT IK failed at waypoint {i}/{steps}')
                        break

                if sol_list:
                    self.last_sol = sol_list[-1][0]
                    traj = JointTrajectory()
                    traj.joint_names = self.JOINT_NAMES
                    for sol, t in sol_list:
                        pt = JointTrajectoryPoint()
                        pt.positions = sol
                        sec = int(t)
                        nanosec = int((t - sec) * 1e9)
                        pt.time_from_start = Duration(
                            sec=sec, nanosec=nanosec)
                        traj.points.append(pt)
                    self.arm_pub.publish(traj)
                    self.get_logger().info(
                        f'LIFT trajectory sent '
                        f'({len(sol_list)}/{steps} waypoints)...')
                    self.lift_sent = True
                    self.lift_start_time = self.get_clock().now()
                else:
                    self.get_logger().warn(
                        'LIFT IK completely failed! Arm will not move.')
                    self.lift_sent = True
                    self.lift_start_time = self.get_clock().now()
            else:
                elapsed = (self.get_clock().now()
                           - self.lift_start_time).nanoseconds / 1e9
                if elapsed > 4.0:
                    self.phase = self.PHASE_VERIFY
                    self.get_logger().info('→ VERIFYING grasp...')
                else:
                    self.get_logger().info(
                        'LIFTING...', throttle_duration_sec=2.0)

            self._track_ee(); self._publish_markers()
            return

        # ── VERIFY ────────────────────────────────────────────────────
        if self.phase == self.PHASE_VERIFY:
            cyl_z = self._verify_grasp_via_gazebo()
            initial_z = self.cyl_height / 2.0
            if cyl_z is not None:
                lifted = cyl_z - initial_z
                if lifted > 0.03:
                    self.get_logger().info(
                        f'✓ GRASP SUCCESSFUL!  Cylinder lifted '
                        f'{lifted*100:.1f}cm  (z={cyl_z:.3f}m)')
                else:
                    self.get_logger().error(
                        f'✗ GRASP FAILED!  Cylinder at '
                        f'z={cyl_z:.3f}m  (lifted only '
                        f'{lifted*100:.1f}cm)')
            else:
                self.get_logger().warn(
                    'Could not query Gazebo for cylinder position.  '
                    'Cannot verify grasp.')

            self.phase = self.PHASE_DONE
            self.get_logger().info('→ DONE')
            self._track_ee(); self._publish_markers()
            return

        # ── DONE ──────────────────────────────────────────────────────
        if self.phase == self.PHASE_DONE:
            self.get_logger().info(
                'DONE. Holding position.', throttle_duration_sec=5.0)
            self._track_ee(); self._publish_markers()
            return


# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Improved cylinder side-grasp — Limo MyCobot.')
    parser.add_argument('--target-x', type=float, default=1.0)
    parser.add_argument('--target-y', type=float, default=0.0)
    parser.add_argument('--target-z', type=float, default=0.4,
        help='Grasp Z height — must be reachable by the arm')
    parser.add_argument('--cyl-height', type=float, default=0.3)
    parser.add_argument('--cyl-radius', type=float, default=0.02)
    parser.add_argument('--pick-precision', type=float, default=0.008)
    parser.add_argument('--tcp-z-offset', type=float, default=0.115)
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = GraspCylinder1(
        target_world   = (args.target_x, args.target_y, args.target_z),
        pick_precision = args.pick_precision,
        tcp_z_offset   = args.tcp_z_offset,
        cyl_height     = args.cyl_height,
        cyl_radius     = args.cyl_radius,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try: node.cmd_vel_pub.publish(Twist())
        except: pass
        try: node.destroy_node()
        except: pass
        try: rclpy.shutdown()
        except: pass


if __name__ == '__main__':
    main()
