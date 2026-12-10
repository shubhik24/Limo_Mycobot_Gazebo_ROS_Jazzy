#!/usr/bin/env python3
"""
Cylinder Side-Grasp Controller for Limo + MyCobot with Parallel Gripper.

The gripper approaches the cylinder HORIZONTALLY from the side, aligning
the fingers perpendicular to the cylinder's vertical axis.  Uses a full
6-DOF IK solver (position + orientation) so the arm physically rotates
the gripper into the correct side-grasp pose.

Usage:
    ros2 run limo_gazebo_sim grasp_cylinder.py \\
        --target-x 1.0 --target-y 0.0 --target-z 0.3

    Optional:
        --cyl-radius       <m>   cylinder radius for viz  (default 0.02)
        --pick-precision   <m>   gripper-close threshold  (default 0.008)
        --tcp-z-offset     <m>   grasp-centre Z above flange (default 0.112)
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
import tf2_ros
from nav_msgs.msg import Odometry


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
    # 0. base_footprint to joint1 — 90° yaw to match physical arm mounting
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
# 6-DOF IK solver  (position + orientation via DLS)
# ═══════════════════════════════════════════════════════════════════════
class SixDofIK:
    """
    Full 6-DOF IK: drives the TCP to a desired position AND orientation.
    Uses a damped least-squares (DLS) approach with the full 6×6 Jacobian.
    Includes a position-first warm-start strategy and multi-seed fallback.
    """

    def __init__(self, chain, damping=0.02, max_iter=800, eps_pos=1e-3, eps_rot=0.1):
        self.chain      = chain
        self.n          = chain.getNrOfJoints()
        self.fk         = PyKDL.ChainFkSolverPos_recursive(chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(chain)
        self.damping    = damping
        self.max_iter   = max_iter
        self.eps_pos    = eps_pos
        self.eps_rot    = eps_rot

    def _qa(self, q):
        qa = PyKDL.JntArray(self.n)
        for i in range(self.n): qa[i] = float(q[i])
        return qa

    def _clamp(self, q):
        return [float(np.clip(q[i], JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
                for i in range(self.n)]

    def forward(self, q):
        f = PyKDL.Frame()
        self.fk.JntToCart(self._qa(q), f)
        return f

    def _random_seed(self):
        """Generate a random seed within joint limits."""
        return [float(np.random.uniform(lo, hi)) for lo, hi in JOINT_LIMITS]

    def solve_pos_only(self, target_pos, q_seed, max_iter=300):
        """
        Position-only 3-DOF IK (ignores orientation).
        Uses only the top 3 rows of the Jacobian.
        Returns (joint_angles, pos_err) or (None, pos_err).
        """
        q   = self._qa(q_seed)
        lam = self.damping

        for _ in range(max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            dp = np.array([target_pos[i] - f.p[i] for i in range(3)])
            e_pos = np.linalg.norm(dp)
            if e_pos < 1e-3:
                return self._clamp([q[i] for i in range(self.n)]), e_pos

            jac = PyKDL.Jacobian(self.n)
            self.jac_solver.JntToJac(q, jac)
            J3 = np.zeros((3, self.n))
            for r in range(3):
                for c in range(self.n):
                    J3[r, c] = jac[r, c]

            JJT = J3 @ J3.T + (lam**2) * np.eye(3)
            dq  = J3.T @ np.linalg.solve(JJT, dp)
            md  = np.max(np.abs(dq))
            if md > 0.2: dq *= 0.2 / md
            for i in range(self.n):
                q[i] = float(np.clip(q[i] + dq[i],
                                      JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))

        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        e_f = np.linalg.norm([target_pos[i] - f.p[i] for i in range(3)])
        if e_f < 0.005:
            return self._clamp([q[i] for i in range(self.n)]), e_f
        return None, e_f

    def solve(self, target_frame: PyKDL.Frame, q_seed, w_pos=1.0, w_rot=0.3):
        """
        Solve IK for a full 6-DOF target (position + orientation), relaxing the
        rotation around the base Z axis (yaw) to resolve joint offsets.
        Returns (joint_angles, pos_err, rot_err) or (None, pos_err, rot_err).
        """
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

            # Relax rotation around the vertical base Z-axis (yaw)
            dr[2] = 0.0

            e_pos = np.linalg.norm(dp)
            e_rot = np.linalg.norm(dr)

            if e_pos < self.eps_pos and e_rot < self.eps_rot:
                return self._clamp([q[i] for i in range(self.n)]), e_pos, e_rot

            e = np.concatenate([dp, dr])
            jac = PyKDL.Jacobian(self.n)
            self.jac_solver.JntToJac(q, jac)
            J = np.zeros((6, self.n))
            for r in range(6):
                for c in range(self.n):
                    J[r, c] = jac[r, c]

            Jw  = W @ J
            ew  = W @ e
            
            # Primary task (reach the target)
            JJT = Jw @ Jw.T + (lam**2) * np.eye(6)
            J_pinv = Jw.T @ np.linalg.solve(JJT, np.eye(6))
            dq_primary  = J_pinv @ ew

            # Secondary task (stay near comfortable reference pose)
            # A good upright reference pose for mycobot:
            q_ref = np.array([0.0, 0.0, 0.0, 0.0, -math.pi/2, 0.0])
            
            # How strongly to pull toward reference (null-space gain)
            k_null = 0.5 
            dq_null_desired = k_null * (q_ref - np.array([q[i] for i in range(self.n)]))
            
            # Null space projection matrix: N = I - J_pinv * J
            N = np.eye(self.n) - J_pinv @ Jw
            dq_null = N @ dq_null_desired
            
            # Combine primary and secondary tasks
            dq = dq_primary + dq_null

            md = np.max(np.abs(dq))
            if md > 0.15: dq *= 0.15 / md

            for i in range(self.n):
                q[i] = float(np.clip(q[i] + dq[i],
                                      JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))

        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        dp_f = np.array([target_frame.p[i] - f.p[i] for i in range(3)])
        Rd_f = target_frame.M * f.M.Inverse()
        a_f  = Rd_f.GetRotAngle()
        dr_f = np.array([a_f[1][i] * a_f[0] for i in range(3)])
        
        # Relax rotation around base Z-axis for validation
        dr_f[2] = 0.0
        
        e_pos_f = np.linalg.norm(dp_f)
        e_rot_f = np.linalg.norm(dr_f)

        if e_pos_f < 0.01 and e_rot_f < 0.3:
            return self._clamp([q[i] for i in range(self.n)]), e_pos_f, e_rot_f
        return None, e_pos_f, e_rot_f

    def solve_with_warmstart(self, target_frame: PyKDL.Frame, q_seed,
                              w_pos=1.0, w_rot=0.5):
        """
        Two-phase IK: first solve position-only to get a good seed near
        the target, then refine with full 6-DOF (relaxed vertical yaw).
        Falls back to multiple random seeds if the primary seed fails,
        selecting the solution closest to q_seed to ensure continuous motion.
        """
        target_pos = [target_frame.p[i] for i in range(3)]

        # Try the primary seed first
        pos_sol, pos_err = self.solve_pos_only(target_pos, q_seed)
        if pos_sol is not None:
            sol, e_pos, e_rot = self.solve(target_frame, pos_sol, w_pos, w_rot)
            if sol is not None:
                return sol, e_pos, e_rot

        # Fallback to random seeds
        seeds = [self._random_seed() for _ in range(30)]
        valid_sols = []
        for seed in seeds:
            pos_sol, pos_err = self.solve_pos_only(target_pos, seed)
            if pos_sol is None:
                continue
            sol, e_pos, e_rot = self.solve(target_frame, pos_sol, w_pos, w_rot)
            if sol is not None:
                valid_sols.append((sol, e_pos, e_rot))

        if valid_sols:
            # Select solution closest to current joint seed (q_seed)
            best_sol = None
            best_dist = float('inf')
            for sol, e_pos, e_rot in valid_sols:
                dist = sum((sol[i] - q_seed[i])**2 for i in range(self.n))
                if dist < best_dist:
                    best_dist = dist
                    best_sol = (sol, e_pos, e_rot)
            return best_sol

        return None, float('inf'), float('inf')


# ═══════════════════════════════════════════════════════════════════════
# Compute the desired TCP frame for a horizontal side-grasp
# ═══════════════════════════════════════════════════════════════════════
def compute_side_grasp_frame(grasp_pos_arm, approach_angle, current_rot=None):
    """
    Build a PyKDL.Frame for the TCP where the gripper fingers open
    HORIZONTALLY to wrap around a VERTICAL cylinder.

    approach_angle: atan2(ly, lx) from arm base to cylinder, in arm frame.
    current_rot: Optional PyKDL.Rotation of the current TCP. If provided,
                 the function will choose between (+X, +Y) and (-X, -Y) 
                 orientations to minimize unnecessary 180-degree wrist twists.
    """
    ca = math.cos(approach_angle)
    sa = math.sin(approach_angle)

    # Z_tcp: approach direction (horizontal, toward cylinder)
    Zx, Zy, Zz = ca, sa, 0.0
    
    # Base orientation (Option 1)
    Xx1, Xy1, Xz1 = -sa, ca, 0.0
    Yx1, Yy1, Yz1 = 0.0, 0.0, 1.0
    rot1 = PyKDL.Rotation(Xx1, Yx1, Zx,  Xy1, Yy1, Zy,  Xz1, Yz1, Zz)

    # Flipped orientation (Option 2): 180 deg around Z
    # Gripper is symmetric, so fingers opening along -X instead of +X is identical
    Xx2, Xy2, Xz2 = sa, -ca, 0.0   # -Xx1, -Xy1
    Yx2, Yy2, Yz2 = 0.0, 0.0, -1.0 # -Yx1, -Yy1, -Yz1
    rot2 = PyKDL.Rotation(Xx2, Yx2, Zx,  Xy2, Yy2, Zy,  Xz2, Yz2, Zz)

    best_rot = rot1
    if current_rot is not None:
        # Choose the rotation that is closest to current to avoid 180 flip
        err1 = abs((rot1 * current_rot.Inverse()).GetRotAngle()[0])
        err2 = abs((rot2 * current_rot.Inverse()).GetRotAngle()[0])
        if err2 < err1:
            best_rot = rot2

    pos = PyKDL.Vector(grasp_pos_arm[0], grasp_pos_arm[1], grasp_pos_arm[2])
    return PyKDL.Frame(best_rot, pos)


# ═══════════════════════════════════════════════════════════════════════
# Main Node
# ═══════════════════════════════════════════════════════════════════════
class GraspCylinder(Node):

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
    PHASE_APPROACH     = 6   # move to pre-grasp standoff
    PHASE_REACH        = 7   # close final distance into grasp
    PHASE_GRIP_CLOSE   = 8
    PHASE_HOLD         = 9
    PHASE_LIFT         = 10

    # How far (m) OUTSIDE the cylinder the pre-grasp point sits
    APPROACH_STANDOFF  = 0.06

    PHASE_NAMES = [
        'WAIT', 'PLAN', 'ROTATE→', 'DRIVE', 'ALIGN',
        'OPEN', 'APPROACH', 'SIDE-REACH', 'CLOSING', 'HOLD', 'LIFT'
    ]

    def __init__(self, target_world, pick_precision=0.008,
                 tcp_z_offset=0.115, cyl_height=0.3, cyl_radius=0.02):
        super().__init__('grasp_cylinder',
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
            f'Cylinder side-grasp target: ({target_world[0]:.3f}, '
            f'{target_world[1]:.3f}, {target_world[2]:.3f}) | '
            f'h={self.cyl_height:.2f}m r={cyl_radius:.3f}m | '
            f'precision={pick_precision*1e3:.0f}mm')

        # Automatically spawn the cylinder into Gazebo
        self._spawn_gazebo_cylinder()

        # 6-DOF IK engine
        self.ik = SixDofIK(build_mycobot_chain(tcp_z_offset))

        # State
        self.phase          = self.PHASE_WAIT_ODOM
        self.odom_received  = False
        self.base_x = self.base_y = self.base_theta = 0.0
        self.last_sol       = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.ee_trail_world = []
        self.base_trail     = []
        self.opt_bx = self.opt_by = self.opt_bth = self.opt_manip = 0.0
        self.candidate_poses = []
        self.current_ee_err_mm = float('inf')
        self.current_rot_err_deg = float('inf')
        self.gripper_closed      = False
        self.grip_sent           = False
        self.actual_grip_pos     = 0.15   # updated live from /joint_states
        self.commanded_grip_pos  = 0.15   # set when _close_gripper() is called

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

    # ── helpers ───────────────────────────────────────────────────────
    def _spawn_gazebo_cylinder(self):
        # Delete existing if any
        subprocess.run(['ros2', 'run', 'ros_gz_sim', 'delete', '-name', 'target_cylinder'], 
                       capture_output=True)
        # Spawn new cylinder standing on the ground (Z = height/2)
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
        subprocess.Popen(['ros2', 'run', 'ros_gz_sim', 'create', 
                          '-name', 'target_cylinder', 
                          '-x', str(self.target_world[0]),
                          '-y', str(self.target_world[1]),
                          '-z', str(self.cyl_height/2.0),
                          '-string', sdf])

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
        approach_angle = math.atan2(ly, lx)
        return lx, ly, lz, approach_angle

    @staticmethod
    def _wrap(a):
        while a >  math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a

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
        # Store the live actual gripper joint position for grasp verification
        self.actual_grip_pos = drv
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        for name, _, mult in MIMIC_JOINTS:
            js.name.append(name)
            js.position.append(drv * mult)
        self.mimic_js_pub.publish(js)

    def _send_gripper(self, pos, dur=2.0):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_controller']
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1)*1e9))
        traj.points.append(pt)
        self.grip_pub.publish(traj)

    def _open_gripper(self):  self._send_gripper(0.15, 1.5)

    def _close_gripper(self):
        """
        Calculates the required joint angle for the given cylinder diameter.
        Gripper controller range: -0.7 (closed, 0m gap) to 0.15 (fully open, ~0.08m gap).
        We calculate the angle for the cylinder diameter, minus 1mm for a firm physical grip.
        """
        max_gap = 0.08
        target_gap = (self.cyl_radius * 2.0) - 0.001  # 1.0mm tighter for physics normal force
        target_gap = max(0.0, min(max_gap, target_gap))
        
        # Linear interpolation: q = (gap / max_gap) * 0.85 - 0.7
        target_q = (target_gap / max_gap) * 0.85 - 0.7
        self.commanded_grip_pos = target_q   # record for later comparison
        
        self.get_logger().info(f'Closing gripper to gap {target_gap*1000:.1f}mm (joint={target_q:.3f})')
        self._send_gripper(target_q, 2.0)

    # ── Optimal base pose search ─────────────────────────────────────
    def _find_optimal_base_pose(self):
        tx, ty, tz = self.target_world
        bx0, by0   = self.base_x, self.base_y

        r_min, r_max, r_steps, th_steps = 0.14, 0.28, 4, 24
        best_score = -float('inf')
        best_pose  = (bx0, by0, self.base_theta)
        best_manip = 0.0
        candidates = []

        for ri in range(r_steps):
            r = r_min + (r_max - r_min)*ri / max(r_steps - 1, 1)
            for ti in range(th_steps):
                angle = 2*math.pi*ti/th_steps
                cbx   = tx - r*math.cos(angle)
                cby   = ty - r*math.sin(angle)
                cbth  = math.atan2(ty - cby, tx - cbx)

                # Target in arm frame at this candidate base
                dx, dy = tx - cbx, ty - cby
                c, s   = math.cos(-cbth), math.sin(-cbth)
                lx, ly = c*dx - s*dy, s*dx + c*dy

                # Approach angle in arm frame: the horizontal direction
                # from arm base to the cylinder center
                approach_angle = math.atan2(ly, lx)

                # Build the desired side-grasp frame in arm coords
                grasp_pos = (lx, ly, tz)
                target_frame = compute_side_grasp_frame(grasp_pos, approach_angle)

                sol, e_pos, e_rot = self.ik.solve(
                    target_frame, [-1.57079633] + [0.0]*(self.N_JOINTS - 1), w_pos=1.0, w_rot=0.3)

                if sol is None:
                    candidates.append((cbx, cby, cbth, 0.0, False))
                    continue

                # Use position error as quality metric (lower = better)
                dist = math.hypot(cbx - bx0, cby - by0)
                quality = 1.0 / (e_pos + 0.001) - 0.3*(dist / 3.0)
                candidates.append((cbx, cby, cbth, quality, True))
                if quality > best_score:
                    best_score = quality
                    best_pose  = (cbx, cby, cbth)
                    best_manip = quality

        self.candidate_poses = candidates
        self.opt_bx, self.opt_by, self.opt_bth = best_pose
        self.opt_manip = best_manip
        self.get_logger().info(
            f'Optimal base: ({self.opt_bx:.3f}, {self.opt_by:.3f}) '
            f'heading {math.degrees(self.opt_bth):.1f}°')

    # ── EE tracking ──────────────────────────────────────────────────
    def _track_ee(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                'base_footprint', 'joint6_flange', rclpy.time.Time())
            lx = tf.transform.translation.x
            ly = tf.transform.translation.y
            lz = tf.transform.translation.z
            qx, qy, qz, qw = (tf.transform.rotation.x, tf.transform.rotation.y,
                                tf.transform.rotation.z, tf.transform.rotation.w)
            # TCP offset in world via flange quaternion
            tx_l = 2*(qx*qz + qw*qy) * self.tcp_z_offset
            ty_l = 2*(qy*qz - qw*qx) * self.tcp_z_offset
            tz_l = (1 - 2*(qx*qx + qy*qy)) * self.tcp_z_offset
            wx, wy, wz = self._base_to_world(lx+tx_l, ly+ty_l, lz+tz_l)
            self.ee_trail_world.append((wx, wy, wz))
            if len(self.ee_trail_world) > 1000: self.ee_trail_world.pop(0)
            tx2, ty2, tz2 = self.target_world
            return math.sqrt((wx-tx2)**2 + (wy-ty2)**2 + (wz-tz2)**2)
        except Exception:
            return float('inf')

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

        # 1. Cylinder target
        cyl = mk('cylinder_target', 0, Marker.CYLINDER)
        cyl.scale.x = cyl.scale.y = self.cyl_radius * 2
        cyl.scale.z = self.cyl_height
        cyl.color   = ColorRGBA(r=0.1, g=0.9, b=0.2, a=0.7)
        
        if self.phase >= self.PHASE_LIFT and self.ee_trail_world:
            # Lift the cylinder marker along with the TCP
            ex, ey, ez = self.ee_trail_world[-1]
            cyl.pose.position = Point(x=ex, y=ey, z=ez + (self.cyl_height / 2.0 - tz))
        else:
            # Place the cylinder so its base is exactly on the ground:
            cyl.pose.position = Point(x=tx, y=ty, z=self.cyl_height / 2.0)
            
        ma.markers.append(cyl)

        # 2. Grasp point (white sphere)
        gp = mk('grasp_point', 0, Marker.SPHERE)
        gp.scale.x = gp.scale.y = gp.scale.z = 0.015
        gp.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        gp.pose.position = Point(x=tx, y=ty, z=tz)
        ma.markers.append(gp)

        # 3. Approach arrow (showing the horizontal grasp direction)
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
            opt.pose.position = Point(x=self.opt_bx, y=self.opt_by, z=0.003)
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
        info.pose.position = Point(x=tx, y=ty, z=tz + self.cyl_height/2 + 0.1)
        err_str = f'{self.current_ee_err_mm:.1f}mm' if self.current_ee_err_mm < 9999 else '–'
        rot_str = f'{self.current_rot_err_deg:.1f}°' if self.current_rot_err_deg < 9999 else '–'
        info.text = (f'{self.PHASE_NAMES[self.phase]} | pos: {err_str} '
                     f'rot: {rot_str}')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    # ═══════════════════════════════════════════════════════════════════
    # CONTROL LOOP
    # ═══════════════════════════════════════════════════════════════════
    def control_loop(self):
        if self.phase == self.PHASE_WAIT_ODOM:
            if self.odom_received:
                self.get_logger().info(
                    f'Odom ready at ({self.base_x:.3f}, {self.base_y:.3f})')
                
                # Rotate the physical arm 90 degrees to match the forward direction.
                # This guarantees the 2-phase IK solver's position-only stage will not
                # get stuck in singularities trying to reach forward.
                traj = JointTrajectory()
                traj.joint_names = self.JOINT_NAMES
                pt = JointTrajectoryPoint()
                pt.positions = self.last_sol
                pt.time_from_start = Duration(sec=2, nanosec=0)
                traj.points.append(pt)
                self.arm_pub.publish(traj)
                
                self.phase = self.PHASE_PLAN
            return

        self.base_trail.append((self.base_x, self.base_y))
        if len(self.base_trail) > 2000: self.base_trail.pop(0)

        # PLAN
        if self.phase == self.PHASE_PLAN:
            self._find_optimal_base_pose()
            self.phase = self.PHASE_ROTATE_TO
            self.get_logger().info('→ ROTATE_TO')
            return

        # ROTATE TO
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

        # DRIVE
        if self.phase == self.PHASE_DRIVE:
            dist = math.hypot(self.opt_bx-self.base_x, self.opt_by-self.base_y)
            if dist < 0.02:
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_ROTATE_FINAL
                self.get_logger().info('→ ROTATE_FINAL')
            else:
                hd  = math.atan2(self.opt_by-self.base_y, self.opt_bx-self.base_x)
                err = self._wrap(hd - self.base_theta)
                tw  = Twist()
                tw.linear.x  = min(0.15, 0.8*dist)
                tw.angular.z = max(min(2.0*err, 0.8), -0.8)
                self.cmd_vel_pub.publish(tw)
            self._track_ee(); self._publish_markers(); return

        # ROTATE_FINAL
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

        # OPEN GRIPPER
        if self.phase == self.PHASE_OPEN_GRIPPER:
            self._open_gripper()
            self.get_logger().info('Gripper OPEN → APPROACH')
            self.phase = self.PHASE_APPROACH
            return

        # APPROACH — move to a standoff point OUTSIDE the cylinder
        if self.phase == self.PHASE_APPROACH:
            lx, ly, gz, aa = self._get_arm_grasp_geometry()
            # Pre-grasp point: back off along the approach direction
            ca, sa = math.cos(aa), math.sin(aa)
            pre_x = lx - ca * self.APPROACH_STANDOFF
            pre_y = ly - sa * self.APPROACH_STANDOFF
            pre_pos = (pre_x, pre_y, gz)
            
            # Pass current rotation so the frame doesn't flip 180 deg
            current_f = self.ik.forward(self.last_sol)
            target_frame = compute_side_grasp_frame(pre_pos, aa, current_rot=current_f.M)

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

                # Consider approach done when IK converged well
                if e_pos < 0.003 and e_rot < 0.15:
                    self.phase = self.PHASE_REACH
                    self.get_logger().info('→ SIDE-REACH (closing final distance)')
            else:
                self.get_logger().warn(
                    f'APPROACH IK failed (pos={e_pos*1e3:.1f}mm)',
                    throttle_duration_sec=1.0)

            self.cmd_vel_pub.publish(Twist())
            self._publish_markers(); return

        # REACH — close the final distance into the grasp point
        if self.phase == self.PHASE_REACH:
            lx, ly, gz, aa = self._get_arm_grasp_geometry()
            grasp_pos = (lx, ly, gz)
            
            # Pass current rotation so the frame doesn't flip 180 deg
            current_f = self.ik.forward(self.last_sol)
            target_frame = compute_side_grasp_frame(grasp_pos, aa, current_rot=current_f.M)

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
                self.current_ee_err_mm = ee_dist * 1000
                self.current_rot_err_deg = math.degrees(e_rot)

                self.get_logger().info(
                    f'SIDE-REACH: pos={e_pos*1e3:.1f}mm  '
                    f'rot={math.degrees(e_rot):.1f}°  '
                    f'TCP_world={self.current_ee_err_mm:.1f}mm',
                    throttle_duration_sec=0.5)

                if ee_dist < self.pick_precision:
                    self.phase = self.PHASE_GRIP_CLOSE
                    self.get_logger().info(
                        f'✓ TCP within {self.pick_precision*1e3:.0f}mm → CLOSING')
            else:
                self.get_logger().warn(
                    f'REACH IK failed (pos={e_pos*1e3:.1f}mm)',
                    throttle_duration_sec=1.0)
                self._track_ee()

            self.cmd_vel_pub.publish(Twist())
            self._publish_markers(); return

        # GRIP CLOSE
        if self.phase == self.PHASE_GRIP_CLOSE:
            if not self.grip_sent:
                self._close_gripper()
                self.grip_sent = True
                self.gripper_closed = True
                self.get_logger().info('Gripper CLOSE → HOLD')
                self.phase = self.PHASE_HOLD
            self._track_ee(); self._publish_markers(); return

        # HOLD wait briefly then lift
        if self.phase == self.PHASE_HOLD:
            if not hasattr(self, 'hold_start_time'):
                self.hold_start_time = self.get_clock().now()
                self.grasp_reported  = False

            elapsed = (self.get_clock().now() - self.hold_start_time).nanoseconds / 1e9

            # After 1 s the gripper has finished moving — report its status once
            if elapsed > 1.0 and not self.grasp_reported:
                self.grasp_reported = True
                max_gap = 0.08
                actual_gap_m  = (self.actual_grip_pos + 0.7) / 0.85 * max_gap
                cmd_gap_m     = (self.commanded_grip_pos + 0.7) / 0.85 * max_gap
                stall_mm      = (actual_gap_m - cmd_gap_m) * 1000.0

                # Gripper state string
                if self.actual_grip_pos > 0.10:
                    state_str = 'OPEN'
                elif self.actual_grip_pos < -0.60:
                    state_str = 'FULLY CLOSED'
                else:
                    state_str = 'PARTIALLY CLOSED'

                self.get_logger().info(
                    f'\n'
                    f'╔══════════════════════════════════════════╗\n'
                    f'║         GRIPPER STATUS REPORT            ║\n'
                    f'╠══════════════════════════════════════════╣\n'
                    f'║  State      : {state_str:<27}║\n'
                    f'║  Joint pos  : {self.actual_grip_pos:+.4f} rad (cmd {self.commanded_grip_pos:+.4f})║\n'
                    f'║  Finger gap : {actual_gap_m*1000:6.1f} mm   (cmd {cmd_gap_m*1000:.1f} mm)    ║\n'
                    f'║  Stall δ    : {stall_mm:6.1f} mm                       ║'
                )

                # Grasp success = fingers stalled significantly before reaching target
                # (meaning an object is blocking them)
                # Threshold: >3 mm stall means something was grabbed
                if stall_mm > 3.0:
                    self.get_logger().info(
                        f'║  Grasp      : ✓ SUCCESS  (fingers stalled {stall_mm:.1f}mm early)\n'
                        f'╚══════════════════════════════════════════╝'
                    )
                else:
                    self.get_logger().error(
                        f'║  Grasp      : ✗ FAILED   (fingers met air, stall only {stall_mm:.1f}mm)\n'
                        f'╚══════════════════════════════════════════╝'
                    )

            if elapsed > 1.5:
                self.phase = self.PHASE_LIFT
                self.get_logger().info('→ LIFTING')
            self._track_ee()
            self._publish_markers(); return

        # LIFT — move TCP straight up to prove physical grasp
        if self.phase == self.PHASE_LIFT:
            if not hasattr(self, 'lift_sent'):
                lx, ly, gz, aa = self._get_arm_grasp_geometry()
                
                # Multi-waypoint interpolated lift trajectory
                sol_list = []
                cur_sol = self.last_sol
                steps = 10
                
                for i in range(1, steps + 1):
                    z_inc = (0.15 * i) / steps
                    lift_pos = (lx, ly, gz + z_inc)
                    
                    current_f = self.ik.forward(cur_sol)
                    target_frame = compute_side_grasp_frame(lift_pos, aa, current_rot=current_f.M)
                    
                    sol, e_pos, e_rot = self.ik.solve_with_warmstart(
                        target_frame, cur_sol, w_pos=1.0, w_rot=0.5)
                        
                    if sol is not None:
                        cur_sol = sol
                        sol_list.append((sol, 3.0 * i / steps))
                    else:
                        self.get_logger().warn(f'LIFT IK failed at waypoint {i}/{steps}')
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
                        pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
                        traj.points.append(pt)
                    self.arm_pub.publish(traj)
                    self.get_logger().info(f'LIFT trajectory sent ({len(sol_list)}/10 waypoints)...')
                    self.lift_sent = True
                else:
                    self.get_logger().warn('LIFT IK completely failed! Arm will not move.')
                    self.lift_sent = True
            else:
                self.get_logger().info('LIFT COMPLETE. Holding...', throttle_duration_sec=2.0)
            
            self._track_ee()
            self._publish_markers(); return



# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Cylinder side-grasp — Limo MyCobot.')
    parser.add_argument('--target-x', type=float, default=1.0)
    parser.add_argument('--target-y', type=float, default=0.0)
    parser.add_argument('--target-z', type=float, default=0.3,
        help='Grasp Z height — must be reachable by the arm')
    parser.add_argument('--cyl-height', type=float, default=0.3)
    parser.add_argument('--cyl-radius', type=float, default=0.02)
    parser.add_argument('--pick-precision', type=float, default=0.008)
    parser.add_argument('--tcp-z-offset', type=float, default=0.115)
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = GraspCylinder(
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
