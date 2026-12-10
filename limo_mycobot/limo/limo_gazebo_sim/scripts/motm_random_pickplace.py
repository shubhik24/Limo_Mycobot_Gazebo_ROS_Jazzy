#!/usr/bin/env python3
"""
Manipulation On-The-Move — Random Pick-and-Place Controller with Obstacle Avoidance.

Drives freely using APF (Artificial Potential Fields) to avoid obstacles.
During the tracking phase, it holds the TCP at the target location while
the base continues to drive towards the next destination.
"""

import argparse, math, time
import numpy as np
import PyKDL

import rclpy, rclpy.executors, rclpy.parameter
from rclpy.node import Node

from geometry_msgs.msg import Twist, Point, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
from builtin_interfaces.msg import Duration

import tf2_ros

try:
    import osqp
    from scipy import sparse
    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False
    from scipy.optimize import minimize as scipy_minimize

# Kinematic constants
JOINT_LIMITS = [
    (-2.88,  2.88),  # j1
    (-2.36,  2.36),  # j2
    (-2.53,  2.53),  # j3
    (-2.88,  2.88),  # j4
    (-2.88,  2.88),  # j5
    (-3.05,  3.05),  # j6
]
MAX_QDOT = [1.5, 1.5, 1.5, 1.5, 1.5, 1.5]
CARRY_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',  'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2', 'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller', 1.0),
]

def build_mycobot_chain(tcp_z_offset: float = 0.082) -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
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

class WholeBodyKinematics:
    def __init__(self, chain: PyKDL.Chain):
        self.chain      = chain
        self.n_arm      = chain.getNrOfJoints()  
        self.n_total    = 2 + self.n_arm          
        self.fk         = PyKDL.ChainFkSolverPos_recursive(chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(chain)

    def _qa(self, q):
        qa = PyKDL.JntArray(self.n_arm)
        for i in range(self.n_arm): qa[i] = float(q[i])
        return qa

    def forward_world(self, q_arm, base_x, base_y, base_theta):
        f = PyKDL.Frame()
        self.fk.JntToCart(self._qa(q_arm), f)
        c, s = math.cos(base_theta), math.sin(base_theta)
        lx, ly, lz = f.p.x(), f.p.y(), f.p.z()
        wx = base_x + c * lx - s * ly
        wy = base_y + s * lx + c * ly
        wz = lz
        R_bw = PyKDL.Rotation.RPY(0, 0, base_theta)
        rot_w = R_bw * f.M
        return np.array([wx, wy, wz]), rot_w

    def jacobian_world(self, q_arm, base_x, base_y, base_theta):
        jac_kdl = PyKDL.Jacobian(self.n_arm)
        self.jac_solver.JntToJac(self._qa(q_arm), jac_kdl)
        J_arm_local = np.zeros((6, self.n_arm))
        for r in range(6):
            for c in range(self.n_arm): J_arm_local[r, c] = jac_kdl[r, c]

        c, s = math.cos(base_theta), math.sin(base_theta)
        R_mat = np.array([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ])

        J_arm_world = np.vstack([R_mat @ J_arm_local[:3, :], R_mat @ J_arm_local[3:, :]])

        pos_w, _ = self.forward_world(q_arm, base_x, base_y, base_theta)
        px = pos_w[0] - base_x
        py = pos_w[1] - base_y

        J_base = np.zeros((6, 2))
        J_base[0, 0] = c
        J_base[1, 0] = s
        J_base[2, 0] = 0.0
        J_base[0, 1] = -py
        J_base[1, 1] =  px
        J_base[2, 1] = 0.0
        J_base[5, 1] = 1.0

        J = np.hstack([J_base, J_arm_world])
        return J

    def manipulability(self, q_arm, base_x, base_y, base_theta):
        J = self.jacobian_world(q_arm, base_x, base_y, base_theta)
        val = float(np.linalg.det(J @ J.T))
        return math.sqrt(max(val, 0.0))

    def manipulability_gradient(self, q_arm, base_x, base_y, base_theta, eps=1e-4):
        grad = np.zeros(self.n_total)
        poses = [
            (base_x + eps*math.cos(base_theta), base_y + eps*math.sin(base_theta), base_theta),  # +v
            (base_x - eps*math.cos(base_theta), base_y - eps*math.sin(base_theta), base_theta),  # -v
            (base_x, base_y, base_theta+eps),   # +ω
            (base_x, base_y, base_theta-eps),   # -ω
        ]
        grad[0] = (self.manipulability(q_arm, *poses[0]) - self.manipulability(q_arm, *poses[1])) / (2*eps)
        grad[1] = (self.manipulability(q_arm, *poses[2]) - self.manipulability(q_arm, *poses[3])) / (2*eps)
        for i in range(self.n_arm):
            qp = list(q_arm); qm = list(q_arm)
            qp[i] += eps; qm[i] -= eps
            grad[2+i] = (self.manipulability(qp, base_x, base_y, base_theta) -
                         self.manipulability(qm, base_x, base_y, base_theta)) / (2*eps)
        grad_norm = np.linalg.norm(grad)
        if grad_norm > 5.0: grad *= 5.0 / grad_norm
        return grad

class QPSolver:
    def __init__(self, n_u=8, w_reg=0.5, w_m=1.5):
        self.n_u = n_u
        self.w_reg = w_reg
        self.w_m = w_m

    def solve(self, J, x_dot_des, u_min, u_max, manip_grad=None):
        n = self.n_u
        P = (J.T @ J) + self.w_reg * np.eye(n)
        q_vec = -(J.T @ x_dot_des)
        if manip_grad is not None: q_vec -= self.w_m * manip_grad
        if HAS_OSQP: return self._solve_osqp(P, q_vec, u_min, u_max)
        else: return self._solve_scipy(P, q_vec, u_min, u_max)

    def _solve_osqp(self, P, q_vec, u_min, u_max):
        n = self.n_u
        A = sparse.eye(n, format='csc')
        P_sparse = sparse.csc_matrix(P)
        solver = osqp.OSQP()
        solver.setup(P_sparse, q_vec, A, u_min, u_max, warm_starting=True, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=200, polish=False)
        result = solver.solve()
        if result.info.status in ['solved', 'solved inaccurate', 'maximum iterations reached']: return result.x
        else:
            print(f"OSQP FAILED: {result.info.status}")
            return np.zeros(self.n_u)

    def _solve_scipy(self, P, q_vec, u_min, u_max):
        n = self.n_u
        def objective(u): return 0.5 * u @ P @ u + q_vec @ u
        def gradient(u): return P @ u + q_vec
        bounds = list(zip(u_min, u_max))
        res = scipy_minimize(objective, np.zeros(n), jac=gradient, method='SLSQP', bounds=bounds, options={'maxiter': 50, 'ftol': 1e-6})
        return res.x if res.success else np.zeros(n)

class MotmRandomPickPlace(Node):
    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_ARM   = 6
    N_TOTAL = 8

    PHASE_WAIT_ODOM      = 0
    PHASE_INIT_DELAY     = 1
    PHASE_APPROACH_PICK  = 2
    PHASE_TRACK_PICK     = 3
    PHASE_HOLD_PICK      = 4
    PHASE_RETRACT_PICK   = 5
    PHASE_APPROACH_PLACE = 6
    PHASE_TRACK_PLACE    = 7
    PHASE_HOLD_PLACE     = 8
    PHASE_RETRACT_PLACE  = 9
    PHASE_DONE           = 10

    PHASE_NAMES = [
        'WAIT_ODOM', 'INIT', 'APPROACH_PICK', 'TRACK_PICK', 'HOLD_PICK',
        'RETRACT_PICK', 'APPROACH_PLACE', 'TRACK_PLACE', 'HOLD_PLACE', 'RETRACT_PLACE', 'DONE'
    ]

    def __init__(self, pick_world, place_world,
                 drive_speed=0.07, tcp_z_offset=0.115, w_m=1.5,
                 lateral_offset=0.25):
        super().__init__('motm_random_pickplace',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time', rclpy.Parameter.Type.BOOL, True),
                         ])
        self.pick_world     = np.array(pick_world, dtype=float)
        self.place_world    = np.array(place_world, dtype=float)
        self.drive_speed    = drive_speed
        self.tcp_z_offset   = tcp_z_offset
        self.w_m            = w_m
        self.lateral_offset = lateral_offset

        self.get_logger().info(
            f'MotM Random | pick={self.pick_world} | place={self.place_world} | '
            f'speed={drive_speed}m/s | offset={lateral_offset}m')

        self.wbk = WholeBodyKinematics(build_mycobot_chain(tcp_z_offset))
        self.qp  = QPSolver(n_u=self.N_TOTAL, w_reg=0.5, w_m=self.w_m)

        # State
        self.phase          = self.PHASE_WAIT_ODOM
        self.odom_received  = False
        self.base_x = self.base_y = self.base_theta = 0.0
        
        self.q_arm          = list(CARRY_POSE)
        self.q_measured     = [0.0] * self.N_ARM
        
        self.gripper_closed = False
        self.grip_sent      = False
        self.object_grasped = False
        
        self.current_manip  = 0.0
        self.ee_trail_world = []
        self.base_trail     = []
        self.current_ee_err = float('inf')
        
        # Log manipulability
        self.manip_log = []
        self.time_log = []
        self.start_time = None

        self.closest_obstacle_dist  = float('inf')
        self.closest_obstacle_angle = 0.0
        
        self.dt = 0.05
        self.dt_ns = int(self.dt * 1e9)

        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub     = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub    = self.create_publisher(JointTrajectory, '/mycobot_gripper_controller/joint_trajectory', 10)
        self.marker_pub  = self.create_publisher(MarkerArray, '/motm_markers', 10)
        self.mimic_js_pub = self.create_publisher(JointState, '/joint_states_mimic_fix', 10)

        # TF
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer      = tf2_ros.Buffer()
        self.tf_listener    = tf2_ros.TransformListener(self.tf_buffer, self)

        # Subscribers
        self.odom_sub = self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self._joint_state_cb, 10)
        self.scan_sub = self.create_subscription(LaserScan, '/limo/scan', self._scan_cb, 10)

        self.timer = self.create_timer(self.dt, self.control_loop)

        # Desired end effector rotation (grasping from side/top)
        R_target_in_fw = PyKDL.Rotation.RPY(math.radians(180), 0, 0)
        R_base_footprint_to_fw = PyKDL.Rotation.RPY(0, 0, 1.57079633)
        self.R_target_bf = R_base_footprint_to_fw * R_target_in_fw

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
            current_q = []
            for name in self.JOINT_NAMES:
                idx = msg.name.index(name)
                current_q.append(msg.position[idx])
            self.q_measured = current_q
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
        min_dist = float('inf')
        min_angle = 0.0
        for i, r in enumerate(msg.ranges):
            if msg.range_min < r < msg.range_max:
                angle = msg.angle_min + i * msg.angle_increment
                obs_x = self.base_x + r * math.cos(self.base_theta + angle)
                obs_y = self.base_y + r * math.sin(self.base_theta + angle)
                
                # Ignore points near the pick and place targets so they aren't treated as obstacles
                if math.hypot(obs_x - self.pick_world[0], obs_y - self.pick_world[1]) < 0.3:
                    continue
                if math.hypot(obs_x - self.place_world[0], obs_y - self.place_world[1]) < 0.3:
                    continue
                    
                if r < min_dist:
                    min_dist = r
                    min_angle = angle
                    
        self.closest_obstacle_dist  = min_dist
        self.closest_obstacle_angle = min_angle

    @staticmethod
    def _wrap(a):
        while a >  math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a

    def _send_gripper(self, pos, dur=1.5):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_controller']
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9))
        traj.points.append(pt)
        self.grip_pub.publish(traj)

    def _open_gripper(self):  self._send_gripper(0.15)
    def _close_gripper(self): self._send_gripper(-0.45)

    def _send_arm(self, positions, duration_ns=80_000_000):
        traj = JointTrajectory()
        traj.joint_names = self.JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = list(positions)
        pt.time_from_start = Duration(sec=0, nanosec=duration_ns)
        traj.points.append(pt)
        self.arm_pub.publish(traj)
        
    def _stop(self):
        self.cmd_vel_pub.publish(Twist())

    def _publish_markers(self, target_pos, target_heading, approach_wp):
        ma = MarkerArray()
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

        ma.markers.append(sphere('pick',  0, px, py, pz, 0.0,1.0,0.2,1.0))
        ma.markers.append(sphere('place', 0, plx,ply,plz,0.2,0.4,1.0,1.0))
        
        if approach_wp is not None:
            ma.markers.append(sphere('approach', 0, approach_wp[0], approach_wp[1], 0.05, 1.0,0.5,0.0,1.0, s=0.06))

        if len(self.base_trail) > 1:
            bt = mk('base_trail', 0, Marker.LINE_STRIP)
            bt.scale.x = 0.006
            bt.color = ColorRGBA(r=0.3,g=0.5,b=1.0,a=0.8)
            for bx, by in self.base_trail:
                bt.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(bt)

        if len(self.ee_trail_world) > 1:
            et = mk('ee_trail', 0, Marker.LINE_STRIP)
            et.scale.x = 0.004
            et.color = ColorRGBA(r=0.3,g=1.0,b=0.0,a=0.9)
            for ex, ey, ez in self.ee_trail_world:
                et.points.append(Point(x=ex, y=ey, z=ez))
            ma.markers.append(et)

        if self.ee_trail_world:
            ex, ey, ez = self.ee_trail_world[-1]
            ee = mk('tcp', 0, Marker.SPHERE)
            ee.scale.x = ee.scale.y = ee.scale.z = 0.018
            ee.color = (ColorRGBA(r=0.0,g=1.0,b=1.0,a=1.0)
                        if self.gripper_closed else ColorRGBA(r=1.0,g=1.0,b=0.0,a=1.0))
            ee.pose.position = Point(x=ex, y=ey, z=ez)
            ma.markers.append(ee)

        info = mk('info', 0, Marker.TEXT_VIEW_FACING)
        info.scale.z = 0.04
        info.color = ColorRGBA(r=1.0,g=1.0,b=1.0,a=1.0)
        info.pose.position = Point(x=self.base_x, y=self.base_y, z=0.5)
        err_s = f'{self.current_ee_err*1e3:.1f}mm' if self.current_ee_err < 9999 else '–'
        info.text = (f'{self.PHASE_NAMES[self.phase]} | '
                     f'TCP={err_s} | μ={self.current_manip:.3f}')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    def _compute_approach_wp(self, target, offset):
        # Calculate approach waypoint: aligned towards place.
        dx = self.place_world[0] - self.pick_world[0]
        dy = self.place_world[1] - self.pick_world[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-3: dx, dy = 1.0, 0.0
        else: dx /= dist; dy /= dist
        
        # Target is always on the LEFT of the lane.
        # Left direction is (-dy, dx).
        # Lane is on the RIGHT of the target, so we subtract offset * left_dir.
        wx = target[0] - (-dy) * offset
        wy = target[1] - dx * offset
        
        return (wx, wy), math.atan2(dy, dx)

    def control_loop(self):
        if self.phase == self.PHASE_WAIT_ODOM:
            if not self.odom_received: return
            self.base_theta_start = self.base_theta
            self.get_logger().info('Odom received. Rotating arm to CARRY_POSE.')
            self._send_arm(CARRY_POSE, duration_ns=2_000_000_000)
            self.phase = self.PHASE_INIT_DELAY
            self.state_start_time = self.get_clock().now()
            return
            
        if self.phase == self.PHASE_INIT_DELAY:
            if (self.get_clock().now() - self.state_start_time).nanoseconds > 2.5e9:
                self._open_gripper()
                self.phase = self.PHASE_APPROACH_PICK
                self.get_logger().info('→ APPROACH_PICK')
            return

        self.base_trail.append((self.base_x, self.base_y))
        if len(self.base_trail) > 1000: self.base_trail.pop(0)

        q_fb = self.q_measured
        
        self.current_manip = self.wbk.manipulability(q_fb, self.base_x, self.base_y, self.base_theta)
        
        if self.phase in [self.PHASE_APPROACH_PICK, self.PHASE_TRACK_PICK, self.PHASE_HOLD_PICK, 
                         self.PHASE_APPROACH_PLACE, self.PHASE_TRACK_PLACE, self.PHASE_HOLD_PLACE,
                         self.PHASE_RETRACT_PICK, self.PHASE_RETRACT_PLACE]:
            if self.start_time is None:
                self.start_time = time.time()
            self.manip_log.append(self.current_manip)
            self.time_log.append(time.time() - self.start_time)
        
        w_steer = 10.0
        w_arm = 0.0
        w_tcp = 0.0
        v_des = self.drive_speed
        
        target_pos = None
        approach_wp = None
        target_heading = self.base_theta
        
        # 1. Determine Goals based on Phase
        if self.phase == self.PHASE_APPROACH_PICK:
            approach_wp, target_heading = self._compute_approach_wp(self.pick_world, self.lateral_offset)
            w_arm = 5.0
            dist_to_target = math.hypot(self.pick_world[0] - self.base_x, self.pick_world[1] - self.base_y)
            if dist_to_target < 0.45:
                self.phase = self.PHASE_TRACK_PICK
                self.get_logger().info('→ TRACK_PICK')
                self.grip_sent = False
                
        elif self.phase == self.PHASE_TRACK_PICK:
            # Base smoothly transitions to approaching Place!
            approach_wp, target_heading = self._compute_approach_wp(self.place_world, self.lateral_offset)
            
            target_pos = self.pick_world
            w_tcp = 20.0
            
            tcp_w, _ = self.wbk.forward_world(q_fb, self.base_x, self.base_y, self.base_theta)
            self.ee_trail_world.append(tcp_w)
            if len(self.ee_trail_world) > 3000: self.ee_trail_world.pop(0)
            
            self.current_ee_err = math.hypot(tcp_w[0] - target_pos[0], tcp_w[1] - target_pos[1])
            
            if self.current_ee_err < 0.035 and not self.grip_sent:
                self._close_gripper()
                self.grip_sent = True
                self.gripper_closed = True
                self.object_grasped = True
                self.get_logger().info('✓ GRASPED on-the-move! -> HOLD_PICK')
                self.state_start_time = self.get_clock().now()
                self.phase = self.PHASE_HOLD_PICK
                
            dist_to_target = math.hypot(self.pick_world[0] - self.base_x, self.pick_world[1] - self.base_y)
            if dist_to_target > 0.46 and not self.grip_sent:
                self.phase = self.PHASE_RETRACT_PICK
                self.state_start_time = self.get_clock().now()
                self.get_logger().info('→ Missed target. RETRACT_PICK')
                
        elif self.phase == self.PHASE_HOLD_PICK:
            approach_wp, target_heading = self._compute_approach_wp(self.place_world, self.lateral_offset)
            
            elapsed = (self.get_clock().now() - self.state_start_time).nanoseconds / 1e9
            # Keep TCP near target while gripper closes.
            target_pos = self.pick_world
            w_tcp = 20.0
            
            if elapsed > 1.5:  # Hold for 1.5s to let gripper close fully
                self.phase = self.PHASE_RETRACT_PICK
                self.state_start_time = self.get_clock().now()
                self.get_logger().info('→ RETRACT_PICK')
                
        elif self.phase == self.PHASE_RETRACT_PICK:
            approach_wp, target_heading = self._compute_approach_wp(self.place_world, self.lateral_offset)
            w_arm = 5.0
            elapsed = (self.get_clock().now() - self.state_start_time).nanoseconds / 1e9
            if elapsed > 2.0:
                self.phase = self.PHASE_APPROACH_PLACE
                self.get_logger().info('→ APPROACH_PLACE')
                
        elif self.phase == self.PHASE_APPROACH_PLACE:
            approach_wp, target_heading = self._compute_approach_wp(self.place_world, self.lateral_offset)
            w_arm = 5.0
            dist_to_target = math.hypot(self.place_world[0] - self.base_x, self.place_world[1] - self.base_y)
            if dist_to_target < 0.45:
                self.phase = self.PHASE_TRACK_PLACE
                self.get_logger().info('→ TRACK_PLACE')
                self.grip_sent = False
                
        elif self.phase == self.PHASE_TRACK_PLACE:
            # Base smoothly transitions to continuing past the Place target!
            approach_wp, target_heading = self._compute_approach_wp(self.place_world, self.lateral_offset)
            dx = math.cos(target_heading) * 1.0
            dy = math.sin(target_heading) * 1.0
            approach_wp = (approach_wp[0] + dx, approach_wp[1] + dy)
            
            target_pos = self.place_world
            w_tcp = 20.0
            
            tcp_w, _ = self.wbk.forward_world(q_fb, self.base_x, self.base_y, self.base_theta)
            self.ee_trail_world.append(tcp_w)
            
            self.current_ee_err = math.hypot(tcp_w[0] - target_pos[0], tcp_w[1] - target_pos[1])
            
            if self.current_ee_err < 0.035 and not self.grip_sent:
                self._open_gripper()
                self.grip_sent = True
                self.gripper_closed = False
                self.object_grasped = False
                self.get_logger().info('✓ PLACED on-the-move! -> HOLD_PLACE')
                self.state_start_time = self.get_clock().now()
                self.phase = self.PHASE_HOLD_PLACE
                
            dist_to_target = math.hypot(self.place_world[0] - self.base_x, self.place_world[1] - self.base_y)
            if dist_to_target > 0.46 and not self.grip_sent:
                self.phase = self.PHASE_RETRACT_PLACE
                self.state_start_time = self.get_clock().now()
                self.get_logger().info('→ Missed target. RETRACT_PLACE')
                
        elif self.phase == self.PHASE_HOLD_PLACE:
            approach_wp, target_heading = self._compute_approach_wp(self.place_world, self.lateral_offset)
            dx = math.cos(target_heading) * 1.0
            dy = math.sin(target_heading) * 1.0
            approach_wp = (approach_wp[0] + dx, approach_wp[1] + dy)
            target_pos = self.place_world
            w_tcp = 20.0
            elapsed = (self.get_clock().now() - self.state_start_time).nanoseconds / 1e9
            if elapsed > 1.5:  # Hold for 1.5s to let gripper open fully
                self.phase = self.PHASE_RETRACT_PLACE
                self.state_start_time = self.get_clock().now()
                self.get_logger().info('→ RETRACT_PLACE')
                
        elif self.phase == self.PHASE_RETRACT_PLACE:
            w_arm = 5.0
            v_des = 0.0
            elapsed = (self.get_clock().now() - self.state_start_time).nanoseconds / 1e9
            if elapsed > 2.0:
                self.phase = self.PHASE_DONE
                self.get_logger().info('→ DONE')
                
        elif self.phase == self.PHASE_DONE:
            self._stop()
            self._publish_markers(None, None, None)
            
            # Plot and save manipulability index
            if len(self.manip_log) > 0:
                import matplotlib.pyplot as plt
                import os
                import datetime
                
                plt.figure(figsize=(10, 6))
                plt.plot(self.time_log, self.manip_log, label='Manipulability (μ)', color='green', linewidth=2)
                plt.xlabel('Time (s)')
                plt.ylabel('Manipulability Index')
                plt.title('Whole-Body Manipulability During Pick and Place Task')
                plt.grid(True)
                plt.legend()
                
                plot_dir = '/home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_gazebo_sim/plots'
                os.makedirs(plot_dir, exist_ok=True)
                
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                base_path = os.path.join(plot_dir, f'manip_obs_avoid_{timestamp}')
                
                plt.savefig(base_path + '.png', format='png', bbox_inches='tight')
                plt.savefig(base_path + '.eps', format='eps', bbox_inches='tight')
                
                # Save to CSV
                import csv
                csv_path = base_path + '.csv'
                with open(csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['time_seconds', 'manipulability_index'])
                    for t, m in zip(self.time_log, self.manip_log):
                        writer.writerow([t, m])
                
                self.get_logger().info(f'Plots saved to {plot_dir} in PNG/EPS format')
                self.get_logger().info(f'Data saved to {csv_path}')
                plt.show(block=False)
                plt.pause(3.0)
                
            raise SystemExit(0)

        # 2. Compute APF Base Forces
        v_attr_x, v_attr_y = 0.0, 0.0
        v_rep_x, v_rep_y = 0.0, 0.0
        
        if approach_wp is not None:
            v_attr_x = 1.0 * (approach_wp[0] - self.base_x)
            v_attr_y = 1.0 * (approach_wp[1] - self.base_y)
            
            # Normalize to v_des
            norm_attr = math.hypot(v_attr_x, v_attr_y)
            if norm_attr > v_des:
                v_attr_x = (v_attr_x / norm_attr) * v_des
                v_attr_y = (v_attr_y / norm_attr) * v_des
                
        d = self.closest_obstacle_dist
        d_max = 0.50
        if 0.0 < d < d_max:
            mag = (1.0/d - 1.0/d_max) * (1.0/(d*d))
            obs_angle_world = self.closest_obstacle_angle + self.base_theta
            
            base_rep_x = -mag * math.cos(obs_angle_world) * 0.015
            base_rep_y = -mag * math.sin(obs_angle_world) * 0.015
            
            v_vortex_x = -base_rep_y * 0.8
            v_vortex_y =  base_rep_x * 0.8
            
            if not hasattr(self, 'vortex_sign'):
                self.vortex_sign = -1.0 if self.closest_obstacle_angle < 0 else 1.0
            if self.closest_obstacle_angle < -0.15: self.vortex_sign = -1.0
            elif self.closest_obstacle_angle > 0.15: self.vortex_sign = 1.0
            
            if self.vortex_sign < 0:
                v_vortex_x = -v_vortex_x
                v_vortex_y = -v_vortex_y
                
            v_rep_x = base_rep_x + v_vortex_x
            v_rep_y = base_rep_y + v_vortex_y
            
            v_rep_norm = math.hypot(v_rep_x, v_rep_y)
            if v_rep_norm > 1.5:
                v_rep_x *= 1.5 / v_rep_norm
                v_rep_y *= 1.5 / v_rep_norm

        v_des_world_x = v_attr_x + v_rep_x
        v_des_world_y = v_attr_y + v_rep_y
        
        speed_des = math.hypot(v_des_world_x, v_des_world_y)
        if speed_des > v_des:
            v_des_world_x *= v_des / speed_des
            v_des_world_y *= v_des / speed_des
            
        if speed_des > 0.01:
            target_theta = math.atan2(v_des_world_y, v_des_world_x)
        else:
            target_theta = target_heading if target_heading is not None else self.base_theta
            
        theta_err = self._wrap(target_theta - self.base_theta)
        omega_des = np.clip(2.5 * theta_err, -0.6, 0.6)
        
        # 3. WBC QP Solver Setup
        J_list = []
        x_dot_list = []
        
        # Steer Task
        J_steer = np.zeros((2, self.N_TOTAL))
        J_steer[0, 0] = 1.0 # v
        J_steer[1, 1] = 1.0 # omega
        x_dot_steer = np.array([speed_des, omega_des])
        
        J_list.append(w_steer * J_steer)
        x_dot_list.append(w_steer * x_dot_steer)
        
        # Arm Retract Task
        if w_arm > 0:
            J_arm = np.zeros((self.N_ARM, self.N_TOTAL))
            J_arm[:, 2:] = np.eye(self.N_ARM)
            q_err = np.array(CARRY_POSE) - np.array(q_fb)
            x_dot_arm = 1.5 * q_err
            J_list.append(w_arm * J_arm)
            x_dot_list.append(w_arm * x_dot_arm)
            
        # TCP Tracking Task
        manip_g = None
        if w_tcp > 0 and target_pos is not None:
            tcp_w, rot_w = self.wbk.forward_world(q_fb, self.base_x, self.base_y, self.base_theta)
            pos_error_tcp = target_pos - tcp_w
            
            # Keep orientation locked to the initial global orientation, not the dynamic base steering
            target_rot_w = PyKDL.Rotation.RPY(0, 0, self.base_theta_start) * self.R_target_bf
            rot_err_kdl = PyKDL.diff(rot_w, target_rot_w)
            rot_error_tcp = np.array([rot_err_kdl.x(), rot_err_kdl.y(), rot_err_kdl.z()])
            
            x_dot_tcp = np.zeros(6)
            x_dot_tcp[:3] = 2.5 * pos_error_tcp
            x_dot_tcp[3:] = 2.5 * rot_error_tcp
            
            v_tcp_lin = np.linalg.norm(x_dot_tcp[:3])
            if v_tcp_lin > 0.25: x_dot_tcp[:3] *= 0.25 / v_tcp_lin
            v_tcp_ang = np.linalg.norm(x_dot_tcp[3:])
            if v_tcp_ang > 1.0: x_dot_tcp[3:] *= 1.0 / v_tcp_ang
            
            J_tcp = self.wbk.jacobian_world(q_fb, self.base_x, self.base_y, self.base_theta)
            J_list.append(w_tcp * J_tcp)
            x_dot_list.append(w_tcp * x_dot_tcp)
            
            manip_g = self.wbk.manipulability_gradient(q_fb, self.base_x, self.base_y, self.base_theta)

        J = np.vstack(J_list)
        x_dot_des = np.concatenate(x_dot_list)
        
        arm_u_min = [-mq for mq in MAX_QDOT]
        arm_u_max = [ mq for mq in MAX_QDOT]
        eps = 0.02 if speed_des > 0 else 0.0
        
        max_omega = 0.6
        
        # Give the QP solver freedom to naturally slow the base if the arm reaches its kinematic limits 
        # only during the critical tracking phases to prevent a mathematical 'primal infeasible' crash
        if self.phase in [self.PHASE_TRACK_PICK, self.PHASE_TRACK_PLACE]:
            u_min = np.array([0.0, -max_omega] + arm_u_min)
            u_max = np.array([self.drive_speed * 1.5, max_omega] + arm_u_max)
        else:
            u_min = np.array([speed_des - eps, -max_omega] + arm_u_min)
            u_max = np.array([speed_des + eps,  max_omega] + arm_u_max)
            
        u = self.qp.solve(J, x_dot_des, u_min, u_max, manip_grad=manip_g)
        
        self.get_logger().info(f"Phase: {self.PHASE_NAMES[self.phase]}, speed_des: {speed_des:.3f}, v: {u[0]:.3f}, w: {u[1]:.3f}, arm_qdot: {u[2:]}")
        tw = Twist()
        tw.linear.x  = float(np.clip(u[0], -0.05, self.drive_speed * 1.5))
        tw.angular.z = float(np.clip(u[1], -0.6, 0.6))
        self.cmd_vel_pub.publish(tw)
        
        qdot = u[2:]
        new_q = []
        for i in range(self.N_ARM):
            qi = float(np.clip(self.q_arm[i] + qdot[i] * self.dt, JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
            new_q.append(qi)
            
        self.q_arm = new_q
        self._send_arm(new_q, duration_ns=self.dt_ns)
        
        self._publish_markers(target_pos, target_heading, approach_wp)

def main():
    parser = argparse.ArgumentParser(description='Random Pick-and-Place with APF and WBC QP.')
    parser.add_argument('--pick-x',  type=float, default=1.0)
    parser.add_argument('--pick-y',  type=float, default=0.0)
    parser.add_argument('--pick-z',  type=float, default=0.3)
    parser.add_argument('--place-x', type=float, default=2.5)
    parser.add_argument('--place-y', type=float, default=-0.5)
    parser.add_argument('--place-z', type=float, default=0.3)
    parser.add_argument('--lateral-offset', type=float, default=0.25)
    parser.add_argument('--drive-speed', type=float, default=0.07)
    parser.add_argument('--tcp-z-offset', type=float, default=0.082)
    parser.add_argument('--w-m', type=float, default=1.5)
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)

    # --- SPAWN TARGET OBJECT IN GAZEBO ---
    import subprocess
    import time

    tz = args.pick_z
    base_h = tz - 0.10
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
                    '-x', str(args.pick_x),
                    '-y', str(args.pick_y),
                    '-z', str(base_h / 2.0),
                    '-string', sdf_base], capture_output=True)
    time.sleep(1.0)

    cube_spawn_z = tz
    sdf_cube = f"""<sdf version='1.9'>
    <model name='target_cube'>
      <link name='link'>
        <inertial>
          <mass>0.05</mass>
          <inertia><ixx>0.0000454</ixx><iyy>0.0000454</iyy><izz>0.0000075</izz></inertia>
        </inertial>
        <collision name='col'>
          <geometry><box><size>0.03 0.03 0.1</size></box></geometry>
          <surface><friction><ode><mu>1.5</mu><mu2>1.5</mu2></ode></friction></surface>
        </collision>
        <visual name='vis'>
          <geometry><box><size>0.03 0.03 0.1</size></box></geometry>
          <material><ambient>0 1 0 1</ambient><diffuse>0 1 0 1</diffuse></material>
        </visual>
      </link>
    </model>
    </sdf>"""

    subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create',
                    '-name', 'target_cube',
                    '-x', str(args.pick_x),
                    '-y', str(args.pick_y),
                    '-z', str(cube_spawn_z),
                    '-string', sdf_cube], capture_output=True)
    time.sleep(0.5)
    # ---------------------------------------

    node = MotmRandomPickPlace(
        pick_world     = (args.pick_x,  args.pick_y,  args.pick_z),
        place_world    = (args.place_x, args.place_y, args.place_z),
        lateral_offset = args.lateral_offset,
        drive_speed    = args.drive_speed,
        tcp_z_offset   = args.tcp_z_offset,
        w_m            = args.w_m,
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try: node.cmd_vel_pub.publish(Twist())
        except Exception: pass
        try: node.destroy_node()
        except Exception: pass
        try: rclpy.shutdown()
        except Exception: pass

if __name__ == '__main__':
    main()
