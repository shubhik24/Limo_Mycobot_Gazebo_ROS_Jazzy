#!/usr/bin/env python3
"""
RViz Simulated Reactive Whole-Body Controller (WBC) for Limo + MyCobot.
Grasps a cuboid in Gazebo, leaving gripper orientation free to maximize manipulability.

Usage:
    ros2 run limo_gazebo_sim limo_reactiveWBC_3Dgrasp.py \
        --target-x 1.0 --target-y 0.0 --target-z 0.3
"""

import argparse, math, time, subprocess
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
    (-2.88,  2.88),   # j1
    (-2.36,  2.36),   # j2
    (-2.53,  2.53),   # j3
    (-2.88,  2.88),   # j4
    (-2.88,  2.88),   # j5
    (-3.05,  3.05),   # j6
]

MAX_QDOT = [1.5, 1.5, 1.5, 1.5, 1.5, 1.5]
CARRY_POSE_RAD = [-1.5708, 0.0, 0.0, 0.0, 0.0, 0.0] 

MIMIC_JOINTS = [
    ('gripper_base_to_gripper_left2',  'gripper_controller',  1.0),
    ('gripper_left3_to_gripper_left1', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right3', 'gripper_controller', -1.0),
    ('gripper_base_to_gripper_right2', 'gripper_controller', -1.0),
    ('gripper_right3_to_gripper_right1', 'gripper_controller', 1.0),
]

def build_mycobot_chain(tcp_z_offset: float = 0.115) -> PyKDL.Chain:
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
        for i in range(self.n_arm):
            qa[i] = float(q[i])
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
            for c in range(self.n_arm):
                J_arm_local[r, c] = jac_kdl[r, c]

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
            (base_x + eps*math.cos(base_theta), base_y + eps*math.sin(base_theta), base_theta),
            (base_x - eps*math.cos(base_theta), base_y - eps*math.sin(base_theta), base_theta),
            (base_x, base_y, base_theta+eps),
            (base_x, base_y, base_theta-eps),
        ]
        grad[0] = (self.manipulability(q_arm, *poses[0]) - self.manipulability(q_arm, *poses[1])) / (2*eps)
        grad[1] = (self.manipulability(q_arm, *poses[2]) - self.manipulability(q_arm, *poses[3])) / (2*eps)
        for i in range(self.n_arm):
            qp = list(q_arm)
            qm = list(q_arm)
            qp[i] += eps
            qm[i] -= eps
            grad[2+i] = (self.manipulability(qp, base_x, base_y, base_theta) -
                         self.manipulability(qm, base_x, base_y, base_theta)) / (2*eps)
                         
        grad_norm = np.linalg.norm(grad)
        if grad_norm > 5.0:
            grad *= 5.0 / grad_norm
            
        return grad

class QPSolver:
    def __init__(self, n_u=8, w_track=50.0, w_vis=5.0, w_reg=0.5, w_m=1.5):
        self.n_u    = n_u
        self.w_track = w_track
        self.w_vis   = w_vis
        self.w_reg   = w_reg
        self.w_m     = w_m

    def solve(self, J, x_dot_des, u_min, u_max, vis_grad=None, manip_grad=None, obstacle_constraints=None):
        n = self.n_u
        P = self.w_track * (J.T @ J) + self.w_reg * np.eye(n)
        q_vec = -self.w_track * (J.T @ x_dot_des)

        if vis_grad is not None:
            q_vec += self.w_vis * vis_grad
            
        if manip_grad is not None:
            q_vec -= self.w_m * manip_grad

        if HAS_OSQP:
            return self._solve_osqp(P, q_vec, u_min, u_max, obstacle_constraints)
        else:
            return self._solve_scipy(P, q_vec, u_min, u_max, obstacle_constraints)

    def _solve_osqp(self, P, q_vec, u_min, u_max, obs_constraints):
        n = self.n_u
        A_list = [sparse.eye(n)]
        l_list = [u_min.copy()]
        u_list = [u_max.copy()]

        if obs_constraints:
            for a_i, b_i in obs_constraints:
                A_list.append(sparse.csc_matrix(a_i.reshape(1, -1)))
                l_list.append(np.array([b_i]))
                u_list.append(np.array([1e10]))

        A = sparse.vstack(A_list, format='csc')
        l = np.concatenate(l_list)
        u = np.concatenate(u_list)

        P_sparse = sparse.csc_matrix(P)
        solver = osqp.OSQP()
        solver.setup(P_sparse, q_vec, A, l, u, warm_starting=True, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=200, polish=False)

        result = solver.solve()
        if result.info.status == 'solved' or result.info.status == 'solved_inaccurate':
            return result.x
        else:
            return np.zeros(self.n_u)

    def _solve_scipy(self, P, q_vec, u_min, u_max, obs_constraints):
        from scipy.optimize import minimize as _min
        n = self.n_u
        def objective(u): return 0.5 * u @ P @ u + q_vec @ u
        def gradient(u): return P @ u + q_vec

        bounds = list(zip(u_min, u_max))
        constraints = []
        if obs_constraints:
            for a_i, b_i in obs_constraints:
                constraints.append({
                    'type': 'ineq',
                    'fun': lambda u, a=a_i, b=b_i: a @ u - b,
                    'jac': lambda u, a=a_i: a,
                })

        res = _min(objective, np.zeros(n), jac=gradient, method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': 50, 'ftol': 1e-6})
        return res.x if res.success else np.zeros(n)

class ReactiveWBCSim(Node):
    N_ARM    = 6
    N_TOTAL  = 8    
    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]

    PHASE_WAIT_ODOM   = 0
    PHASE_INIT_DELAY  = 6
    PHASE_WBC_REACH   = 1    
    PHASE_GRASP       = 2    
    PHASE_RETRACT     = 3    
    PHASE_VERIFY      = 4
    PHASE_DONE        = 5
    PHASE_NAMES = ['WAIT', 'WBC_REACH', 'GRASP', 'RETRACT', 'VERIFY', 'DONE', 'INIT_DELAY']

    CAMERA_HFOV_RAD = math.radians(86.0)

    def __init__(self, target_world, drive_speed=0.15, turn_rate=1.0,
                 grasp_precision=0.005, tcp_z_offset=0.115,
                 w_track=50.0, w_vis=5.0, w_reg=0.5,
                 w_m=1.5, box_width=0.03, box_height=0.03):
        super().__init__('reactive_wbc_3dgrasp_sim')

        self.target_world = np.array(target_world, dtype=float)
        
        # Table is 20cm tall, 45mm wide. Cube sits on top of it.
        # Grasp target Z = table surface + 75% of cube height (aim higher to avoid table collisions)
        self.table_height = 0.20
        self.table_width  = 0.045
        self.box_width    = box_width
        self.box_height   = box_height
        
        # Cube center in world Z (for spawning)
        self.cube_center_z = self.table_height + (self.box_height / 2.0)
        # Target Z for gripper
        self.target_world[2] = self.table_height + (self.box_height * 0.75)

        self.drive_speed     = drive_speed
        self.turn_rate       = turn_rate
        self.grasp_precision = grasp_precision
        self.tcp_z_offset    = tcp_z_offset
        self.w_vis           = w_vis
        self.w_m             = w_m

        self.get_logger().info(
            f'Reactive WBC 3D Grasp | absolute target=({self.target_world[0]:.2f},'
            f'{self.target_world[1]:.2f},{self.target_world[2]:.2f})')

        self._spawn_gazebo_table_and_cube()

        chain = build_mycobot_chain(tcp_z_offset)
        self.wbk    = WholeBodyKinematics(chain)
        self.qp     = QPSolver(n_u=self.N_TOTAL, w_track=w_track, w_vis=w_vis, w_reg=w_reg, w_m=w_m)

        self.phase         = self.PHASE_WAIT_ODOM
        self.odom_received = False
        self.base_x = self.base_y = self.base_theta = 0.0
        
        self.q_arm         = list(CARRY_POSE_RAD)
        self.q_measured    = [0.0] * self.N_ARM
        
        self.gripper_closed = False
        self.grip_sent     = False
        self.retract_start = None
        self.ee_trail      = []
        self.base_trail    = []
        self.current_ee_err = float('inf')

        self.current_manip = 0.0
        self.tick_count = 0

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub     = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.grip_pub    = self.create_publisher(
            JointTrajectory,
            '/mycobot_gripper_controller/joint_trajectory', 10)
        self.marker_pub  = self.create_publisher(MarkerArray, '/wbc_markers', 10)
        self.mimic_js_pub = self.create_publisher(JointState, '/joint_states_mimic_fix', 10)

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer      = tf2_ros.Buffer()
        self.tf_listener    = tf2_ros.TransformListener(self.tf_buffer, self)

        self.odom_sub = self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self._joint_state_cb, 10)

        self.dt = 0.05
        self.timer = self.create_timer(self.dt, self.control_loop)

    def _spawn_gazebo_table_and_cube(self):
        subprocess.run(['ros2', 'run', 'ros_gz_sim', 'delete', '-name', 'target_table'], capture_output=True)
        subprocess.run(['ros2', 'run', 'ros_gz_sim', 'delete', '-name', 'target_cuboid'], capture_output=True)
        time.sleep(0.5)

        sdf_table = f"""<sdf version='1.9'>
        <model name='target_table'>
          <static>true</static>
          <link name='link'>
            <collision name='col'>
              <geometry><box><size>{self.table_width} {self.table_width} {self.table_height}</size></box></geometry>
            </collision>
            <visual name='vis'>
              <geometry><box><size>{self.table_width} {self.table_width} {self.table_height}</size></box></geometry>
              <material><ambient>0.4 0.2 0.1 1</ambient><diffuse>0.4 0.2 0.1 1</diffuse></material>
            </visual>
          </link>
        </model>
        </sdf>"""
        subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create',
                          '-name', 'target_table',
                          '-x', str(self.target_world[0]),
                          '-y', str(self.target_world[1]),
                          '-z', str(self.table_height / 2.0),   # centre of table box
                          '-string', sdf_table], capture_output=True)
        time.sleep(1.0)

        # Drop the cube from 5cm above the table to ensure it settles on top properly without interpenetrating
        cube_spawn_z = self.table_height + (self.box_height / 2.0) + 0.05
        sdf_cube = f"""<sdf version='1.9'>
        <model name='target_cuboid'>
          <link name='link'>
            <inertial>
              <mass>0.05</mass>
              <inertia><ixx>0.000001</ixx><iyy>0.000001</iyy><izz>0.000001</izz></inertia>
            </inertial>
            <collision name='col'>
              <geometry><box><size>{self.box_width} {self.box_width} {self.box_height}</size></box></geometry>
              <surface><friction><ode><mu>1.5</mu><mu2>1.5</mu2></ode></friction></surface>
            </collision>
            <visual name='vis'>
              <geometry><box><size>{self.box_width} {self.box_width} {self.box_height}</size></box></geometry>
              <material><ambient>0 1 0 1</ambient><diffuse>0 1 0 1</diffuse></material>
            </visual>
          </link>
        </model>
        </sdf>"""
        subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create',
                          '-name', 'target_cuboid',
                          '-x', str(self.target_world[0]),
                          '-y', str(self.target_world[1]),
                          '-z', str(cube_spawn_z),
                          '-string', sdf_cube], capture_output=True)
        time.sleep(0.5)

    def _odom_cb(self, msg: Odometry):
        self.odom_received = True
        self.base_x = msg.pose.pose.position.x
        self.base_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny = 2*(q.w*q.z + q.x*q.y)
        cosy = 1 - 2*(q.y*q.y + q.z*q.z)
        self.base_theta = math.atan2(siny, cosy)
        self._broadcast_tf()

    def _broadcast_tf(self):
        t = TransformStamped()
        t.header.stamp    = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id  = 'base_footprint'
        t.transform.translation.x = self.base_x
        t.transform.translation.y = self.base_y
        t.transform.translation.z = 0.0
        t.transform.rotation.w = float(math.cos(self.base_theta * 0.5))
        t.transform.rotation.z = float(math.sin(self.base_theta * 0.5))
        self.tf_broadcaster.sendTransform(t)

    def _joint_state_cb(self, msg: JointState):
        for name in self.JOINT_NAMES:
            if name in msg.name:
                idx = msg.name.index(name)
                j_idx = self.JOINT_NAMES.index(name)
                self.q_measured[j_idx] = msg.position[idx]

        try:
            idx = msg.name.index('gripper_controller')
            drv = msg.position[idx]
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            for name, _, mult in MIMIC_JOINTS:
                js.name.append(name)
                js.position.append(drv * mult)
            self.mimic_js_pub.publish(js)
        except (ValueError, IndexError):
            pass

    @staticmethod
    def _wrap(a):
        while a >  math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a

    def _base_to_world(self, lx, ly, lz):
        c, s = math.cos(self.base_theta), math.sin(self.base_theta)
        return (self.base_x + c*lx - s*ly, self.base_y + s*lx + c*ly, lz)

    def _visibility_gradient(self, q_arm):
        dx, dy = self.target_world[0] - self.base_x, self.target_world[1] - self.base_y
        c, s = math.cos(-self.base_theta), math.sin(-self.base_theta)
        local_x, local_y = c*dx - s*dy, s*dx + c*dy
        bearing = math.atan2(local_y, max(local_x, 0.01))
        half_fov = self.CAMERA_HFOV_RAD / 2.0
        if abs(bearing) < half_fov * 0.5: return np.zeros(self.N_TOTAL)
        grad = np.zeros(self.N_TOTAL)
        grad[1] = -2.0 * bearing   
        return grad

    def _send_gripper(self, pos, dur=2.0):
        traj = JointTrajectory()
        traj.joint_names = ['gripper_controller']
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1)*1e9))
        traj.points.append(pt)
        self.grip_pub.publish(traj)

    def _open_gripper(self):
        self._send_gripper(0.15, 1.5)

    def _close_gripper(self): 
        # Grasp a cuboid
        max_gap = 0.08
        target_gap = self.box_width - 0.001
        target_gap = max(0.0, min(max_gap, target_gap))
        target_q = (target_gap / max_gap) * 0.85 - 0.7
        self.get_logger().info(f'Closing gripper to gap {target_gap*1000:.1f}mm (joint={target_q:.3f})')
        self._send_gripper(target_q, 2.0)

    def _send_arm(self, q_rad, dur=0.1):
        traj = JointTrajectory()
        traj.joint_names = self.JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = q_rad
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1)*1e9))
        traj.points.append(pt)
        self.arm_pub.publish(traj)

    def _track_ee(self):
        try:
            tf = self.tf_buffer.lookup_transform('base_footprint', 'joint6_flange', rclpy.time.Time())
            lx, ly, lz = tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z
            qx, qy, qz, qw = tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w
            tx_l = 2*(qx*qz + qw*qy) * self.tcp_z_offset
            ty_l = 2*(qy*qz - qw*qx) * self.tcp_z_offset
            tz_l = (1 - 2*(qx*qx + qy*qy)) * self.tcp_z_offset
            wx, wy, wz = self._base_to_world(lx+tx_l, ly+ty_l, lz+tz_l)
            self.ee_trail.append((wx, wy, wz))
            if len(self.ee_trail) > 3000: self.ee_trail.pop(0)
            return np.array([wx, wy, wz])
        except Exception:
            return None

    def _publish_markers(self):
        ma  = MarkerArray()
        now = self.get_clock().now().to_msg()
        tx, ty, tz = self.target_world
        def mk(ns, mid, mtype):
            m = Marker()
            m.header = Header(stamp=now, frame_id='odom')
            m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
            m.pose.orientation.w = 1.0
            return m
        
        box = mk('target', 0, Marker.CUBE)
        box.scale.x = box.scale.y = self.box_width
        box.scale.z = self.box_height
        box.color = ColorRGBA(r=0.0, g=1.0, b=0.2, a=0.7)
        box.pose.position = Point(x=tx, y=ty, z=self.cube_center_z)
        ma.markers.append(box)

        # Also draw table marker
        tbl = mk('table', 1, Marker.CUBE)
        tbl.scale.x = tbl.scale.y = self.table_width
        tbl.scale.z = self.table_height
        tbl.color = ColorRGBA(r=0.5, g=0.3, b=0.1, a=0.8)
        tbl.pose.position = Point(x=tx, y=ty, z=self.table_height / 2.0)
        ma.markers.append(tbl)
        
        info = mk('info', 0, Marker.TEXT_VIEW_FACING)
        info.scale.z = 0.04
        info.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        info.pose.position = Point(x=tx, y=ty, z=self.target_world[2] + 0.15)
        info.text = f'{self.PHASE_NAMES[self.phase]} | err={self.current_ee_err*1000:.1f}mm'
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    def _parse_gz_model(self, name):
        try:
            res = subprocess.run(['gz', 'model', '-m', name, '-p'], capture_output=True, text=True, timeout=2.0)
            if res.returncode == 0:
                lines = res.stdout.strip().split('\n')
                for i, line in enumerate(lines):
                    if 'Pose [' in line:
                        xyz_str = lines[i+1].strip().replace('[', '').replace(']', '')
                        rpy_str = lines[i+2].strip().replace('[', '').replace(']', '')
                        return [float(x) for x in xyz_str.split()], [float(x) for x in rpy_str.split()]
        except Exception: pass
        return None, None

    def control_loop(self):
        self.tick_count += 1

        if self.phase == self.PHASE_WAIT_ODOM:
            if not self.odom_received: return
            self._open_gripper()
            
            self.q_arm = list(CARRY_POSE_RAD)
            
            self.get_logger().info(f'Start Odom at ({self.base_x:.3f},{self.base_y:.3f}). Rotating arm to forward CARRY_POSE.')
            
            self._send_arm(self.q_arm, dur=2.0)
            self.phase = self.PHASE_INIT_DELAY
            self.init_start_time = self.get_clock().now()
            return
            
        if self.phase == self.PHASE_INIT_DELAY:
            if (self.get_clock().now() - self.init_start_time).nanoseconds > 2.5e9:
                self.get_logger().info(f'Target at ({self.target_world[0]:.3f},{self.target_world[1]:.3f},{self.target_world[2]:.3f}) → WBC_REACH')
                self.phase = self.PHASE_WBC_REACH
            return

        if self.phase == self.PHASE_WBC_REACH:
            # We must use q_fb for manipulability and FK
            q_fb = list(self.q_measured) if any(abs(q) > 1e-6 for q in self.q_measured) else self.q_arm
            
            self.current_manip = self.wbk.manipulability(q_fb, self.base_x, self.base_y, self.base_theta)
            
            dist_to_target = math.hypot(self.target_world[0] - self.base_x, self.target_world[1] - self.base_y)
            
            # Base Task
            v_attr_x = self.target_world[0] - self.base_x
            v_attr_y = self.target_world[1] - self.base_y
            if dist_to_target > 0.01:
                v_attr_x *= 0.5 / dist_to_target
                v_attr_y *= 0.5 / dist_to_target
                
            # Base attraction fades at 0.25m (same as reference script)
            attraction_weight = np.clip((dist_to_target - 0.25) / 0.15, 0.0, 1.0)
            v_attr_x *= attraction_weight
            v_attr_y *= attraction_weight
            
            v_des_x = 1.0 * v_attr_x
            v_des_y = 1.0 * v_attr_y
            
            v_des_norm = math.hypot(v_des_x, v_des_y)
            if v_des_norm > 0.01:
                angle_to_target = math.atan2(v_des_y, v_des_x)
                angle_err = self._wrap(angle_to_target - self.base_theta)
            else:
                angle_err = 0.0
            
            x_dot_base = np.zeros(3)
            x_dot_base[0] = v_des_x
            x_dot_base[1] = v_des_y
            
            progress_steer = np.clip(v_des_norm / 0.10, 0.0, 1.0)
            x_dot_base[2] = 2.0 * angle_err * progress_steer
                
            v_base_norm = np.linalg.norm(x_dot_base[:2])
            if v_base_norm > 0.10: x_dot_base[:2] *= 0.10 / v_base_norm
            if abs(x_dot_base[2]) > 0.5: x_dot_base[2] *= 0.5 / abs(x_dot_base[2])
            
            J_base = np.zeros((3, self.N_TOTAL))
            J_base[0, 0] = math.cos(self.base_theta)
            J_base[1, 0] = math.sin(self.base_theta)
            J_base[2, 1] = 1.0
            
            # TCP Task (Arm) (3DoF Position Only)
            tcp_w, _ = self.wbk.forward_world(q_fb, self.base_x, self.base_y, self.base_theta)
            pos_error_tcp = self.target_world - tcp_w
            self.current_ee_err = np.linalg.norm(pos_error_tcp)
            
            x_dot_tcp = np.zeros(3)
            x_dot_tcp[:3] = 1.5 * pos_error_tcp
            
            v_tcp_lin = np.linalg.norm(x_dot_tcp[:3])
            if v_tcp_lin > 0.10: x_dot_tcp[:3] *= 0.10 / v_tcp_lin
            
            J_tcp = self.wbk.jacobian_world(q_fb, self.base_x, self.base_y, self.base_theta)[:3, :]
            
            # Postural Task (keep arm joints near straight horizontal to prevent wrist from swinging down and hitting table)
            w_p = 0.3
            J_posture = np.zeros((self.N_ARM, self.N_TOTAL))
            J_posture[:, 2:] = np.eye(self.N_ARM)
            q_err = np.array(CARRY_POSE_RAD) - np.array(q_fb)
            x_dot_posture = 1.0 * q_err
            
            # Stack Tasks (Unified WBC)
            progress_weight = np.clip((dist_to_target - 0.35) / 0.15, 0.0, 1.0)
            w_b = 0.1 + progress_weight * 1.9
            w_t = 2.0 - progress_weight * 1.9
            
            J = np.vstack([w_t * J_tcp, w_b * J_base, w_p * J_posture])
            x_dot_des = np.concatenate([w_t * x_dot_tcp, w_b * x_dot_base, w_p * x_dot_posture])
            
            # Keep arm locked while driving from far away to prevent Center of Mass shifts that cause diagonal drift
            if dist_to_target > 0.50:
                arm_u_min = [0.0] * self.N_ARM
                arm_u_max = [0.0] * self.N_ARM
            else:
                # Open up bounds to allow the arm to unfold during final approach
                arm_u_min = [-mq for mq in MAX_QDOT]
                arm_u_max = [mq for mq in MAX_QDOT]
                
            # CRITICAL STANDOFF ENFORCEMENT
            # Force the base to stop at ~0.33m distance so the arm stretches out instead of coiling
            if dist_to_target < 0.33:
                u_max_v = 0.0
            elif dist_to_target < 0.45:
                # Ramp down velocity smoothly as it approaches the standoff line
                u_max_v = self.drive_speed * ((dist_to_target - 0.33) / 0.12)
            else:
                u_max_v = self.drive_speed
                
            u_min = np.array([-0.05, -self.turn_rate] + arm_u_min)
            u_max = np.array([u_max_v, self.turn_rate] + arm_u_max)
            
            tcp_actual = self._track_ee()
            actual_err_tcp = np.linalg.norm(tcp_actual - self.target_world) if tcp_actual is not None else self.current_ee_err
            
            if actual_err_tcp < self.grasp_precision:
                self.phase = self.PHASE_GRASP
                self.cmd_vel_pub.publish(Twist())
                self.get_logger().info(f'✓ TCP within {self.grasp_precision*1e3:.0f}mm → GRASP')

            tz = self.target_world[2]
            adaptive_w_vis = self.w_vis
            if tz >= 0.36:
                adaptive_w_vis = 0.0
            
            total_grad = adaptive_w_vis * self._visibility_gradient(q_fb)

            manip_g = None
            if dist_to_target <= 0.60:
                manip_g = self.wbk.manipulability_gradient(q_fb, self.base_x, self.base_y, self.base_theta)
            
            u = self.qp.solve(J, x_dot_des, u_min, u_max, vis_grad=total_grad, manip_grad=manip_g, obstacle_constraints=None)

            tw = Twist()
            tw.linear.x  = float(np.clip(u[0], -0.05, self.drive_speed))
            tw.angular.z = float(np.clip(u[1], -self.turn_rate, self.turn_rate))
            self.cmd_vel_pub.publish(tw)

            qdot = u[2:]
            new_q = []
            for i in range(self.N_ARM):
                # Integrate on self.q_arm (desired), not q_fb (measured), to avoid fighting controller lag
                qi = float(np.clip(self.q_arm[i] + qdot[i] * self.dt, JOINT_LIMITS[i][0], JOINT_LIMITS[i][1]))
                new_q.append(qi)
            self.q_arm = new_q

            self._send_arm(new_q, dur=self.dt * 2.0)

            # Diagnostic: compare FK predicted TCP vs TF actual TCP
            fk_tcp, _ = self.wbk.forward_world(q_fb, self.base_x, self.base_y, self.base_theta)
            fk_str = f'FK=({fk_tcp[0]:.3f},{fk_tcp[1]:.3f},{fk_tcp[2]:.3f})'
            tf_str = f'TF=({tcp_actual[0]:.3f},{tcp_actual[1]:.3f},{tcp_actual[2]:.3f})' if tcp_actual is not None else 'TF=N/A'
            self.get_logger().info(f'WBC: err={actual_err_tcp*1e3:.1f}mm | v={u[0]:.3f} ω={u[1]:.3f} | dist={dist_to_target:.2f}m | {fk_str} {tf_str} | tgt=({self.target_world[0]:.3f},{self.target_world[1]:.3f},{self.target_world[2]:.3f})', throttle_duration_sec=0.5)

            self._publish_markers()
            return

        if self.phase == self.PHASE_GRASP:
            if not self.grip_sent:
                self._close_gripper()
                self.grip_sent      = True
                self.gripper_closed = True
                self.grasp_start = self.get_clock().now()
                self.get_logger().info('Gripper CLOSE sent... waiting for grasp')
                
            elapsed_grasp = (self.get_clock().now() - self.grasp_start).nanoseconds / 1e9
            if elapsed_grasp > 2.0:
                self.get_logger().info('Grasp complete → RETRACT')
                self.retract_start = self.get_clock().now()
                self.phase = self.PHASE_RETRACT
            self.cmd_vel_pub.publish(Twist())
            self._track_ee()
            self._publish_markers()
            return

        if self.phase == self.PHASE_RETRACT:
            elapsed = (self.get_clock().now() - self.retract_start).nanoseconds / 1e9
            if elapsed < 0.1:
                # Command carry pose to lift the object
                self._send_arm(CARRY_POSE_RAD, dur=3.0)
            self.cmd_vel_pub.publish(Twist())
            if elapsed > 4.0:
                self.phase = self.PHASE_VERIFY
                self.get_logger().info('→ VERIFY')
            self._track_ee()
            self._publish_markers()
            return

        if self.phase == self.PHASE_VERIFY:
            cuboid_xyz, _ = self._parse_gz_model('target_cuboid')
            initial_z = self.target_world[2]
            if cuboid_xyz is not None:
                lifted = cuboid_xyz[2] - initial_z
                if lifted > 0.03:
                    self.get_logger().info(f'✓ GRASP SUCCESSFUL! Cuboid lifted {lifted*100:.1f}cm (z={cuboid_xyz[2]:.3f}m)')
                else:
                    self.get_logger().error(f'✗ GRASP FAILED! Cuboid at z={cuboid_xyz[2]:.3f}m (lifted only {lifted*100:.1f}cm)')
            else:
                self.get_logger().warn('Could not query Gazebo for cuboid position.')

            self.phase = self.PHASE_DONE
            self.get_logger().info('→ DONE')
            self._track_ee()
            self._publish_markers()
            return

        if self.phase == self.PHASE_DONE:
            self.cmd_vel_pub.publish(Twist())
            self.get_logger().info('Reactive WBC complete!', throttle_duration_sec=5.0)
            self._track_ee()
            self._publish_markers()

def main():
    parser = argparse.ArgumentParser(description='Reactive WBC 3D Grasp for Limo MyCobot.')
    parser.add_argument('--target-x', type=float, default=1.0)
    parser.add_argument('--target-y', type=float, default=0.0)
    parser.add_argument('--box-width',  type=float, default=0.03,
                        help='Cube side length in metres (default 30mm)')
    parser.add_argument('--box-height', type=float, default=0.03,
                        help='Cube height in metres (default 30mm)')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = ReactiveWBCSim(
        target_world=(args.target_x, args.target_y, 0.0),  # Z is computed internally
        box_width=args.box_width,
        box_height=args.box_height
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
