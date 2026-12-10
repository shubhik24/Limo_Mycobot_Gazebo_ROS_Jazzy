#!/usr/bin/env python3
"""
IK-Based Coordinated 3D Random Path Follower for Limo + MyCobot.

The mobile base actively chases a moving 3D target in the world (a Lissajous sine sweep),
steering and driving to keep the target within the arm's reachable workspace
while the arm uses IK to continually strike the moving target point in mid-air.

Usage (with Gazebo already running):
    source install/setup.bash
    python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_random_curve.py
"""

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
# KDL Chain
# ═════════════════════════════════════════════════════════════════════════
def build_mycobot_chain() -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
    
    # ── CRITICAL MATH FIX ──
    # PyKDL applies Joint properties BEFORE Frame offsets (`Joint * Frame`). 
    # ROS URDF applies Origin offsets BEFORE Joint properties (`Origin * Joint`).
    # To mathematically mimic URDF in KDL without a URDF parser, we MUST split 
    # every URDF <joint> into TWO KDL segments:
    # 1. A Fixed joint with the URDF <origin> offset.
    # 2. An Active joint with an identity Frame for the URDF rotation.

    # 1. joint2_to_joint1
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(0, 0, 0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # 2. joint3_to_joint2
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 1.5708, -1.5708), PyKDL.Vector(0, 0, 0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # 3. joint4_to_joint3
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(-0.1104, 0, 0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # 4. joint5_to_joint4
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, -1.5708), PyKDL.Vector(-0.096, 0, 0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # 5. joint6_to_joint5
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(1.5708, -1.5708, 0), PyKDL.Vector(0, -0.07318, 0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # 6. joint6output_to_joint6
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(-1.5708, 0, 0), PyKDL.Vector(0, 0.0456, 0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ), PyKDL.Frame()))

    return chain


# ═════════════════════════════════════════════════════════════════════════
# Damped-Least-Squares IK
# ═════════════════════════════════════════════════════════════════════════
class DLS_IK:
    def __init__(self, chain, damping=0.01, max_iter=500, eps=1e-3):
        self.chain = chain  # MUST STORE REFERENCE TO PREVENT GC POINTER DANGLE
        self.n = self.chain.getNrOfJoints()
        self.fk = PyKDL.ChainFkSolverPos_recursive(self.chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(self.chain)
        self.damping = damping
        self.max_iter = max_iter
        self.eps = eps

    def forward(self, q):
        qa = PyKDL.JntArray(self.n)
        for i in range(self.n):
            qa[i] = float(q[i])
        f = PyKDL.Frame()
        self.fk.JntToCart(qa, f)
        return f.p.x(), f.p.y(), f.p.z()

    def solve(self, target, q_seed):
        q = PyKDL.JntArray(self.n)
        for i in range(self.n):
            q[i] = float(q_seed[i])
            
        lam2 = self.damping ** 2
        for _ in range(self.max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            e = np.array([target[0]-f.p.x(), target[1]-f.p.y(),
                          target[2]-f.p.z()])
            err = np.linalg.norm(e)
            if err < self.eps:
                return [q[i] for i in range(self.n)], err
            
            jac = PyKDL.Jacobian(self.n)
            self.jac_solver.JntToJac(q, jac)
            J = np.zeros((3, self.n))
            for r in range(3):
                for c in range(self.n):
                    J[r, c] = jac[r, c]
                    
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), e)
            
            max_dq = np.max(np.abs(dq))
            if max_dq > 0.2:
                dq *= 0.2 / max_dq
                
            for i in range(self.n):
                q[i] += dq[i]
                while q[i] > 3.14: q[i] -= 6.28
                while q[i] < -3.14: q[i] += 6.28
                
        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        e = np.array([target[0]-f.p.x(), target[1]-f.p.y(), target[2]-f.p.z()])
        final_err = np.linalg.norm(e)
        return ([q[i] for i in range(self.n)] if final_err < 0.005 else None), final_err


# ═════════════════════════════════════════════════════════════════════════
# Node
# ═════════════════════════════════════════════════════════════════════════
class IKRandomCurveFollower(Node):

    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_JOINTS = 6

    # URDF offset from base_footprint to joint1:
    BASE_TO_JOINT1_Z = 0.15

    def __init__(self):
        super().__init__('ik_random_curve',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time',
                                 rclpy.Parameter.Type.BOOL, True),
                         ])

        # ── IK ───────────────────────────────────────────────────────────
        self.ik = DLS_IK(build_mycobot_chain())
        
        # Determine exactly where the EE naturally rests relative to joint1
        self.home_ee_j1 = self.ik.forward([0.0] * self.N_JOINTS)
        
        # Calculate exactly where it sits in base_footprint naturally
        self.home_ee_base = (
            self.home_ee_j1[0],
            self.home_ee_j1[1],
            self.home_ee_j1[2] + self.BASE_TO_JOINT1_Z
        )
        self.get_logger().info(
            f'FK home EE (base_footprint): '
            f'x={self.home_ee_base[0]:.4f} y={self.home_ee_base[1]:.4f} z={self.home_ee_base[2]:.4f}')

        # We delay generating the world path until we receive the FIRST physical
        # odometry snapshot. Otherwise the path generates exactly at X=0, Y=0,
        # but the Gazebo robot might have bumped and drifted to X=10!
        self.ee_world_path = None

        self.get_logger().info('Dynamic random curve ready. Waiting for odometry anchor...')

        # ── State ────────────────────────────────────────────────────────
        self.path_t = 0.0  # Parametric time of the target we are physically chasing
        self.odom_received = False
        self.base_x, self.base_y, self.base_theta = 0.0, 0.0, 0.0
        self.last_sol = [0.0] * self.N_JOINTS
        self.ee_trail_world: list[tuple[float, float, float]] = []
        
        self.start_time = None
        self.prev_time = None
        self.ik_ok = 0
        self.ik_fail = 0

        # ── ROS Setup ───────────────────────────────────────────────────
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/path_markers', 10)

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)

        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info('Tracker ready.')

    def get_path_point(self, t):
        """Returns the world coordinates of the dynamic 3D target at time t"""
        # Create a simple, gentle sinusoidal curve driving forward.
        # This keeps the target moving within a feasible envelope for a non-holonomic base to follow.
        local_x = self.home_ee_base[0] + 0.07 * t                 # Drives forward 7cm/sec
        local_y = self.home_ee_base[1] + 0.05 * math.sin(0.25 * t) # Sweeps with a longer wavelength for smoother steering
        local_z = self.home_ee_base[2]                            # Keep Z constant to avoid kinematic bounds

        # Rotate the mathematically perfect curve into the robot's INITIAL orientation
        # so that it always spawns perfectly in front of where the robot randomly parked!
        c = math.cos(self.start_base_th)
        s = math.sin(self.start_base_th)
        wx = self.start_base_x + c * local_x - s * local_y
        wy = self.start_base_y + s * local_x + c * local_y
        wz = local_z
        return wx, wy, wz

    def _base_to_world(self, lx, ly, lz, bx, by, bth):
        c, s = math.cos(bth), math.sin(bth)
        wx = bx + c*lx - s*ly
        wy = by + s*lx + c*ly
        return wx, wy, lz

    def _world_to_base(self, wx, wy, wz):
        dx, dy = wx - self.base_x, wy - self.base_y
        c, s = math.cos(-self.base_theta), math.sin(-self.base_theta)
        return c*dx - s*dy, s*dx + c*dy, wz

    def _odom_cb(self, msg: Odometry):
        self.odom_received = True
        # Update our concept of where the base actually physically is from Gazebo!
        self.base_x = msg.pose.pose.position.x
        self.base_y = msg.pose.pose.position.y
        
        # Extract yaw
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.base_theta = math.atan2(siny_cosp, cosy_cosp)
        
        # Broadcast the TRUE physics pose as our ODOM TF instead of math!
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_footprint'
        t.transform.translation.x = self.base_x
        t.transform.translation.y = self.base_y
        t.transform.translation.z = 0.0
        t.transform.rotation = q
        self.tf_broadcaster.sendTransform(t)

    def _broadcast_odom_tf(self):
        # We don't blind dead-reckon anymore. We use the real physics slip!
        # Handled in the Odom callback.
        pass

    def _track_ee_and_get_error(self, tgt_wx, tgt_wy, tgt_wz):
        try:
            # Getting exact EE world position
            tf = self.tf_buffer.lookup_transform(
                'base_footprint', 'joint6_flange', rclpy.time.Time())
            lx = tf.transform.translation.x
            ly = tf.transform.translation.y
            lz = tf.transform.translation.z
            ex, ey, ez = self._base_to_world(lx, ly, lz, self.base_x, self.base_y, self.base_theta)
            self.ee_trail_world.append((ex, ey, ez))
            if len(self.ee_trail_world) > 1000:
                self.ee_trail_world = self.ee_trail_world[-1000:]
                
            # Error distance
            err_dist = math.sqrt((ex - tgt_wx)**2 + (ey - tgt_wy)**2 + (ez - tgt_wz)**2)
            return err_dist
        except Exception:
            return 0.0

    def _publish_markers(self, tgt_wx, tgt_wy, tgt_wz):
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        # 1) Desired World Path (cyan)
        path_m = Marker()
        path_m.header = Header(stamp=now, frame_id='odom')
        path_m.ns = 'desired_path'
        path_m.id = 0
        path_m.type = Marker.LINE_STRIP
        path_m.action = Marker.ADD
        path_m.scale.x = 0.005
        path_m.color = ColorRGBA(r=0.0, g=0.8, b=1.0, a=0.9)
        path_m.pose.orientation.w = 1.0
        if self.ee_world_path:
            for wx, wy, wz in self.ee_world_path:
                path_m.points.append(Point(x=wx, y=wy, z=wz))
            path_m.points.append(Point(
                x=self.ee_world_path[0][0], y=self.ee_world_path[0][1],
                z=self.ee_world_path[0][2]))
        ma.markers.append(path_m)

        # 2) Base Path (faint white line) - removed since base path is dynamic chasing


        # 3) Actual EE trail (green)
        if len(self.ee_trail_world) > 1:
            trail = Marker()
            trail.header = Header(stamp=now, frame_id='odom')
            trail.ns = 'ee_trail'
            trail.id = 0
            trail.type = Marker.LINE_STRIP
            trail.action = Marker.ADD
            trail.scale.x = 0.004
            trail.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
            trail.pose.orientation.w = 1.0
            for wx, wy, wz in self.ee_trail_world:
                trail.points.append(Point(x=wx, y=wy, z=wz))
            ma.markers.append(trail)

        # 4) Target point (red sphere)
        tgt = Marker()
        tgt.header = Header(stamp=now, frame_id='odom')
        tgt.ns = 'target'
        tgt.id = 0
        tgt.type = Marker.SPHERE
        tgt.action = Marker.ADD
        tgt.scale.x = tgt.scale.y = tgt.scale.z = 0.015
        tgt.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0)
        tgt.pose.position = Point(x=tgt_wx, y=tgt_wy, z=tgt_wz)
        tgt.pose.orientation.w = 1.0
        ma.markers.append(tgt)

        # 5) Actual EE position (yellow)
        if self.ee_trail_world:
            ex, ey, ez = self.ee_trail_world[-1]
            ee_m = Marker()
            ee_m.header = Header(stamp=now, frame_id='odom')
            ee_m.ns = 'ee_actual'
            ee_m.id = 0
            ee_m.type = Marker.SPHERE
            ee_m.action = Marker.ADD
            ee_m.scale.x = ee_m.scale.y = ee_m.scale.z = 0.012
            ee_m.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0)
            ee_m.pose.position = Point(x=ex, y=ey, z=ez)
            ee_m.pose.orientation.w = 1.0
            ma.markers.append(ee_m)

        self.marker_pub.publish(ma)

    def control_loop(self):
        now = self.get_clock().now()
        if self.start_time is None:
            # Wait for physical odometry to become available!
            if not self.odom_received:
                self.get_logger().info('Waiting for Odometry Bridge...')
                return # Gazebo zero state or not bridged yet
            
            self.start_time = now
            self.prev_time = now
            
            # Snap the anchor!
            self.start_base_x = self.base_x
            self.start_base_y = self.base_y
            self.start_base_th = self.base_theta
            
            # Now we can compute exactly where the mathematical path exists in physical space!
            self.n_pts = 400
            self.ee_world_path = []
            for i in range(self.n_pts):
                t_sim = i * 0.5
                self.ee_world_path.append(self.get_path_point(t_sim))
                
            self.get_logger().info('Odometry Anchor snapped! Drawing curve and dropping clutch!')
            return

        dt = (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now
        if dt <= 0 or dt > 0.5:
            return

        elapsed = (now - self.start_time).nanoseconds / 1e9

        self._broadcast_odom_tf()

        # ── 3D TARGET ACQUISITION ──
        # Find where exactly the glowing red dot is at `self.path_t`
        wx, wy, wz = self.get_path_point(self.path_t)

        # Invert the 3D target world coordinates into local 3D Base space
        # so the robot can see where the target is relative to itself
        lx, ly, lz = self._world_to_base(wx, wy, wz)

        # ── ROBOT BASE CHASER CONTROLLER (PURE PURSUIT) ──
        # Determine a lookahead point 1.5 seconds ahead on the path for smooth steering.
        # This solves the non-holonomic instability of steering towards a dot only 4.5cm away!
        wx_look, wy_look, wz_look = self.get_path_point(self.path_t + 1.5)
        lx_look, ly_look, lz_look = self._world_to_base(wx_look, wy_look, wz_look)

        # We tell the base to continuously drive so the IMMEDIATE target remains exactly 
        # at `home_ee_base[0]/[1]`.
        err_x = lx - self.home_ee_base[0]
        err_y = ly - self.home_ee_base[1]
        dist_err = math.hypot(err_x, err_y)

        # Vroom vroom! Chase the dot!
        # Base feed-forward velocity (0.07 m/s) + position error correction
        v_cmd = 0.07 + 1.5 * err_x
        
        # Steering: Turn smoothly towards the lookahead point, offset heavily by the arm's Y-reach!
        # This prevents the base from centering itself over the curve, dragging the arm out of bounds.
        dy_look = ly_look - self.home_ee_base[1]
        w_cmd = 2.0 * dy_look

        # Speed limits (15cm/s driving, 0.8rad/s turning)
        v_cmd = max(min(v_cmd, 0.15), -0.15)
        w_cmd = max(min(w_cmd, 0.8), -0.8)

        # ── DYNAMIC TIME ADVANCEMENT ALGORITHM ──
        # If the base falls completely behind the moving target, we computationally slow
        # down the target's progress like a "carrot on a stick" so the base can catch up.
        # This prevents the arm from triggering "physically out of bounds" errors!
        if dist_err < 0.15:
            self.path_t += dt
        else:
            self.path_t += dt * (0.15 / dist_err) # Target massively slows down if base is >15cm too far away!

        # ── IK KINEMATICS SOLVER ──
        # The arm dynamically strikes at whatever the local coordinate of the moving dot is!
        # This completely uncouples the IK from the driving P-controller.
        ik_x = lx
        ik_y = ly
        ik_z = lz - self.BASE_TO_JOINT1_Z

        sol, err = self.ik.solve((ik_x, ik_y, ik_z), self.last_sol)

        if sol is not None:
            self.last_sol = sol
            self.ik_ok += 1
            # Dynamic 20Hz path streaming (0.1s interpolations)
            traj = JointTrajectory()
            traj.joint_names = self.JOINT_NAMES
            pt = JointTrajectoryPoint()
            pt.positions = sol
            pt.time_from_start = Duration(sec=0, nanosec=100_000_000)
            traj.points.append(pt)
            self.arm_pub.publish(traj)
        else:
            self.ik_fail += 1
            if self.ik_fail % 20 == 0:
                self.get_logger().warn(f'IK fail physically out of bounds: ({ik_x:.3f}, {ik_y:.3f}, {ik_z:.3f})')

        # Drive base
        twist = Twist()
        twist.linear.x = v_cmd
        twist.angular.z = w_cmd
        self.cmd_vel_pub.publish(twist)

        # Metrics and Visualization
        track_err = self._track_ee_and_get_error(wx, wy, wz)
        if int(elapsed * 20) % 5 == 0:
            self._publish_markers(wx, wy, wz)

        total = self.ik_ok + self.ik_fail
        if total > 0 and total % 50 == 0:
            rate = 100.0 * self.ik_ok / total
            self.get_logger().info(
                f'IK: {rate:.1f}% | Dist to Target: {track_err*1000:.1f}mm | Base slip adjusted'
            )


def main(args=None):
    rclpy.init(args=args)
    node = IKRandomCurveFollower()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        try:
            node.cmd_vel_pub.publish(Twist())
            node.get_logger().info('Stopped.')
        except Exception:
            pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()
