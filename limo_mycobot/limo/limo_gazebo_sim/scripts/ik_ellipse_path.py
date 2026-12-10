#!/usr/bin/env python3
"""
IK-Based Coordinated Elliptical Path Follower for Limo + MyCobot.

The mobile base drives in an ellipse while the arm uses IK to extend the
end-effector outward, tracing a LARGER concentric ellipse.

Usage (with Gazebo already running):
    source install/setup.bash
    python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_ellipse_path.py
"""

import math
import numpy as np
import PyKDL

import rclpy
import rclpy.executors
import rclpy.parameter
from rclpy.node import Node

from geometry_msgs.msg import Twist, Point, TransformStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
from builtin_interfaces.msg import Duration
import tf2_ros
from nav_msgs.msg import Odometry


# ═════════════════════════════════════════════════════════════════════════
# KDL Chain (proven split-segment URDF match)
# ═════════════════════════════════════════════════════════════════════════
def build_mycobot_chain() -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(0, 0, 0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 1.5708, -1.5708), PyKDL.Vector(0, 0, 0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(-0.1104, 0, 0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, -1.5708), PyKDL.Vector(-0.096, 0, 0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(1.5708, -1.5708, 0), PyKDL.Vector(0, -0.07318, 0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ), PyKDL.Frame()))
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(-1.5708, 0, 0), PyKDL.Vector(0, 0.0456, 0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ), PyKDL.Frame()))
    return chain


# ═════════════════════════════════════════════════════════════════════════
# Damped-Least-Squares IK
# ═════════════════════════════════════════════════════════════════════════
class DLS_IK:
    def __init__(self, chain, damping=0.01, max_iter=500, eps=1e-3):
        self.chain = chain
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
            e = np.array([target[0]-f.p.x(), target[1]-f.p.y(), target[2]-f.p.z()])
            if np.linalg.norm(e) < self.eps:
                return [q[i] for i in range(self.n)], np.linalg.norm(e)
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
# Elliptical Path Follower Node
# ═════════════════════════════════════════════════════════════════════════
class IKEllipsePathFollower(Node):

    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_JOINTS = 6

    # ── Tuneable Parameters ──────────────────────────────────────────────
    ELLIPSE_A = 0.5       # Semi-major axis (X direction) in meters
    ELLIPSE_B = 0.3       # Semi-minor axis (Y direction) in meters
    PERIOD    = 50.0      # Seconds per full revolution
    BASE_TO_JOINT1_Z = 0.15

    def __init__(self):
        super().__init__('ik_ellipse_path',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time',
                                 rclpy.Parameter.Type.BOOL, True),
                         ])

        # ── IK ───────────────────────────────────────────────────────────
        self.ik = DLS_IK(build_mycobot_chain())
        self.home_ee_j1 = self.ik.forward([0.0] * self.N_JOINTS)
        self.home_ee_base = (
            self.home_ee_j1[0],
            self.home_ee_j1[1],
            self.home_ee_j1[2] + self.BASE_TO_JOINT1_Z,
        )
        self.get_logger().info(
            f'FK home EE (base_footprint): '
            f'x={self.home_ee_base[0]:.4f} y={self.home_ee_base[1]:.4f} z={self.home_ee_base[2]:.4f}')

        # ── State ────────────────────────────────────────────────────────
        self.odom_received = False
        self.base_x, self.base_y, self.base_theta = 0.0, 0.0, 0.0
        self.last_sol = [0.0] * self.N_JOINTS
        self.ee_trail_world = []
        self.start_time = None
        self.prev_time = None
        self.ik_ok = 0
        self.ik_fail = 0

        # Ellipse center — set after first odom
        self.cx = 0.0
        self.cy = 0.0

        # Pre-compute EE world path (set after anchor)
        self.n_pts = 400
        self.ee_world_path = []
        self.base_world_path = []

        # ── ROS Setup ────────────────────────────────────────────────────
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
        self.get_logger().info('Elliptical path follower ready. Waiting for odometry...')

    # ── Helpers ──────────────────────────────────────────────────────────
    def _base_to_world(self, lx, ly, lz, bx, by, bth):
        c, s = math.cos(bth), math.sin(bth)
        return bx + c*lx - s*ly, by + s*lx + c*ly, lz

    def _world_to_base(self, wx, wy, wz):
        dx, dy = wx - self.base_x, wy - self.base_y
        c, s = math.cos(-self.base_theta), math.sin(-self.base_theta)
        return c*dx - s*dy, s*dx + c*dy, wz

    def _odom_cb(self, msg: Odometry):
        self.odom_received = True
        self.base_x = msg.pose.pose.position.x
        self.base_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.base_theta = math.atan2(siny_cosp, cosy_cosp)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_footprint'
        t.transform.translation.x = self.base_x
        t.transform.translation.y = self.base_y
        t.transform.translation.z = 0.0
        t.transform.rotation = q
        self.tf_broadcaster.sendTransform(t)

    def _ellipse_point(self, theta):
        """Returns (x, y) on the ellipse at parametric angle theta, in world frame."""
        # Local ellipse centered at origin
        lx = self.ELLIPSE_A * math.cos(theta)
        ly = self.ELLIPSE_B * math.sin(theta)
        return self.cx + lx, self.cy + ly

    def _ellipse_tangent(self, theta):
        """Returns the unit tangent vector at parametric angle theta."""
        dx = -self.ELLIPSE_A * math.sin(theta)
        dy =  self.ELLIPSE_B * math.cos(theta)
        norm = math.hypot(dx, dy)
        return dx / norm, dy / norm

    def _track_ee_and_get_error(self, tgt_wx, tgt_wy, tgt_wz):
        try:
            tf = self.tf_buffer.lookup_transform(
                'base_footprint', 'joint6_flange', rclpy.time.Time())
            lx = tf.transform.translation.x
            ly = tf.transform.translation.y
            lz = tf.transform.translation.z
            ex, ey, ez = self._base_to_world(
                lx, ly, lz, self.base_x, self.base_y, self.base_theta)
            self.ee_trail_world.append((ex, ey, ez))
            if len(self.ee_trail_world) > 1000:
                self.ee_trail_world = self.ee_trail_world[-1000:]
            return math.sqrt((ex - tgt_wx)**2 + (ey - tgt_wy)**2 + (ez - tgt_wz)**2)
        except Exception:
            return 0.0

    def _publish_markers(self, tgt_wx, tgt_wy, tgt_wz):
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        # 1) Desired EE ellipse (cyan)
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

        # 2) Base ellipse (faint white)
        base_m = Marker()
        base_m.header = Header(stamp=now, frame_id='odom')
        base_m.ns = 'base_path'
        base_m.id = 0
        base_m.type = Marker.LINE_STRIP
        base_m.action = Marker.ADD
        base_m.scale.x = 0.003
        base_m.color = ColorRGBA(r=0.7, g=0.7, b=0.7, a=0.5)
        base_m.pose.orientation.w = 1.0
        if self.base_world_path:
            for bx, by in self.base_world_path:
                base_m.points.append(Point(x=bx, y=by, z=0.01))
            base_m.points.append(Point(
                x=self.base_world_path[0][0], y=self.base_world_path[0][1], z=0.01))
        ma.markers.append(base_m)

        # 3) EE trail (green)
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

        # 4) Target point (red)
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

        # 5) EE actual (yellow)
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

    # ── Main Control Loop ────────────────────────────────────────────────
    def control_loop(self):
        now = self.get_clock().now()

        if self.start_time is None:
            if not self.odom_received:
                return

            self.start_time = now
            self.prev_time = now

            # Anchor: ellipse center is one semi-minor axis to the left of start
            self.cx = self.base_x
            self.cy = self.base_y + self.ELLIPSE_B

            # Pre-compute both paths
            ee_stretch = 0.02  # 2cm outward stretch for IK work
            for i in range(self.n_pts):
                th = 2.0 * math.pi * i / self.n_pts
                bx, by = self._ellipse_point(th)
                self.base_world_path.append((bx, by))

                # EE path: from the base position, add the home EE offset rotated
                # by the tangent heading at that point
                tx, ty = self._ellipse_tangent(th)
                heading = math.atan2(ty, tx)
                c, s = math.cos(heading), math.sin(heading)
                ee_lx = self.home_ee_base[0] + ee_stretch
                ee_ly = self.home_ee_base[1]
                wx = bx + c * ee_lx - s * ee_ly
                wy = by + s * ee_lx + c * ee_ly
                wz = self.home_ee_base[2]
                self.ee_world_path.append((wx, wy, wz))

            self.get_logger().info(
                f'Anchored! Ellipse center=({self.cx:.3f}, {self.cy:.3f}), '
                f'A={self.ELLIPSE_A}m, B={self.ELLIPSE_B}m')
            return

        dt = (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now
        if dt <= 0 or dt > 0.5:
            return

        elapsed = (now - self.start_time).nanoseconds / 1e9

        # Current parametric angle (start at bottom of ellipse, going CCW)
        theta = -math.pi / 2 + 2.0 * math.pi * elapsed / self.PERIOD

        # Desired base position on the ellipse
        des_bx, des_by = self._ellipse_point(theta)

        # Desired heading = tangent direction
        tx, ty = self._ellipse_tangent(theta)
        des_heading = math.atan2(ty, tx)

        # ── BASE P-CONTROLLER ──
        # Position error
        err_x = des_bx - self.base_x
        err_y = des_by - self.base_y

        # Transform error into base frame
        c, s = math.cos(-self.base_theta), math.sin(-self.base_theta)
        err_fwd = c * err_x - s * err_y   # forward error
        err_lat = s * err_x + c * err_y   # lateral error

        # Speed along the ellipse (arc length rate)
        dx_dt = -self.ELLIPSE_A * math.sin(theta) * (2*math.pi/self.PERIOD)
        dy_dt =  self.ELLIPSE_B * math.cos(theta) * (2*math.pi/self.PERIOD)
        v_ff = math.hypot(dx_dt, dy_dt)

        # Heading error
        heading_err = des_heading - self.base_theta
        while heading_err > math.pi: heading_err -= 2*math.pi
        while heading_err < -math.pi: heading_err += 2*math.pi

        v_cmd = v_ff + 1.5 * err_fwd
        w_cmd = 2.0 * heading_err + 1.0 * err_lat

        v_cmd = max(min(v_cmd, 0.2), -0.05)
        w_cmd = max(min(w_cmd, 1.0), -1.0)

        # ── IK TARGET ──
        # Current EE target from the pre-computed world path
        frac = (elapsed % self.PERIOD) / self.PERIOD
        idx = int(frac * self.n_pts) % self.n_pts
        wx, wy, wz = self.ee_world_path[idx]

        # Transform to base-local
        lx, ly, lz = self._world_to_base(wx, wy, wz)
        ik_target = (lx, ly, lz - self.BASE_TO_JOINT1_Z)

        sol, err = self.ik.solve(ik_target, self.last_sol)
        if sol is not None:
            self.last_sol = sol
            self.ik_ok += 1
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
                self.get_logger().warn(
                    f'IK fail: ({ik_target[0]:.3f}, {ik_target[1]:.3f}, {ik_target[2]:.3f})')

        # Drive
        twist = Twist()
        twist.linear.x = v_cmd
        twist.angular.z = w_cmd
        self.cmd_vel_pub.publish(twist)

        # Metrics
        track_err = self._track_ee_and_get_error(wx, wy, wz)
        if int(elapsed * 20) % 5 == 0:
            self._publish_markers(wx, wy, wz)

        total = self.ik_ok + self.ik_fail
        if total > 0 and total % 50 == 0:
            rate = 100.0 * self.ik_ok / total
            self.get_logger().info(
                f'IK: {rate:.1f}% | EE err: {track_err*1000:.1f}mm | '
                f'θ={math.degrees(theta % (2*math.pi)):.0f}°')


def main(args=None):
    rclpy.init(args=args)
    node = IKEllipsePathFollower()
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
