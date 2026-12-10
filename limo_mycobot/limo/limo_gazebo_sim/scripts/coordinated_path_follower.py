#!/usr/bin/env python3
"""
Coordinated Path Follower for Limo + MyCobot.

Drives the mobile base forward while the arm traces a defined end-effector
path (e.g. a figure-8 or square). The desired path and the actual
end-effector trail are both visualized in RViz as markers.

Usage:
    source install/setup.bash
    python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/coordinated_path_follower.py
"""

import math
import rclpy
import rclpy.executors
from rclpy.node import Node

from geometry_msgs.msg import Twist, Point
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
from builtin_interfaces.msg import Duration

import tf2_ros


# ── Arm waypoints ────────────────────────────────────────────────────────
# Each waypoint is a list of 6 joint positions [j1..j6] that together make
# the end-effector draw a rectangular "reach-out-and-sweep" pattern
# relative to the robot body.  The base drives forward at the same time,
# so the global end-effector path becomes a forward-moving zigzag / sweep.
ARM_WAYPOINTS = [
    # --- Home (upright) ---
    [0.0,   0.0,   0.0,   0.0,   0.0,  0.0],
    # --- Reach forward-left ---
    [0.4,  -0.8,   0.6,   0.0,   0.3,  0.0],
    # --- Reach forward-center (low) ---
    [0.0,  -1.0,   0.8,   0.0,   0.5,  0.0],
    # --- Reach forward-right ---
    [-0.4, -0.8,   0.6,   0.0,   0.3,  0.0],
    # --- Back to center (high) ---
    [0.0,  -0.3,   0.2,   0.0,   0.0,  0.0],
    # --- Reach far forward ---
    [0.0,  -1.2,   1.0,   0.0,   0.6,  0.0],
    # --- Reach forward-left (low) ---
    [0.5,  -1.0,   0.8,  -0.2,   0.4,  0.0],
    # --- Reach forward-right (low) ---
    [-0.5, -1.0,   0.8,   0.2,   0.4,  0.0],
    # --- Back to home ---
    [0.0,   0.0,   0.0,   0.0,   0.0,  0.0],
]

# Time (seconds) to spend moving between each pair of waypoints
SEGMENT_DURATION = 3.0


class CoordinatedPathFollower(Node):
    """Drives the base forward while the arm follows predefined waypoints."""

    JOINT_NAMES = [
        'joint2_to_joint1',
        'joint3_to_joint2',
        'joint4_to_joint3',
        'joint5_to_joint4',
        'joint6_to_joint5',
        'joint6output_to_joint6',
    ]

    def __init__(self):
        super().__init__('coordinated_path_follower',
                         parameter_overrides=[
                             rclpy.parameter.Parameter('use_sim_time',
                                                       rclpy.Parameter.Type.BOOL,
                                                       True),
                         ])

        # ── Publishers ───────────────────────────────────────────────────
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/path_markers', 10)

        # ── TF listener (to track actual end-effector position) ──────────
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── State ────────────────────────────────────────────────────────
        self.waypoints = ARM_WAYPOINTS
        self.total_time = SEGMENT_DURATION * (len(self.waypoints) - 1)
        self.start_time = None
        self.ee_trail: list[Point] = []  # actual end-effector positions

        # ── Parameters ───────────────────────────────────────────────────
        self.base_linear_speed = 0.15   # m/s forward
        self.base_angular_speed = 0.0   # rad/s (straight line; set >0 for arc)
        self.loop_path = True           # restart waypoints when done

        # ── Timer (20 Hz control loop) ───────────────────────────────────
        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info(
            f'Path follower ready. {len(self.waypoints)} waypoints, '
            f'{self.total_time:.1f}s total. Base speed {self.base_linear_speed} m/s')

    # ─────────────────────────────────────────────────────────────────────
    # Interpolation helpers
    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _lerp_joints(a: list, b: list, t: float) -> list:
        """Linearly interpolate between two joint vectors."""
        t = max(0.0, min(1.0, t))
        return [a[i] + (b[i] - a[i]) * t for i in range(len(a))]

    def _get_target_joints(self, elapsed: float) -> list:
        """Return the interpolated joint positions for the given time."""
        n = len(self.waypoints) - 1
        if self.loop_path:
            elapsed = elapsed % self.total_time
        else:
            elapsed = min(elapsed, self.total_time)

        seg_idx = int(elapsed / SEGMENT_DURATION)
        seg_idx = min(seg_idx, n - 1)
        seg_t = (elapsed - seg_idx * SEGMENT_DURATION) / SEGMENT_DURATION
        return self._lerp_joints(
            self.waypoints[seg_idx], self.waypoints[seg_idx + 1], seg_t)

    # ─────────────────────────────────────────────────────────────────────
    # Marker publishing
    # ─────────────────────────────────────────────────────────────────────
    def _publish_markers(self):
        """Publish the planned waypoint path + actual EE trail."""
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        # 1) Desired waypoint path as blue spheres
        for i, _wp in enumerate(self.waypoints):
            m = Marker()
            m.header = Header(stamp=now, frame_id='base_footprint')
            m.ns = 'waypoints'
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.scale.x = m.scale.y = m.scale.z = 0.015
            m.color = ColorRGBA(r=0.2, g=0.5, b=1.0, a=1.0)
            # We don't know the exact EE world position from joints alone,
            # so these spheres mark the path-traversal order along X.
            m.pose.position.x = (i / max(len(self.waypoints) - 1, 1)) * \
                                (self.base_linear_speed * self.total_time)
            m.pose.position.y = 0.0
            m.pose.position.z = 0.3
            m.pose.orientation.w = 1.0
            ma.markers.append(m)

        # 2) Actual end-effector trail (green line strip)
        if len(self.ee_trail) > 1:
            trail = Marker()
            trail.header = Header(stamp=now, frame_id='base_footprint')
            trail.ns = 'ee_trail'
            trail.id = 0
            trail.type = Marker.LINE_STRIP
            trail.action = Marker.ADD
            trail.scale.x = 0.005
            trail.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
            trail.points = list(self.ee_trail)
            trail.pose.orientation.w = 1.0
            ma.markers.append(trail)

        # 3) Current EE position (red sphere)
        if self.ee_trail:
            curr = Marker()
            curr.header = Header(stamp=now, frame_id='base_footprint')
            curr.ns = 'ee_current'
            curr.id = 0
            curr.type = Marker.SPHERE
            curr.action = Marker.ADD
            curr.scale.x = curr.scale.y = curr.scale.z = 0.02
            curr.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0)
            curr.pose.position = self.ee_trail[-1]
            curr.pose.orientation.w = 1.0
            ma.markers.append(curr)

        self.marker_pub.publish(ma)

    def _track_ee(self):
        """Look up the end-effector position in the base_footprint frame via TF."""
        try:
            t = self.tf_buffer.lookup_transform(
                'base_footprint', 'joint6_flange', rclpy.time.Time())
            p = Point()
            p.x = t.transform.translation.x
            p.y = t.transform.translation.y
            p.z = t.transform.translation.z
            self.ee_trail.append(p)
            # Keep trail length bounded
            if len(self.ee_trail) > 2000:
                self.ee_trail = self.ee_trail[-2000:]
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            pass  # TF not ready yet

    # ─────────────────────────────────────────────────────────────────────
    # Main control loop
    # ─────────────────────────────────────────────────────────────────────
    def control_loop(self):
        if self.start_time is None:
            self.start_time = self.get_clock().now()

        elapsed = (self.get_clock().now() - self.start_time).nanoseconds / 1e9

        # ── Base velocity ────────────────────────────────────────────────
        twist = Twist()
        twist.linear.x = self.base_linear_speed
        twist.angular.z = self.base_angular_speed
        self.cmd_vel_pub.publish(twist)

        # ── Arm trajectory ───────────────────────────────────────────────
        target_joints = self._get_target_joints(elapsed)

        traj = JointTrajectory()
        traj.joint_names = self.JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = target_joints
        pt.time_from_start = Duration(sec=0, nanosec=100_000_000)  # 0.1 s
        traj.points.append(pt)
        self.arm_pub.publish(traj)

        # ── Track end-effector & publish markers every 5th tick ──────────
        self._track_ee()
        if int(elapsed * 20) % 5 == 0:
            self._publish_markers()


def main(args=None):
    rclpy.init(args=args)
    node = CoordinatedPathFollower()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        try:
            stop = Twist()
            node.cmd_vel_pub.publish(stop)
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
