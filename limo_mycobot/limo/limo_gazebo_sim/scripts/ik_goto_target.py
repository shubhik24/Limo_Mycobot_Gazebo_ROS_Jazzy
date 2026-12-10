#!/usr/bin/env python3
"""
Manipulability-Optimal Point-to-Point Controller for Limo + MyCobot.

Given a target EE position in world frame, this script:
  1. Computes the optimal base pose that maximizes arm manipulability
     while minimizing travel distance.
  2. Drives the non-holonomic base along the shortest path (rotate-translate-rotate).
  3. Solves arm IK with null-space manipulability maximization.
  4. Holds and reports final metrics.

Usage:
    python3 ik_goto_target.py --target-x 1.0 --target-y 0.5 --target-z 0.45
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
# KDL Chain  (identical to proven ik_random_curve.py version)
# ═════════════════════════════════════════════════════════════════════════
def build_mycobot_chain() -> PyKDL.Chain:
    chain = PyKDL.Chain()
    R = PyKDL.Rotation.RPY

    # Split every URDF <joint> into two KDL segments:
    # 1. Fixed joint with the URDF <origin> offset.
    # 2. Active joint with identity frame for the rotation.

    # 0. base_footprint to joint1
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 1.57079633), PyKDL.Vector(0, 0, 0.15))))

    # joint2_to_joint1
    chain.addSegment(PyKDL.Segment("o1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(0, 0, 0.13156))))
    chain.addSegment(PyKDL.Segment("s1", PyKDL.Joint("j1", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # joint3_to_joint2
    chain.addSegment(PyKDL.Segment("o2", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 1.5708, -1.5708), PyKDL.Vector(0, 0, 0))))
    chain.addSegment(PyKDL.Segment("s2", PyKDL.Joint("j2", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # joint4_to_joint3
    chain.addSegment(PyKDL.Segment("o3", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 0), PyKDL.Vector(-0.1104, 0, 0))))
    chain.addSegment(PyKDL.Segment("s3", PyKDL.Joint("j3", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # joint5_to_joint4
    chain.addSegment(PyKDL.Segment("o4", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, -1.5708), PyKDL.Vector(-0.096, 0, 0.06462))))
    chain.addSegment(PyKDL.Segment("s4", PyKDL.Joint("j4", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # joint6_to_joint5
    chain.addSegment(PyKDL.Segment("o5", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(1.5708, -1.5708, 0), PyKDL.Vector(0, -0.07318, 0))))
    chain.addSegment(PyKDL.Segment("s5", PyKDL.Joint("j5", PyKDL.Joint.RotZ), PyKDL.Frame()))

    # joint6output_to_joint6
    chain.addSegment(PyKDL.Segment("o6", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(-1.5708, 0, 0), PyKDL.Vector(0, 0.0456, 0))))
    chain.addSegment(PyKDL.Segment("s6", PyKDL.Joint("j6", PyKDL.Joint.RotZ), PyKDL.Frame()))

    return chain


# ═════════════════════════════════════════════════════════════════════════
# ManipIK — IK solver with manipulability computation
# ═════════════════════════════════════════════════════════════════════════
class ManipIK:
    """Damped-Least-Squares IK with Jacobian-based manipulability index."""

    def __init__(self, chain, damping=0.01, max_iter=500, eps=1e-3):
        self.chain = chain
        self.n = self.chain.getNrOfJoints()
        self.fk = PyKDL.ChainFkSolverPos_recursive(self.chain)
        self.jac_solver = PyKDL.ChainJntToJacSolver(self.chain)
        self.damping = damping
        self.max_iter = max_iter
        self.eps = eps

    def forward(self, q):
        """Forward kinematics: returns (x, y, z) of EE."""
        qa = PyKDL.JntArray(self.n)
        for i in range(self.n):
            qa[i] = float(q[i])
        f = PyKDL.Frame()
        self.fk.JntToCart(qa, f)
        return f.p.x(), f.p.y(), f.p.z()

    def jacobian(self, q):
        """Compute the 6×n Jacobian, return only the 3×n position rows."""
        qa = PyKDL.JntArray(self.n)
        for i in range(self.n):
            qa[i] = float(q[i])
        jac = PyKDL.Jacobian(self.n)
        self.jac_solver.JntToJac(qa, jac)
        J = np.zeros((3, self.n))
        for r in range(3):
            for c in range(self.n):
                J[r, c] = jac[r, c]
        return J

    def manipulability(self, q):
        """Yoshikawa's manipulability index: μ = √det(J·Jᵀ)."""
        J = self.jacobian(q)
        JJt = J @ J.T
        det = np.linalg.det(JJt)
        return math.sqrt(max(det, 0.0))

    def manipulability_gradient(self, q, delta=1e-4):
        """Numerical gradient of manipulability w.r.t. joint angles."""
        grad = np.zeros(self.n)
        mu0 = self.manipulability(q)
        for i in range(self.n):
            q_plus = list(q)
            q_plus[i] += delta
            grad[i] = (self.manipulability(q_plus) - mu0) / delta
        return grad

    def solve(self, target, q_seed):
        """Standard DLS IK (position-only, 3-DOF task)."""
        q = PyKDL.JntArray(self.n)
        for i in range(self.n):
            q[i] = float(q_seed[i])

        lam2 = self.damping ** 2
        for _ in range(self.max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            e = np.array([target[0] - f.p.x(), target[1] - f.p.y(),
                          target[2] - f.p.z()])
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
                while q[i] > 3.14:
                    q[i] -= 6.28
                while q[i] < -3.14:
                    q[i] += 6.28

        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        e_final = np.array([target[0] - f.p.x(), target[1] - f.p.y(),
                            target[2] - f.p.z()])
        final_err = np.linalg.norm(e_final)
        return ([q[i] for i in range(self.n)] if final_err < 0.005 else None), final_err

    def solve_with_manipulability(self, target, q_seed, k_null=0.1):
        """DLS IK with null-space manipulability maximization.

        Uses the 3-DOF redundancy (6 joints, 3-DOF position task) to push
        joint angles towards higher manipulability without disturbing EE position.
        """
        q = PyKDL.JntArray(self.n)
        for i in range(self.n):
            q[i] = float(q_seed[i])

        lam2 = self.damping ** 2
        for _ in range(self.max_iter):
            f = PyKDL.Frame()
            self.fk.JntToCart(q, f)
            e = np.array([target[0] - f.p.x(), target[1] - f.p.y(),
                          target[2] - f.p.z()])
            err = np.linalg.norm(e)
            if err < self.eps:
                # Converged — apply one final null-space push
                q_list = [q[i] for i in range(self.n)]
                J = self.jacobian(q_list)
                Jpinv = J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(3))
                N = np.eye(self.n) - Jpinv @ J
                grad_mu = self.manipulability_gradient(q_list)
                dq_null = k_null * N @ grad_mu
                for i in range(self.n):
                    q[i] += dq_null[i]
                    while q[i] > 3.14:
                        q[i] -= 6.28
                    while q[i] < -3.14:
                        q[i] += 6.28
                return [q[i] for i in range(self.n)], err

            jac = PyKDL.Jacobian(self.n)
            self.jac_solver.JntToJac(q, jac)
            J = np.zeros((3, self.n))
            for r in range(3):
                for c in range(self.n):
                    J[r, c] = jac[r, c]

            # Primary: position correction
            Jpinv = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), np.eye(3))
            dq_primary = Jpinv @ e

            # Secondary: null-space manipulability gradient
            N = np.eye(self.n) - Jpinv @ J
            q_list = [q[i] for i in range(self.n)]
            grad_mu = self.manipulability_gradient(q_list)
            dq_null = k_null * N @ grad_mu

            dq = dq_primary + dq_null
            max_dq = np.max(np.abs(dq))
            if max_dq > 0.2:
                dq *= 0.2 / max_dq
            for i in range(self.n):
                q[i] += dq[i]
                while q[i] > 3.14:
                    q[i] -= 6.28
                while q[i] < -3.14:
                    q[i] += 6.28

        f = PyKDL.Frame()
        self.fk.JntToCart(q, f)
        e_final = np.array([target[0] - f.p.x(), target[1] - f.p.y(),
                            target[2] - f.p.z()])
        final_err = np.linalg.norm(e_final)
        return ([q[i] for i in range(self.n)] if final_err < 0.005 else None), final_err


# ═════════════════════════════════════════════════════════════════════════
# Main Node
# ═════════════════════════════════════════════════════════════════════════
class IKGotoTarget(Node):

    JOINT_NAMES = [
        'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
        'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
    ]
    N_JOINTS = 6
    BASE_TO_JOINT1_Z = 0.15  # URDF offset from base_footprint to joint1

    # State machine phases
    PHASE_WAIT_ODOM = 0
    PHASE_INIT_DELAY = 7
    PHASE_PLAN = 1
    PHASE_ROTATE_TO = 2
    PHASE_DRIVE = 3
    PHASE_ROTATE_FINAL = 4
    PHASE_REACH = 5
    PHASE_HOLD = 6

    def __init__(self, target_world):
        super().__init__('ik_goto_target',
                         parameter_overrides=[
                             rclpy.parameter.Parameter(
                                 'use_sim_time',
                                 rclpy.Parameter.Type.BOOL, True),
                         ])

        self.target_world = target_world  # (tx, ty, tz) in world/odom frame
        self.get_logger().info(
            f'Target EE world position: ({target_world[0]:.3f}, '
            f'{target_world[1]:.3f}, {target_world[2]:.3f})')

        # ── IK engine ────────────────────────────────────────────────────
        self.ik = ManipIK(build_mycobot_chain())
        home_ee = self.ik.forward([0.0] * self.N_JOINTS)
        self.home_ee_base = (home_ee[0], home_ee[1], home_ee[2])
        self.get_logger().info(
            f'FK home EE (base_footprint): '
            f'x={self.home_ee_base[0]:.4f} y={self.home_ee_base[1]:.4f} '
            f'z={self.home_ee_base[2]:.4f}')

        # ── State ────────────────────────────────────────────────────────
        self.phase = self.PHASE_WAIT_ODOM
        self.odom_received = False
        self.base_x, self.base_y, self.base_theta = 0.0, 0.0, 0.0
        self.last_sol = [-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.ee_trail_world = []
        self.base_trail_world = []

        # Optimal base target (computed in PLAN phase)
        self.opt_bx, self.opt_by, self.opt_bth = 0.0, 0.0, 0.0
        self.opt_manip = 0.0
        self.opt_q = [0.0] * self.N_JOINTS
        self.candidate_poses = []  # for visualization

        # Metrics
        self.total_base_dist = 0.0
        self.prev_base_x, self.prev_base_y = 0.0, 0.0
        self.final_manip = 0.0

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

        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz
        self.get_logger().info('Goto-target node ready. Waiting for odometry...')

    # ─── Coordinate transforms ───────────────────────────────────────────
    def _base_to_world(self, lx, ly, lz, bx, by, bth):
        c, s = math.cos(bth), math.sin(bth)
        return bx + c * lx - s * ly, by + s * lx + c * ly, lz

    def _world_to_base(self, wx, wy, wz):
        dx, dy = wx - self.base_x, wy - self.base_y
        c, s = math.cos(-self.base_theta), math.sin(-self.base_theta)
        return c * dx - s * dy, s * dx + c * dy, wz

    # ─── Odometry callback ───────────────────────────────────────────────
    def _odom_cb(self, msg: Odometry):
        self.odom_received = True
        self.base_x = msg.pose.pose.position.x
        self.base_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.base_theta = math.atan2(siny_cosp, cosy_cosp)

        # Broadcast odom → base_footprint TF from real physics
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_footprint'
        t.transform.translation.x = self.base_x
        t.transform.translation.y = self.base_y
        t.transform.translation.z = 0.0
        t.transform.rotation = q
        self.tf_broadcaster.sendTransform(t)

    # ─── Angle wrapping ─────────────────────────────────────────────────
    @staticmethod
    def _wrap_angle(a):
        while a > math.pi:
            a -= 2 * math.pi
        while a < -math.pi:
            a += 2 * math.pi
        return a

    # ─── Optimal base pose search ────────────────────────────────────────
    def _find_optimal_base_pose(self):
        """Grid-search a ring of candidate base positions around the target.

        For each candidate (bx, by, bθ), solve IK for the target in arm-local
        coordinates, compute manipulability, and score against travel distance.
        """
        tx, ty, tz = self.target_world
        bx0, by0 = self.base_x, self.base_y

        # Arm reach parameters (from FK analysis: EE is ~0.16m from joint1 in XY)
        r_min, r_max = 0.12, 0.28
        r_steps = 4
        theta_steps = 24  # every 15°

        best_score = -float('inf')
        best_pose = (bx0, by0, self.base_theta)
        best_manip = 0.0
        best_q = [0.0] * self.N_JOINTS
        candidates = []

        for ri in range(r_steps):
            r = r_min + (r_max - r_min) * ri / max(r_steps - 1, 1)
            for ti in range(theta_steps):
                angle = 2 * math.pi * ti / theta_steps

                # Candidate base XY: place base at distance r from target
                cbx = tx - r * math.cos(angle)
                cby = ty - r * math.sin(angle)
                # Face the target: bθ points from base toward target
                cbth = math.atan2(ty - cby, tx - cbx)

                # Transform target into candidate base's local frame
                dx, dy = tx - cbx, ty - cby
                c, s = math.cos(-cbth), math.sin(-cbth)
                lx = c * dx - s * dy
                ly = s * dx + c * dy
                lz = tz

                # IK target in base_footprint frame
                ik_target = (lx, ly, lz)

                # Solve IK
                sol, err = self.ik.solve(ik_target, self.last_sol)
                if sol is None:
                    candidates.append((cbx, cby, cbth, 0.0, False))
                    continue

                # Compute manipulability
                mu = self.ik.manipulability(sol)

                # Travel distance from current base position
                dist = math.hypot(cbx - bx0, cby - by0)

                candidates.append((cbx, cby, cbth, mu, True))

                # Normalize and score
                # α=0.6 for manipulability, (1-α)=0.4 for distance penalty
                # We normalize distance by a reference of 3m
                score = 0.6 * mu - 0.4 * (dist / 3.0)

                if score > best_score:
                    best_score = score
                    best_pose = (cbx, cby, cbth)
                    best_manip = mu
                    best_q = sol

        self.candidate_poses = candidates
        self.opt_bx, self.opt_by, self.opt_bth = best_pose
        self.opt_manip = best_manip
        self.opt_q = best_q

        dist_to_opt = math.hypot(self.opt_bx - bx0, self.opt_by - by0)
        self.get_logger().info(
            f'Optimal base pose: ({self.opt_bx:.3f}, {self.opt_by:.3f}, '
            f'θ={math.degrees(self.opt_bth):.1f}°) | '
            f'μ={best_manip:.4f} | dist={dist_to_opt:.3f}m')

    # ─── EE tracking ─────────────────────────────────────────────────────
    def _track_ee_and_get_error(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                'base_footprint', 'joint6_flange', rclpy.time.Time())
            lx = tf.transform.translation.x
            ly = tf.transform.translation.y
            lz = tf.transform.translation.z
            ex, ey, ez = self._base_to_world(
                lx, ly, lz, self.base_x, self.base_y, self.base_theta)
            self.ee_trail_world.append((ex, ey, ez))
            if len(self.ee_trail_world) > 2000:
                self.ee_trail_world = self.ee_trail_world[-2000:]
            tx, ty, tz = self.target_world
            return math.sqrt((ex - tx)**2 + (ey - ty)**2 + (ez - tz)**2)
        except Exception:
            return float('inf')

    # ─── Marker publishing ───────────────────────────────────────────────
    def _publish_markers(self):
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()
        tx, ty, tz = self.target_world

        # 1) Target point (red sphere)
        tgt = Marker()
        tgt.header = Header(stamp=now, frame_id='odom')
        tgt.ns = 'target'
        tgt.id = 0
        tgt.type = Marker.SPHERE
        tgt.action = Marker.ADD
        tgt.scale.x = tgt.scale.y = tgt.scale.z = 0.03
        tgt.color = ColorRGBA(r=1.0, g=0.1, b=0.1, a=1.0)
        tgt.pose.position = Point(x=tx, y=ty, z=tz)
        tgt.pose.orientation.w = 1.0
        ma.markers.append(tgt)

        # 2) Optimal base position (green sphere on ground)
        if self.phase >= self.PHASE_ROTATE_TO:
            opt = Marker()
            opt.header = Header(stamp=now, frame_id='odom')
            opt.ns = 'optimal_base'
            opt.id = 0
            opt.type = Marker.CYLINDER
            opt.action = Marker.ADD
            opt.scale.x = opt.scale.y = 0.08
            opt.scale.z = 0.005
            opt.color = ColorRGBA(r=0.0, g=1.0, b=0.3, a=0.8)
            opt.pose.position = Point(x=self.opt_bx, y=self.opt_by, z=0.003)
            opt.pose.orientation.w = 1.0
            ma.markers.append(opt)

            # Direction arrow from optimal base to target
            arr = Marker()
            arr.header = Header(stamp=now, frame_id='odom')
            arr.ns = 'opt_direction'
            arr.id = 0
            arr.type = Marker.ARROW
            arr.action = Marker.ADD
            arr.scale.x = 0.005
            arr.scale.y = 0.01
            arr.scale.z = 0.01
            arr.color = ColorRGBA(r=0.0, g=0.8, b=1.0, a=0.9)
            arr.points.append(Point(x=self.opt_bx, y=self.opt_by, z=0.05))
            arr.points.append(Point(x=tx, y=ty, z=tz))
            ma.markers.append(arr)

        # 3) Candidate ring (small white dots for reachable, red for unreachable)
        for idx, (cx, cy, cth, mu, ok) in enumerate(self.candidate_poses):
            cm = Marker()
            cm.header = Header(stamp=now, frame_id='odom')
            cm.ns = 'candidates'
            cm.id = idx
            cm.type = Marker.SPHERE
            cm.action = Marker.ADD
            cm.scale.x = cm.scale.y = cm.scale.z = 0.008
            if ok:
                # Color intensity proportional to manipulability
                intensity = min(mu / max(self.opt_manip, 1e-6), 1.0)
                cm.color = ColorRGBA(
                    r=1.0 - intensity, g=intensity, b=0.3, a=0.6)
            else:
                cm.color = ColorRGBA(r=0.5, g=0.1, b=0.1, a=0.3)
            cm.pose.position = Point(x=cx, y=cy, z=0.01)
            cm.pose.orientation.w = 1.0
            ma.markers.append(cm)

        # 4) Base trail (blue line)
        if len(self.base_trail_world) > 1:
            trail = Marker()
            trail.header = Header(stamp=now, frame_id='odom')
            trail.ns = 'base_trail'
            trail.id = 0
            trail.type = Marker.LINE_STRIP
            trail.action = Marker.ADD
            trail.scale.x = 0.006
            trail.color = ColorRGBA(r=0.2, g=0.4, b=1.0, a=0.9)
            trail.pose.orientation.w = 1.0
            for bx, by in self.base_trail_world:
                trail.points.append(Point(x=bx, y=by, z=0.01))
            ma.markers.append(trail)

        # 5) EE trail (green line)
        if len(self.ee_trail_world) > 1:
            ee_trail = Marker()
            ee_trail.header = Header(stamp=now, frame_id='odom')
            ee_trail.ns = 'ee_trail'
            ee_trail.id = 0
            ee_trail.type = Marker.LINE_STRIP
            ee_trail.action = Marker.ADD
            ee_trail.scale.x = 0.004
            ee_trail.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
            ee_trail.pose.orientation.w = 1.0
            for ex, ey, ez in self.ee_trail_world:
                ee_trail.points.append(Point(x=ex, y=ey, z=ez))
            ma.markers.append(ee_trail)

        # 6) Current EE (yellow sphere)
        if self.ee_trail_world:
            ex, ey, ez = self.ee_trail_world[-1]
            ee_m = Marker()
            ee_m.header = Header(stamp=now, frame_id='odom')
            ee_m.ns = 'ee_actual'
            ee_m.id = 0
            ee_m.type = Marker.SPHERE
            ee_m.action = Marker.ADD
            ee_m.scale.x = ee_m.scale.y = ee_m.scale.z = 0.015
            ee_m.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0)
            ee_m.pose.position = Point(x=ex, y=ey, z=ez)
            ee_m.pose.orientation.w = 1.0
            ma.markers.append(ee_m)

        # 7) Info text
        info = Marker()
        info.header = Header(stamp=now, frame_id='odom')
        info.ns = 'info_text'
        info.id = 0
        info.type = Marker.TEXT_VIEW_FACING
        info.action = Marker.ADD
        info.scale.z = 0.04
        info.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        info.pose.position = Point(x=tx, y=ty, z=tz + 0.1)
        info.pose.orientation.w = 1.0
        phase_names = ['WAIT', 'PLAN', 'ROTATE→', 'DRIVE', 'ROTATE_FINAL',
                       'REACH', 'HOLD']
        info.text = (
            f'Phase: {phase_names[self.phase]} | '
            f'μ={self.final_manip:.4f} | '
            f'dist={self.total_base_dist:.3f}m')
        ma.markers.append(info)

        self.marker_pub.publish(ma)

    # ═════════════════════════════════════════════════════════════════════
    # MAIN CONTROL LOOP
    # ═════════════════════════════════════════════════════════════════════
    def control_loop(self):
        # ── Phase 0: Wait for odometry ───────────────────────────────────
        if self.phase == self.PHASE_WAIT_ODOM:
            if not self.odom_received:
                return
            self.get_logger().info(
                f'Odometry received! Base at ({self.base_x:.3f}, '
                f'{self.base_y:.3f}, θ={math.degrees(self.base_theta):.1f}°)')
            self.prev_base_x = self.base_x
            self.prev_base_y = self.base_y
            
            self.get_logger().info('Rotating arm to forward CARRY_POSE.')
            traj = JointTrajectory(joint_names=self.JOINT_NAMES)
            pt = JointTrajectoryPoint(positions=[-1.57079633, 0.0, 0.0, 0.0, 0.0, 0.0], time_from_start=Duration(sec=2))
            traj.points.append(pt)
            self.arm_pub.publish(traj)
            
            self.phase = self.PHASE_INIT_DELAY
            self.init_start_time = self.get_clock().now()
            return
            
        if self.phase == self.PHASE_INIT_DELAY:
            if (self.get_clock().now() - self.init_start_time).nanoseconds > 2.5e9:
                self.phase = self.PHASE_PLAN
            return

        # Accumulate base distance travelled
        step_dist = math.hypot(
            self.base_x - self.prev_base_x, self.base_y - self.prev_base_y)
        self.total_base_dist += step_dist
        self.prev_base_x = self.base_x
        self.prev_base_y = self.base_y
        self.base_trail_world.append((self.base_x, self.base_y))
        if len(self.base_trail_world) > 5000:
            self.base_trail_world = self.base_trail_world[-5000:]

        # ── Phase 1: Plan optimal base pose ──────────────────────────────
        if self.phase == self.PHASE_PLAN:
            self._find_optimal_base_pose()
            self.phase = self.PHASE_ROTATE_TO
            self.get_logger().info('Phase → ROTATE_TO: Turning to face optimal pose...')
            self._publish_markers()
            return

        # ── Phase 2: Rotate in place to face the optimal base position ───
        if self.phase == self.PHASE_ROTATE_TO:
            heading_to_opt = math.atan2(
                self.opt_by - self.base_y, self.opt_bx - self.base_x)
            angle_err = self._wrap_angle(heading_to_opt - self.base_theta)

            if abs(angle_err) < 0.05:  # ~3°
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_DRIVE
                self.get_logger().info('Phase → DRIVE: Driving to optimal pose...')
            else:
                twist = Twist()
                twist.angular.z = max(min(2.0 * angle_err, 0.8), -0.8)
                self.cmd_vel_pub.publish(twist)

            self._track_ee_and_get_error()
            self._publish_markers()
            return

        # ── Phase 3: Drive forward to the optimal base position ──────────
        if self.phase == self.PHASE_DRIVE:
            dx = self.opt_bx - self.base_x
            dy = self.opt_by - self.base_y
            dist_to_opt = math.hypot(dx, dy)

            if dist_to_opt < 0.02:  # 2 cm
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_ROTATE_FINAL
                self.get_logger().info(
                    'Phase → ROTATE_FINAL: Aligning to optimal heading...')
            else:
                heading = math.atan2(dy, dx)
                angle_err = self._wrap_angle(heading - self.base_theta)
                twist = Twist()
                twist.linear.x = min(0.15, 0.8 * dist_to_opt)
                twist.angular.z = max(min(2.0 * angle_err, 0.8), -0.8)
                self.cmd_vel_pub.publish(twist)

            self._track_ee_and_get_error()
            self._publish_markers()
            return

        # ── Phase 4: Final rotation to optimal heading ───────────────────
        if self.phase == self.PHASE_ROTATE_FINAL:
            angle_err = self._wrap_angle(self.opt_bth - self.base_theta)

            if abs(angle_err) < 0.05:  # ~3°
                self.cmd_vel_pub.publish(Twist())
                self.phase = self.PHASE_REACH
                self.get_logger().info(
                    'Phase → REACH: Solving IK with manipulability maximization...')
            else:
                twist = Twist()
                twist.angular.z = max(min(2.0 * angle_err, 0.8), -0.8)
                self.cmd_vel_pub.publish(twist)

            self._track_ee_and_get_error()
            self._publish_markers()
            return

        # ── Phase 5: Reach — IK with manipulability maximization ─────────
        if self.phase == self.PHASE_REACH:
            tx, ty, tz = self.target_world
            lx, ly, lz = self._world_to_base(tx, ty, tz)

            ik_target = (lx, ly, lz)
            sol, err = self.ik.solve_with_manipulability(
                ik_target, self.last_sol, k_null=0.1)

            if sol is not None:
                self.last_sol = sol
                self.final_manip = self.ik.manipulability(sol)

                traj = JointTrajectory()
                traj.joint_names = self.JOINT_NAMES
                pt = JointTrajectoryPoint()
                pt.positions = sol
                pt.time_from_start = Duration(sec=0, nanosec=200_000_000)
                traj.points.append(pt)
                self.arm_pub.publish(traj)

                ee_err = self._track_ee_and_get_error()
                if ee_err < 0.005:  # 5 mm
                    self.phase = self.PHASE_HOLD
                    self.get_logger().info(
                        f'Phase → HOLD: Target reached! '
                        f'EE error={ee_err*1000:.1f}mm | '
                        f'μ={self.final_manip:.4f} | '
                        f'Total base dist={self.total_base_dist:.3f}m')
                else:
                    self.get_logger().info(
                        f'REACH: IK err={err*1000:.1f}mm | '
                        f'EE err={ee_err*1000:.1f}mm | '
                        f'μ={self.final_manip:.4f}',
                        throttle_duration_sec=1.0)
            else:
                self.get_logger().warn(
                    f'IK failed for target ({ik_target[0]:.3f}, '
                    f'{ik_target[1]:.3f}, {ik_target[2]:.3f})',
                    throttle_duration_sec=1.0)

            # Keep base still
            self.cmd_vel_pub.publish(Twist())
            self._publish_markers()
            return

        # ── Phase 6: Hold ────────────────────────────────────────────────
        if self.phase == self.PHASE_HOLD:
            self.cmd_vel_pub.publish(Twist())
            self._track_ee_and_get_error()
            self._publish_markers()
            return


# ═════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Manipulability-optimal point-to-point mobile manipulator controller')
    parser.add_argument('--target-x', type=float, default=1.0,
                        help='Target EE X position in world frame (default: 1.0)')
    parser.add_argument('--target-y', type=float, default=0.5,
                        help='Target EE Y position in world frame (default: 0.5)')
    parser.add_argument('--target-z', type=float, default=0.45,
                        help='Target EE Z position in world frame (default: 0.45)')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    target = (args.target_x, args.target_y, args.target_z)
    node = IKGotoTarget(target)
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
