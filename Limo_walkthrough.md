# Migrating Limo_cobot_sim → ROS 2 Jazzy & Gazebo Harmonic

## Summary

Successfully migrated the `limo_cobot_sim` workspace from ROS 1 / Gazebo Classic to **ROS 2 Jazzy** and **Gazebo Harmonic**. All 4 packages build cleanly, Gazebo Harmonic spawns the robot with `gz_ros2_control`, and MoveIt 2 `move_group` starts with OMPL planning.

---
### 1. Update Build System and Dependencies
- **`limo_description`**: Change `catkin` to `ament_cmake`. Remove ROS 1 dependencies.
- **`mycobot_description`**: Change `catkin` to `ament_cmake`. Remove ROS 1 dependencies.
- **`limo_gazebo_sim`**: Change `catkin` to `ament_cmake`. Add `ros_gz_sim`, `ros_gz_bridge`.
- **`limo_cobot_moveit`**: Change `catkin` to `ament_cmake`. Update MoveIt 1 dependencies to MoveIt 2 (`moveit_ros_move_group`, `moveit_kinematics`, etc.).

### 2. URDF and Gazebo Harmonic Porting
- Modify [limo_four_diff.xacro](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_description/urdf/limo_four_diff.xacro) and [mycobot_urdf.urdf](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/mycobot_description/urdf/mycobot/mycobot_urdf.urdf) to include the `<ros2_control>` tags using `gz_ros2_control/System` for Gazebo Harmonic.
- Remove old `gazebo_ros_control` plugins from URDF files (if present).
- Ensure continuous and revolute joints have proper `<command_interface>` (position) and `<state_interface>` (position, velocity) defined.

### 3. Launch Files Migration
- Convert XML ROS 1 launch files in `limo_gazebo_sim` and `limo_cobot_moveit` to ROS 2 Python launch files.
- In `limo_gazebo_sim`, setup `ros_gz_sim` node instead of `gazebo_ros` to launch Gazebo Harmonic.
- Spawn the robot using `ros_gz_sim` create node.
- Setup `ros_gz_bridge` for `/clock`, `/tf`, and sensor topics.
- Launch `robot_state_publisher` pulling the xacro output.

### 4. MoveIt 2 Migration
- Update `limo_cobot_moveit` SRDF to be compatible with MoveIt 2.
- Configure [controllers.yaml](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/config/ros_controllers.yaml) for `ros2_control` `JointTrajectoryController`.
- Create new Python launch files for MoveIt 2 ([move_group.launch.py](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/launch/move_group.launch.py), `spawn_controllers.launch.py`).
### 5. Coordinated Mobile-Arm Path Follower [NEW]
- Create `coordinated_path_follower.py` script in `limo_gazebo_sim` to:
  - Generate a target path (e.g., figure-8 or circle) in the `odom` frame.
  - Visualize the path using `visualization_msgs/Marker`.
  - Calculate base velocities (`cmd_vel`) and arm joint positions (`joint_trajectory`) simultaneously to track the path.
  - Coordinate the movement such that the base positions the arm to remain within its reachable workspace while the end-effector follows the global path

## Changes Made

### Build System (all 4 packages)
- Replaced `catkin` with `ament_cmake` in all [package.xml](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/package.xml) and [CMakeLists.txt](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/CMakeLists.txt)
- Added ROS 2 dependencies: `ros_gz_sim`, `ros_gz_bridge`, `gz_ros2_control`, `moveit_configs_utils`

### URDFs & Gazebo Plugins
- **[mycobot_urdf.urdf](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/mycobot_description/urdf/mycobot/mycobot_urdf.urdf)**: Added `<ros2_control>` tags for all 6 joints with `gz_ros2_control/GazeboSimSystem`
- **[limo_four_diff.gazebo](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_description/urdf/limo_four_diff.gazebo)**: Replaced `gazebo_ros_skid_steer_drive` with `gz-sim-diff-drive-system` and `gz_ros2_control-system`
- **[limo_gazebo.gazebo](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_description/urdf/limo_gazebo.gazebo)**: Replaced ROS 1 sensor plugins with Gazebo Harmonic native `gpu_lidar`, `depth_camera`, `imu` sensors using `gz-sim-sensors-system`

### Controller Configuration
- **[mycobot_controllers.yaml](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_gazebo_sim/config/mycobot_controllers.yaml)** [NEW]: `ros2_control` config for `joint_state_broadcaster` + `arm_controller` (JointTrajectoryController)
- **[ros2_controllers.yaml](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/config/ros2_controllers.yaml)** [NEW]: MoveIt-side controller definitions
- **[moveit_controllers.yaml](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/config/moveit_controllers.yaml)** [NEW]: `FollowJointTrajectory` action mapping for `arm_controller`

### MoveIt 2 Configuration
- **[limo_xacro.srdf](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/config/limo_xacro.srdf)**: Fixed robot name to `limo_mycobot`, removed invalid gripper group
- **[ompl_planning.yaml](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/config/ompl_planning.yaml)**: Added `planning_plugins` array and updated `request_adapters` to MoveIt 2 names

### Launch Files
- **[limo_cobot_sim.launch.py](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_gazebo_sim/launch/limo_cobot_sim.launch.py)** [NEW]: Launches Gazebo Harmonic, spawns robot, starts `ros_gz_bridge`, spawns controllers
- **[move_group.launch.py](file:///home/nuc2/limo_ws0/limo_cobot_sim/limo_cobot_moveit/launch/move_group.launch.py)** [NEW]: Launches MoveIt 2 `move_group` + RViz

---

## Validation Results

### Build
```
colcon build --symlink-install

```

### Gazebo Simulation
- ✅ Gazebo Harmonic launches with empty world
- ✅ Robot model spawned successfully
- ✅ `joint_state_broadcaster` loaded and activated
- ✅ `arm_controller` (JointTrajectoryController) loaded and activated
- ✅ Sensor topics: `/limo/scan`, `/limo/imu`, `/limo/depth_camera` bridged

### MoveIt 2
- ✅ OMPL planner loaded successfully
- ✅ All request adapters loaded
- ✅ MoveGroup reports "You can start planning now!"

---
pkill -f ros; pkill -f gz; pkill -f rviz; pkill -f move_group; pkill -f parameter_bridge
pkill -u $USER -f python3

## How to Use

```bash
# Terminal 1: Launch Gazebo simulation (Gazebo Harmonic opens and the `limo_mycobot` model is spawned correctly with physics enabled.)
cd ~/limo_ws0/limo_cobot_sim
source install/setup.bash
ros2 launch limo_gazebo_sim limo_cobot_sim.launch.py


# Terminal 2: Launch MoveIt 2
source install/setup.bash
ros2 launch limo_cobot_moveit move_group.launch.py

# Terminal 3: Launch MoveIt 2, interactive markers appear in RViz and that moving the arm successfully plans and executes the circular trajectory in Gazebo Harmonic.

python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_path_follower.py
   
# Terminal 3: Launch MoveIt 2, interactive markers appear in RViz and that moving the arm successfully plans and executes the straight line trajectory in Gazebo Harmonic.   
python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_straight_line.py

# Terminal 3: Launch MoveIt 2, interactive markers appear in RViz and that moving the arm successfully plans and executes the curved trajectory in Gazebo Harmonic.   
python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_random_curve.py

# Terminal: -Command to move forward only limo base (after Gazebo is fully running)
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}, angular: {z: 0.0}}" -r 10 
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "{linear: {x: -0.2}, angular: {z: 0.0}}" -r 10 
# Terminal: -Command to move for a perticular point (after Gazebo is fully running)

python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_goto_target.py --target-x 2.0 --target-y 2.5 --target-z 0.45

python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_ellipse_path.py
python3 install/limo_gazebo_sim/share/limo_gazebo_sim/scripts/ik_rectangle_path.py


# Drive forward while turning
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}, angular: {z: 0.2}}" -r 10

# Stop the base
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0}, angular: {z: 0.0}}"

# Terminal: -Command to move the arm (after Gazebo is fully running)
source install/setup.bash
ros2 topic pub --once /arm_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory "{joint_names: ['joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3', 'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6'], points: [{positions: [0.5, -0.5, 0.3, 0.0, 0.2, 0.0], time_from_start: {sec: 2, nanosec: 0}}]}"

# Move arm back to zero position
ros2 topic pub --once /arm_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory "{joint_names: ['joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3', 'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6'], points: [{positions: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], time_from_start: {sec: 2, nanosec: 0}}]}"

# Move the gripper to closing position
ros2 topic pub --once /mycobot_gripper_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory "{joint_names: ['gripper_controller'], points: [{positions: [-0.7], time_from_start: {sec: 2, nanosec: 0}}]}"

# Move the gripper to open position
ros2 topic pub --once /mycobot_gripper_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory "{joint_names: ['gripper_controller'], points: [{positions: [0.15], time_from_start: {sec: 2, nanosec: 0}}]}"

 scripts/coordinated_path_follower.py
 
 
 # Vertical approach from above (default)
ros2 run limo_gazebo_sim gripper_pick.py --target-x 1.0 --target-y 0.0 --target-z 0.3
# Horizontal approach (side grab)
ros2 run limo_gazebo_sim gripper_pick.py --target-x 0.8 --target-y 0.2 --target-z 0.2 --approach forward
# Auto-detect approach direction
ros2 run limo_gazebo_sim gripper_pick.py --target-x 0.5 --target-y 0.5 --target-z 0.35 --approach auto


ros2 run limo_gazebo_sim grasp_cylinder.py --target-x 1.8 --target-y 0.0 --target-z 0.40 --tcp-z-offset 0.095

# Baseline
ros2 run limo_gazebo_sim grasp_cylinder1.py --target-x 1.0 --target-y 0.0 --target-z 0.45 --tcp-z-offset 0.1
# Previously problematic height
ros2 run limo_gazebo_sim grasp_cylinder1.py --target-x 2.0 --target-y 0.0 --target-z 0.40 --tcp-z-offset 0.1
ros2 run limo_gazebo_sim grasp_cylinder2.py --target-x 1.5 --target-y 0.0 --target-z 0.30 --tcp-z-offset 0.096 (working command with tcp_world err=0.0083)
ros2 run limo_gazebo_sim grasp_cylinder2.py --target-x 1.5 --target-y 1.0 --target-z 0.26 --tcp-z-offset 0.096 (working command with tcp_world err=0.0083)

#MOTM pick & place on the go
ros2 run limo_gazebo_sim motm_pick.py --pick-x 1.0 --pick-y 0.0 --pick-z 0.3 --place-x 2.5 --place-y 0.0 --place-z 0.3
ros2 run limo_gazebo_sim motm_pick.py --pick-x 2.0 --pick-y 0.0 --pick-z 0.3 --place-x 3.5 --place-y 0.0 --place-z 0.3

ros2 run limo_gazebo_sim motm_pick.py \ --pick-x 3.5 --pick-y 0.5 --pick-z 0.25 \ --place-x 4.5 --place-y 0.5 --place-z 0.35


#osqp reactive solver with obstacle avoidance
ros2 run limo_gazebo_sim limo_reactive_wbc.py --target-x 3.5 --target-y 2.5 --target-z 0.3 --w-obs 15.0

#swamping object 

# QP based the new WBC controller, with STAA*:
ros2 run limo_gazebo_sim limo_reactive_STAA_wbc.py --target-x 1.5 --target-y 0.5 --target-z 0.3

ros2 run limo_gazebo_sim limo_reactive_STAA_wbc_manipulability.py --target-x 0.5 --target-y -0.5 --target-z 0.3

# After correcting the arm mount offset in urdf
base_footprint_to_j1 90° rotation offset to the KDL chain, the IK chain started at joint1 (15cm above the ground). 
 # 0. base_footprint to joint1 — 90° yaw to match physical arm mounting
    chain.addSegment(PyKDL.Segment("base_footprint_to_j1", PyKDL.Joint(PyKDL.Joint.Fixed),
        PyKDL.Frame(R(0, 0, 1.57079633), PyKDL.Vector(0, 0, 0.15))))
        
The old code compensated by subtracted 0.15m from the target Z coordinate (lz - self.BASE_TO_JOINT1_Z) so we should remove the line

grasp_z = lz-self.BASE_TO_JOINT1_Z

```bash
ros2 run limo_gazebo_sim limo_reactiveWBC_3Dgrasp.py --target-x 1.0 --target-y 0.0 --target-z 0.3 --box-width 0.04 --box-height 0.3
```

```bash
ros2 run limo_gazebo_sim limo_reactivewbc_STAA_manipulability_grasp.py --target-x 1.0 --target-y 0.0 --target-z 0.4
```


# Walkthrough: `motm_random_pickplace.py`

I have successfully created the requested script that implements lane-free, on-the-move manipulation using Artificial Potential Fields (APF) and a Whole-Body Control (WBC) Quadratic Programming (QP) solver.

## What was implemented

1. **New Script Created**: `/home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_gazebo_sim/scripts/motm_random_pickplace.py`
2. **Jazzy & Gazebo Integration**: The script is fully adapted for your ROS Jazzy environment, using `JointTrajectory` commands to drive the simulated joints and subscribing to `/joint_states` and `/odom`.
3. **APF Obstacle Avoidance**: It subscribes to `/limo/scan` and computes a repulsive vector (including a vortex field to smoothly dodge rather than just stop) from the closest obstacle.
4. **Lane-Free Navigation**: 
   - Instead of driving strictly along a planned line, the base's attractive force is drawn directly towards a standoff waypoint adjacent to the pick or place target.
5. **Continuous "On-The-Move" Behavior**: 
   - During the `TRACK_PICK` phase, the arm holds the TCP at the global pick location.
   - At the exact same time, the base's goal switches to the *place location*, ensuring the base never stops and continues its journey while the arm stretches back to grasp.
6. **Manipulability Maximization**: The WBC QP solver projects the manipulability gradient into the null space, keeping the arm in a comfortable kinematic configuration and out of singularity while it stretches to hold the TCP stationary.

## How to use

You can run the script via ROS 2 in your simulation environment:

```bash
ros2 run limo_gazebo_sim motm_random_pickplace.py \
    --pick-x 1.0 --pick-y 0.0 --pick-z 0.3 \
    --place-x 2.5 --place-y 0.5 --place-z 0.3 \
    --drive-speed 0.07 --lateral-offset 0.25
```
python3 /home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_gazebo_sim/scripts/motm_random_pickplace.py --pick-x 1.0 --pick-y 0.0 --pick-z 0.3 --place-x 2.5 --place-y 0.0 --place-z 0.3 --drive-speed 0.07 --lateral-offset 0.25

> [!TIP]
> The `--lateral-offset` defines how far to the side of the target the base will try to drive. If you find the robot is colliding with the target object, you can increase this offset.

## Next Steps

Since this involves a highly dynamic transition (switching base goals simultaneously while grasping), you may need to tune the approach distances in the code (e.g., `dist_to_target < 0.45` before switching to `TRACK_PICK`) depending on the `drive_speed` you select, to ensure the arm has enough time to close the gripper before the base drives too far away.

python3 /home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_gazebo_sim/scripts/motm_random_pickplace.py --pick-x 1.5 --pick-y 1.0 --pick-z 0.2 --place-x 3.0 --place-y 0.5 --place-z 0.11 --drive-speed 0.1 --lateral-offset 0.25

python3 /home/nuc2/limo_ws0/limo_cobot_sim/limo_mycobot/limo/limo_gazebo_sim/scripts/motm_positiveY_pickplace.py --pick-x 1.5 --pick-y 1.0 --pick-z 0.2 --place-x 3.0 --place-y 0.5 --place-z 0.11 --drive-speed 0.1 --lateral-offset 0.25


