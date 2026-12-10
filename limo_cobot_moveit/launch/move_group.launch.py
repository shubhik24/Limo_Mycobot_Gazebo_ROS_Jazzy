import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

def generate_launch_description():
    limo_desc_share = get_package_share_directory("limo_description")

    # Build the URDF from xacro
    robot_description_content = Command(
        [
            PathJoinSubstitution([FindExecutable(name='xacro')]),
            ' ',
            PathJoinSubstitution([limo_desc_share, 'urdf', 'limo_mycobot.xacro']),
        ]
    )

    moveit_config = (
        MoveItConfigsBuilder("limo_mycobot", package_name="limo_cobot_moveit")
        .robot_description(
            file_path=os.path.join(limo_desc_share, "urdf", "limo_mycobot.xacro"),
        )
        .robot_description_semantic(file_path="config/limo_xacro.srdf")
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )

    # Start the actual move_group node
    run_move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[moveit_config.to_dict(), {'use_sim_time': True}],
    )

    # RViz
    rviz_config_file = os.path.join(get_package_share_directory("limo_cobot_moveit"), "launch", "moveit.rviz")
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        arguments=["-d", rviz_config_file],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.planning_pipelines,
            moveit_config.robot_description_kinematics,
            {'use_sim_time': True}
        ],
    )

    return LaunchDescription([
        run_move_group_node,
        rviz_node,
    ])
