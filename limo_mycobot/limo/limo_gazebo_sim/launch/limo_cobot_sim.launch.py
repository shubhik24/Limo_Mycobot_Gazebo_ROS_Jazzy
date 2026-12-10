import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node

def generate_launch_description():
    pkg_share = get_package_share_directory('limo_gazebo_sim')
    limo_desc_share = get_package_share_directory('limo_description')
    mycobot_desc_share = get_package_share_directory('mycobot_description')

    # Gazebo Harmonic needs GZ_SIM_RESOURCE_PATH to resolve package:// mesh URIs
    # Point to the parent of each share directory so model://limo_description/... resolves
    gz_resource_path = os.pathsep.join([
        os.path.dirname(limo_desc_share),      # .../install/share (contains limo_description/)
        os.path.dirname(mycobot_desc_share),    # .../install/share (contains mycobot_description/)
        os.environ.get('GZ_SIM_RESOURCE_PATH', ''),
    ])

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    
    # Process the URDF with xacro
    robot_description_content = Command(
        [
            PathJoinSubstitution([FindExecutable(name='xacro')]),
            ' ',
            PathJoinSubstitution([limo_desc_share, 'urdf', 'limo_mycobot.xacro']),
        ]
    )
    robot_description = {'robot_description': robot_description_content}

    # Gazebo Harmonic sim
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [os.path.join(get_package_share_directory('ros_gz_sim'),
                          'launch', 'gz_sim.launch.py')]),
        launch_arguments={'gz_args': '-r empty.sdf'}.items()
    )

    # Spawn robot in Gazebo
    create_entity = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=['-string', robot_description_content,
                   '-name', 'limo_mycobot',
                   '-allow_renaming', 'true',
                   '-x', '0.0', '-y', '0.0', '-z', '0.0', '-Y', '0.0']
    )

    # Robot State Publisher
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[robot_description, {'use_sim_time': use_sim_time}]
    )

    # ros_gz_bridge for /clock, sensor topics, and cmd_vel/odom
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/world/empty/model/limo_mycobot/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/limo/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/limo/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/limo/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image',
            '/limo/depth_camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo'
        ],
        remappings=[
            ('/world/empty/model/limo_mycobot/joint_state', '/joint_states'),
        ],
        output='screen'
    )

    # ROS 2 Control joint state broadcaster
    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager',
                   '--controller-manager-timeout', '30', '--switch-timeout', '30'],
    )

    # Limo MyCobot Arm Controller
    arm_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['arm_controller', '-c', '/controller_manager',
                   '--controller-manager-timeout', '30', '--switch-timeout', '30'],
    )

    # MyCobot Gripper Controller
    gripper_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['mycobot_gripper_controller', '-c', '/controller_manager',
                   '--controller-manager-timeout', '30', '--switch-timeout', '30'],
    )

    # Mimic Joint Group Position Controller
    mimic_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['mimic_controller', '-c', '/controller_manager',
                   '--controller-manager-timeout', '30', '--switch-timeout', '30'],
    )
    
    # Python script to continuously pipe gripper_controller state to mimic_controller
    mimic_controller_updater_node = Node(
        package='limo_gazebo_sim',
        executable='mimic_controller_updater.py',
        output='screen'
    )


    return LaunchDescription([
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', gz_resource_path),
        DeclareLaunchArgument('use_sim_time', default_value='true', description='Use simulation (Gazebo) clock if true'),
        gz_sim,
        create_entity,
        robot_state_publisher_node,
        bridge,
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=create_entity,
                on_exit=[joint_state_broadcaster_spawner],
            )
        ),
          RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=joint_state_broadcaster_spawner,
                on_exit=[arm_controller_spawner],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=arm_controller_spawner,
                on_exit=[gripper_controller_spawner],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=gripper_controller_spawner,
                on_exit=[mimic_controller_spawner],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=mimic_controller_spawner,
                on_exit=[mimic_controller_updater_node],
            )
        ),
    ])

