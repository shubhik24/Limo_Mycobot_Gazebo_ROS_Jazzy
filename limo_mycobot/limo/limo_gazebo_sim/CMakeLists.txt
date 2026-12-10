cmake_minimum_required(VERSION 3.8)
project(limo_gazebo_sim)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch worlds
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/coordinated_path_follower.py
    scripts/ik_ellipse_path.py
    scripts/ik_goto_target.py
    scripts/ik_path_follower.py
    scripts/ik_random_curve.py
    scripts/ik_straight_line.py
    scripts/gripper_pick.py
    scripts/mimic_controller_updater.py
    scripts/grasp_cylinder.py
    scripts/grasp_cylinder1.py
    scripts/grasp_cylinder2.py
    scripts/motm_pick.py
    scripts/limo_reactive_wbc.py
    scripts/limo_reactive_STAA_wbc.py
    scripts/limo_reactive_STAA_wbc_manipulability.py
    scripts/limo_reactivewbc_STAA_manipulability_grasp.py
    scripts/limo_reactiveWBC_3Dgrasp.py
  DESTINATION lib/${PROJECT_NAME}
)



ament_package()
