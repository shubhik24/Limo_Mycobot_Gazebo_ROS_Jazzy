#!/usr/bin/env python3
"""
Node to physically drive the unactuated mimic joints in Gazebo Harmonic
via a JointGroupPositionController. This prevents them from freely swinging
under gravity and causing physics explosions, while perfectly syncing their
visual states for RViz.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

class MimicControllerUpdater(Node):
    def __init__(self):
        super().__init__('mimic_controller_updater')
        
        self.cmd_pub = self.create_publisher(
            Float64MultiArray, '/mimic_controller/commands', 10)
            
        self.js_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_state_cb, 10
        )
        
        self.get_logger().info("Mimic Controller Updater started.")

    def joint_state_cb(self, msg: JointState):
        try:
            idx = msg.name.index('gripper_controller')
            drv_val = msg.position[idx]
            
            # The order must match the 'joints' array in mycobot_controllers.yaml:
            # 1. gripper_base_to_gripper_left2 (x 1.0)
            # 2. gripper_left3_to_gripper_left1 (x -1.0)
            # 3. gripper_base_to_gripper_right3 (x -1.0)
            # 4. gripper_base_to_gripper_right2 (x -1.0)
            # 5. gripper_right3_to_gripper_right1 (x 1.0)
            cmd = Float64MultiArray()
            cmd.data = [
                drv_val * 1.0,
                drv_val * -1.0,
                drv_val * -1.0,
                drv_val * -1.0,
                drv_val * 1.0
            ]
            
            self.cmd_pub.publish(cmd)
        except ValueError:
            pass # gripper_controller not in this message

def main():
    rclpy.init()
    node = MimicControllerUpdater()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
