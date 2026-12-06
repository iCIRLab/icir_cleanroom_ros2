import rclpy
from rclpy.node import Node

class ControllerNode(Node):
    def __init__(self):
        super().__init__('controller')
        self.get_logger().info('controller started')


def main():
    rclpy.init()
    rclpy.spin(ControllerNode())
    rclpy.shutdown()
