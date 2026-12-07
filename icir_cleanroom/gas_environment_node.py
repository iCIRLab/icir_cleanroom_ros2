import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_msgs.msg import Float64
from tf2_ros import Buffer, TransformException, TransformListener

from icir_cleanroom.controller_node import BASE_FRAME, MAP_FRAME
from icir_cleanroom.gas import concentration

SENSOR_PERIOD = 0.5  # 초

class GasEnvironmentNode(Node):
    def __init__(self):
        super().__init__('gas_environment_node')
        self.source = tuple(
            self.declare_parameter(name, Parameter.Type.DOUBLE).value
            for name in ('source_x', 'source_y', 'source_strength', 'source_sigma')
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.gas_pub = self.create_publisher(Float64, 'gas_concentration', 10)
        self.create_timer(SENSOR_PERIOD, self.on_timer)

    def on_timer(self):
        """로봇 위치의 가스 농도를 계산해서 Publish"""
        try:
            t = self.tf_buffer.lookup_transform(MAP_FRAME, BASE_FRAME, Time())
        except TransformException:
            return
        x, y = t.transform.translation.x, t.transform.translation.y
        self.gas_pub.publish(Float64(data=concentration(self.source, x, y)))


def main():
    rclpy.init()
    node = GasEnvironmentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

