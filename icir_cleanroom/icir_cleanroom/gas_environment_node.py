import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Float64
from tf2_ros import Buffer, TransformException, TransformListener

from icir_cleanroom.controller_node import BASE_FRAME, MAP_FRAME
from icir_cleanroom.gas import concentration

SENSOR_PERIOD = 0.5  # 초

class GasEnvironmentNode(Node):
    def __init__(self):
        super().__init__('gas_environment_node')
        
        # Gas Source
        self.source = tuple(
            self.declare_parameter(name, Parameter.Type.DOUBLE).value
            for name in ('source_x', 'source_y', 'source_strength', 'source_sigma')
        )

        # TF2
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Gas Publisher
        self.gas_pub = self.create_publisher(Float64, 'gas_concentration', 10)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, 'map', self.on_map, map_qos)
        self.truth_pub = self.create_publisher(OccupancyGrid, 'gas_ground_truth', map_qos)
        self.create_timer(SENSOR_PERIOD, self.on_timer)

        # 가스소스 발생 위치
        self.source_pub = self.create_publisher(PointStamped, 'gas_source', map_qos) # /ns1/gas_source
        source = PointStamped()
        source.header.frame_id = MAP_FRAME
        source.header.stamp = self.get_clock().now().to_msg()
        source.point.x, source.point.y = self.source[0], self.source[1]
        self.source_pub.publish(source)

    def on_map(self, map_msg):
        """지도를 받으면, 지도 칸마다 정답 가스 농도를 계산해서 한번 Publish"""
        info = map_msg.info
        xs = info.origin.position.x + (np.arange(info.width) + 0.5) * info.resolution
        ys = info.origin.position.y + (np.arange(info.height) + 0.5) * info.resolution
        x, y = np.meshgrid(xs, ys)
        gas = concentration(self.source, x, y)
        grid = OccupancyGrid()
        grid.header.frame_id = MAP_FRAME
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info = info
        grid.data = np.round(gas * 100).astype(np.int8).ravel().tolist()
        self.truth_pub.publish(grid)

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

