import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PointStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Float64
from tf2_ros import Buffer, TransformException, TransformListener

from icir_cleanroom.controller_node import BASE_FRAME, GMRF_RESOLUTION, LRS_CLUSTER_COUNT, MAP_FRAME
from icir_cleanroom.gas import concentration, random_source, source_bounds, source_targets
from icir_cleanroom.gmrf import GasMap
from icir_cleanroom.grid import reachable_mask
from icir_cleanroom.lrs import patrol_points

SENSOR_PERIOD = 0.5  # 초

class GasEnvironmentNode(Node):
    def __init__(self):
        super().__init__('gas_environment_node')
        
        # Gas Source: source_seed가 0 이상이면 지도를 받은 뒤 시드로 뽑고, 아니면 고정값(source_x 등)을 씀
        self.source_seed = self.declare_parameter('source_seed', -1).value
        self.fixed_source = tuple(
            self.declare_parameter(name, Parameter.Type.DOUBLE).value
            for name in ('source_x', 'source_y', 'source_strength', 'source_sigma')
        )
        self.clearance = self.declare_parameter('clearance', Parameter.Type.DOUBLE).value     # 갈 수 있는 칸 계산용
        self.robot_start = self.declare_parameter('robot_start', Parameter.Type.DOUBLE_ARRAY).value  # 로봇 시작 위치 [x, y]
        self.source = None          # (x, y, 세기, 퍼짐). 처음 지도를 받을 때 정함
        self.targets = []           # 가스소스를 찾았을 때 도착해야 하는 위치 [(x, y), ...]. source와 같이 정함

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
        self.targets_pub = self.create_publisher(PoseArray, 'gas_source_targets', map_qos)  # /ns1/gas_source_targets

    def decide_source(self, map_msg):
        """가스소스와 도착 위치를 정한다. 컨트롤러와 같은 방법으로 갈 수 있는 칸, 순찰 지점, HRS 후보 칸을 계산해서 쓴다.
        가스소스: source_seed < 0 이면 고정값, 아니면 시드로 뽑음
        도착 위치: HRS 후보 칸 중 가스소스에서 가장 가까운 칸 (벽 안의 가스소스도 로봇이 갈 수 있는 곳으로 바꿈)"""
        reachable = reachable_mask(map_msg, self.clearance, *self.robot_start)
        gas_info = GasMap(map_msg.info, GMRF_RESOLUTION).info
        patrol, cells, _ = patrol_points(reachable, map_msg.info, gas_info, LRS_CLUSTER_COUNT)
        if self.source_seed < 0:
            self.source = self.fixed_source
        else:
            bounds = source_bounds(map_msg.info, reachable, GMRF_RESOLUTION)
            self.source = random_source(self.source_seed, bounds, GMRF_RESOLUTION, patrol)
        self.targets = source_targets(cells, self.source[0], self.source[1])

    def publish_source(self):
        """가스소스 위치를 한 번 publish (늦게 구독해도 받음)"""
        source = PointStamped()
        source.header.frame_id = MAP_FRAME
        source.header.stamp = self.get_clock().now().to_msg()
        source.point.x, source.point.y = self.source[0], self.source[1]
        self.source_pub.publish(source)
        targets = PoseArray(header=source.header)
        for x, y in self.targets:
            pose = Pose()
            pose.position.x, pose.position.y = x, y
            pose.orientation.w = 1.0
            targets.poses.append(pose)
        self.targets_pub.publish(targets)
        self.get_logger().info(
            f'gas source: ({self.source[0]:.2f}, {self.source[1]:.2f}), strength={self.source[2]:.2f}, '
            f'sigma={self.source[3]:.2f} (seed={self.source_seed}), '
            f'targets: {", ".join(f"({x:.2f}, {y:.2f})" for x, y in self.targets)}')

    def on_map(self, map_msg):
        """지도를 받으면, 가스소스와 도착 위치를 정하고(처음 한 번), 지도 칸마다 정답 가스 농도를 계산해서 한번 Publish"""
        if self.source is None:
            self.decide_source(map_msg)
            self.publish_source()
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
        if self.source is None:     # 아직 가스소스를 정하지 않음 (지도를 기다리는 중)
            return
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

