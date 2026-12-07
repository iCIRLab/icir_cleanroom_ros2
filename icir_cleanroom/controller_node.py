import colorsys
import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.parameter import Parameter
from std_msgs.msg import ColorRGBA, Float64
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker

from icir_cleanroom.grid import reachable_mask
from icir_cleanroom.gmrf import GasMap
from icir_cleanroom.lrs import patrol_points

MAP_FRAME = 'map'                       # 지도 기준점
BASE_FRAME = 'ns1_rviz_base_footprint'  # 로봇 바닥 중심
TEST_GOAL = (2.0, 0.0, 0.0)  # 테스트용 목표 위치 (x, y, yaw)
GMRF_RESOLUTION = 0.5                   # GMRF 칸 크기 [m]  
LRS_CLUSTER_COUNT = 12                  # 순찰 클러스터 개수     

class ControllerNode(Node):
    def __init__(self):
        super().__init__('controller')
        
        # TF2
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)  # /tf 구독
        
        # Navigation2
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')  # action client 생성 (/ns1/navigate_to_pose)
        self.goal_sent = False

        # Map
        self.map_msg = None # Map
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)  # 늦게 구독해도 마지막 지도를 받음
        self.create_subscription(OccupancyGrid, 'map', self.on_map, map_qos)    # (/ns1/map)
        self.clearance = self.declare_parameter('clearance', Parameter.Type.DOUBLE).value # launch에서 받음
        self.reachable = None   # 갈 수 있는 칸 표
        self.reachable_pub = self.create_publisher(OccupancyGrid, 'reachable_map', map_qos) # /ns1/reachable_map

        # Gas
        self.gas_map = None # GMRF 가스 지도
        self.create_subscription(Float64, 'gas_concentration', self.on_gas, 10) # /ns1/gas_concentration
        self.estimate_pub = self.create_publisher(OccupancyGrid, 'gas_estimate', map_qos)   #/ns1/gas_estimate

        # LRS
        self.patrol_point = None # 순찰 지점 (x, y)
        self.patrol_point_pub = self.create_publisher(Marker, 'patrol_points', map_qos) # /ns1/patrol_points
        self.clusters_pub = self.create_publisher(Marker, 'patrol_clusters', map_qos) # /ns1/patrol_clusters
        self.create_timer(1.0, self.on_timer)  # 1초마다 pose 출력
        self.get_logger().info('controller started')

    def on_map(self, msg):
        """지도 메시지를 받으면 저장한다."""
        self.map_msg = msg
        self.gas_map = GasMap(msg.info, GMRF_RESOLUTION)
        info = msg.info
        self.get_logger().info(
            f'map received: {info.width}x{info.height} cells, '
            f'resolution={info.resolution:.2f} m, '
            f'origin=({info.origin.position.x:.2f}, {info.origin.position.y:.2f})'
        )

    def make_reachable(self, x, y):
        """지금 로봇 위치를 시작점으로 갈 수 있는 칸을 계산한다."""

        # reachable
        self.reachable = reachable_mask(self.map_msg, self.clearance, x, y)
        count = int(self.reachable.sum())                   # True칸 개수
        area = count * self.map_msg.info.resolution ** 2    # 칸 개수 x 칸 넓이 = 넓이[m^2]
        self.get_logger().info(
            f'reachable cells: {count} ({area:.1f} m2), clearance={self.clearance:.2f} m')
        
        # patrol
        self.patrol_point, cells, labels = patrol_points(
            self.reachable, self.map_msg.info, self.gas_map.info, LRS_CLUSTER_COUNT)
        self.get_logger().info(f'patrol points: {len(self.patrol_point)}, cells: {len(cells)}')

        # publish
        self.publish_reachable()
        self.publish_patrol()
        self.publish_clusters(cells, labels)

    def publish_reachable(self):
        """갈 수 있는 칸을 지도 메시지로 publish(Rviz)"""
        msg = OccupancyGrid()
        msg.header.frame_id = MAP_FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info = self.map_msg.info                        # 칸 개수, 크기, 위치는 원래 지도와 동일하도록
        values = np.where(self.reachable, 0, 100)           # 갈수 있는 칸 = 0, 나머지 = 100
        msg.data = values.astype(np.int8).ravel().tolist()  # 2차원 배열 -> 한줄 메시지로 변경
        self.reachable_pub.publish(msg)

    def publish_patrol(self):
        """순찰 지점을 점으로 publish(Rviz)"""
        msg = Marker()
        msg.header.frame_id = MAP_FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.type = Marker.SPHERE_LIST
        msg.pose.orientation.w = 1.0    # 회전 없음
        msg.scale.x = msg.scale.y = msg.scale.z = 0.4   # 마커 점 지름 [m]
        msg.color.g = msg.color.a = 1.0                 # 초록색, 불투명
        msg.points = [Point(x=x, y=y) for x, y in self.patrol_point]
        self.patrol_point_pub.publish(msg)

    def publish_clusters(self, cells, labels):
        """GMRF 칸을 무리마다 다른 색 네모로 publish(Rviz)"""
        msg = Marker()
        msg.header.frame_id = MAP_FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.type = Marker.CUBE_LIST
        msg.pose.orientation.w = 1.0
        msg.scale.x = msg.scale.y = 0.9 * GMRF_RESOLUTION   # 칸보다 조금 작게
        msg.scale.z = 0.04                                  # 얇은 판
        palette = []
        for index in range(LRS_CLUSTER_COUNT):
            r, g, b = colorsys.hsv_to_rgb(0.618 * index % 1.0, 0.72, 1.0)  # 무리마다 색상을 크게 바꿈
            palette.append(ColorRGBA(r=r, g=g, b=b, a=0.25))              # 반투명
        msg.points = [Point(x=x, y=y, z=0.02) for x, y in cells]
        msg.colors = [palette[label] for label in labels]
        self.clusters_pub.publish(msg)

    def on_gas(self, msg):
        """센서 값이 오면, 로봇 위치의 칸에 넣음"""
        pose = self.robot_pose()
        if pose is None or self.gas_map is None:
            return
        x, y, _ = pose
        self.gas_map.observe(x, y, msg.data)

    def publish_estimate(self):
        """GMRF로 추측할 가스 지도를 Publish(Rviz)"""
        msg = OccupancyGrid()
        msg.header.frame_id = MAP_FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info = self.gas_map.info                        # 50cm 칸 지도 정보
        values = np.round(self.gas_map.estimate() * 100)    # 농도 0~1 -> 0~100
        msg.data = values.astype(np.int8).ravel().tolist()
        self.estimate_pub.publish(msg)

    def send_goal(self, x, y, yaw):
        """Navigation2에 목표 위치를 전송한다. """
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = MAP_FRAME   # 지도 기준
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)  # yaw -> 쿼터니언 변환
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self.goal_sent = True
        self.get_logger().info(f'goal sent: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad')
        future = self.nav_client.send_goal_async(goal)  # 목표 전송
        future.add_done_callback(self.on_goal_response) # 응답이 오면 on_goal_response() 호출

    def on_goal_response(self, future):
        """Navigation2 목표 전송에 대한 응답 처리 """
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn('goal rejected, retry')
            self.goal_sent = False
            return
        self.get_logger().info('goal accepted')
        handle.get_result_async().add_done_callback(self.on_result)  # 목표 수행 완료 시 on_result() 호출

    def on_result(self, future):
        """도착 결과를 출력한다."""
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info('goal reached')
        else:
            self.get_logger().warn(f'goal failed (status={status})')
        
    def robot_pose(self):
        """지도 위 로봇 위치 (x, y, 방향[rad])를 돌려준다. """
        try:
            t = self.tf_buffer.lookup_transform(MAP_FRAME, BASE_FRAME, Time())
        except TransformException:
            return None
        p = t.transform.translation
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))   # 쿼터니엄 -> 오일러 각 변환
        
        return p.x, p.y, yaw

    def on_timer(self):
        """1초마다 실행: 로봇 위치, 도달가능한 맵 Rviz에 전송"""

        # robot pose
        pose = self.robot_pose()
        if pose is None:
            self.get_logger().info('no tf (waiting for tf?)')
            return
        x, y, yaw = pose
        self.get_logger().info(f"robot pose: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad")

        # reachable
        if self.map_msg is not None and self.reachable is None:   # 지도도 있고 위치도 알면 한 번만 계산
            self.make_reachable(x, y)

        # test goal
        if not self.goal_sent and self.nav_client.server_is_ready():
            self.send_goal(*TEST_GOAL)  # 테스트용 목표 전송

        # gas estimate
        if self.gas_map is not None:
            self.publish_estimate()

def main():
    rclpy.init()
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
