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
from std_srvs.srv import Trigger
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker
from icir_navigation.lifecycle import IS_ACTIVE_SERVICE

from icir_cleanroom.grid import reachable_mask
from icir_cleanroom.gmrf import GasMap
from icir_cleanroom.lrs import patrol_points, visit_order
from icir_cleanroom.hrs import METHODS, SELECTORS

MAP_FRAME = 'map'                       # 지도 기준점
BASE_FRAME = 'ns1_rviz_base_footprint'  # 로봇 바닥 중심
GMRF_RESOLUTION = 0.5                   # GMRF 칸 크기 [m]
LRS_CLUSTER_COUNT = 12                  # 순찰 클러스터 개수
DWELL_SECONDS = 2.0                     # 순찰 지점에서 머무르며 측정하는 시간
HAZARD_THRESHOLD = 0.15                 # 이 농도 이상이면 위험
HRS_METHOD = 'M3'                       # HRS 전략 조합
HRS_PATIENCE = 10                       # 최고값을 이 횟수만큼 연속으로 못 넘으면 HRS 끝
HRS_MAX_STEPS = 100                     # HRS 목표를 이 횟수만큼 보내면 끝

class ControllerNode(Node):
    def __init__(self):
        super().__init__('controller')
        
        # TF2
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)  # /tf 구독
        
        # Navigation2
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')  # action client 생성 (/ns1/navigate_to_pose)
        self.navigating = False     # nav2 이동 중이면 True
        self.nav_ready = False      # nav2 노드가 모두 작동 중(active)이면 True
        self.ready_future = None    # nav2 준비 확인 질문의 답을 기다리는 중이면 값이 있음
        self.ready_client = self.create_client(Trigger, IS_ACTIVE_SERVICE)  # /ns1/lifecycle_manager_navigation/is_active
        self.dwell_samples = None   # 머무는 동안 모은 센서 값
        self.dwell_timer = None     # 머무는 시간 측정
        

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
        self.patrol_queue = None # 아직 안 간 순찰 지점
        self.current_goal = None        # 지금 가고 있는 순찰 지점 (x, y)
        self.measured_points = set()    # 측정을 끝낸 순찰 지점
        self.failed_points = set()      # 가지 못한 순찰 지점
        self.hazard_points = set()      # 위험 농도가 측정된 순찰 지점
        self.lap = 0                    # 순찰 몇 바퀴째인지 기록
        self.lap_max = 0.0              # 이번 바퀴에서 잰 가장 높은 농도
        self.patrol_point_pub = self.create_publisher(Marker, 'patrol_points', map_qos) # /ns1/patrol_points
        self.clusters_pub = self.create_publisher(Marker, 'patrol_clusters', map_qos) # /ns1/patrol_clusters

        # HRS
        self.phase = 'LRS'          # 지금 하는 일: 'LRS' 순찰, 'HRS' 탐색, 'DONE' 끝
        self.gmrf_cells = None      # 갈 수 있는 GMRF 칸 가운데 좌표 (HRS 후보)
        self.hrs_visited = set()    # HRS에서 목표로 골랐던 칸
        self.hrs_step = 0           # HRS에서 지금까지 보낸 목표 개수
        self.hrs_best = None        # 이번 HRS에서 잰 가장 높은 농도
        self.hrs_no_gain = 0        # 최고값을 못 넘은 측정이 연속 몇 번인지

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
        self.gmrf_cells = cells
        self.start_lap(x, y)
        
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
        msg.points = [Point(x=x, y=y) for x, y in self.patrol_point]
        msg.colors = [self.patrol_color(point) for point in self.patrol_point]
        self.patrol_point_pub.publish(msg)

    def patrol_color(self, point):
        """순찰 지점 상태에 따른 색: 위험 = 주황, 측정 끝 = 초록, 실패 = 빨강, 아직 = 회색"""
        if point in self.hazard_points:
            return ColorRGBA(r=1.0, g=0.5, b=0.0, a=1.0)
        if point in self.measured_points:
            return ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
        if point in self.failed_points:
            return ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
        return ColorRGBA(r=0.5, g=0.5, b=0.5, a=1.0)
    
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
        if self.dwell_samples is not None:
            self.dwell_samples.append(msg.data)

    def publish_estimate(self):
        """GMRF로 추측할 가스 지도를 Publish(Rviz)"""
        msg = OccupancyGrid()
        msg.header.frame_id = MAP_FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info = self.gas_map.info                        # 50cm 칸 지도 정보
        values = np.round(self.gas_map.estimate() * 100)    # 농도 0~1 -> 0~100
        msg.data = values.astype(np.int8).ravel().tolist()
        self.estimate_pub.publish(msg)

    def check_nav_ready(self):
        """nav2 노드가 모두 작동 중인지 물어본다. 답은 on_nav_ready로 온다."""
        if self.ready_future is None and self.ready_client.service_is_ready():
            self.ready_future = self.ready_client.call_async(Trigger.Request())
            self.ready_future.add_done_callback(self.on_nav_ready)

    def on_nav_ready(self, future):
        """nav2 준비 확인의 답을 받는다."""
        self.ready_future = None
        if future.result().success:
            self.nav_ready = True
            self.get_logger().info('nav2 ready')

    def send_goal(self, x, y, yaw):
        """Navigation2에 목표 위치를 전송한다. """
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = MAP_FRAME   # 지도 기준
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)  # yaw -> 쿼터니언 변환
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self.navigating = True
        self.get_logger().info(f'goal sent: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad')
        future = self.nav_client.send_goal_async(goal)  # 목표 전송
        future.add_done_callback(self.on_goal_response) # 응답이 오면 on_goal_response() 호출

    def on_goal_response(self, future):
        """Navigation2 목표 전송에 대한 응답 처리 """
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn('goal rejected, skip')
            self.failed_points.add(self.current_goal)
            self.publish_patrol()
            self.navigating = False
            return
        self.get_logger().info('goal accepted')
        handle.get_result_async().add_done_callback(self.on_result)  # 목표 수행 완료 시 on_result() 호출

    def on_result(self, future):
        """도착하면 머무르며 측정을 시작하고, 실패하면 다음 목표로 넘어간다."""
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info('goal reached')
            self.dwell_samples = []
            self.dwell_timer = self.create_timer(DWELL_SECONDS, self.on_dwell_done)
        else:
            self.get_logger().warn(f'goal failed (status={status})')
            self.failed_points.add(self.current_goal)
            self.publish_patrol()
            self.navigating = False

    def on_dwell_done(self):
        """머무는 시간이 끝나면, 모은 센서 값의 평균을 GMRF에 넣고 다음 목표로 넘어감"""
        self.dwell_timer.cancel()
        pose = self.robot_pose()
        if pose is not None and self.dwell_samples:
            mean = sum(self.dwell_samples) / len(self.dwell_samples)
            self.gas_map.observe(pose[0], pose[1], mean)
            self.get_logger().info(f'measured: {mean:.3f} ({len(self.dwell_samples)} samples)')
            self.lap_max = max(self.lap_max, mean)
            if mean >= HAZARD_THRESHOLD:
                self.hazard_points.add(self.current_goal)
                self.get_logger().warn(f'hazard: {mean:.3f} >= {HAZARD_THRESHOLD:.2f}')
            if self.phase == 'HRS':
                self.update_hrs_best(mean)

        self.measured_points.add(self.current_goal)
        self.publish_patrol()
        self.dwell_samples = None
        self.navigating = False

    def start_lap(self, x, y):
        """순찰 한 바퀴 시작, (x,y): 로봇 현재 위치"""
        self.lap += 1
        self.lap_max = 0.0
        self.measured_points.clear()
        self.failed_points.clear()
        self.hazard_points.clear()
        self.patrol_queue = visit_order(self.patrol_point, x, y)
        self.publish_patrol()
        self.get_logger().info(f'LRS lap {self.lap} start')

    def finish_lap(self, x, y):
        """한 바퀴가 끝난 후, 위험감지 면 (HRS), 없으면 반복 순찰"""
        hazard = bool(self.hazard_points)
        self.get_logger().info(
            f'LRS lap {self.lap} complete: max={self.lap_max:.3f}, '
            f'threshold={HAZARD_THRESHOLD:.2f}, hazard={hazard}')
        if hazard:
            self.patrol_queue = None
            self.start_hrs()
        else:
            self.start_lap(x, y)

    def start_hrs(self):
        """위험이 감지되면 HRS 탐색을 시작한다."""
        self.phase = 'HRS'
        self.hrs_visited.clear()
        self.hrs_step = 0
        self.hrs_best = None
        self.hrs_no_gain = 0
        self.get_logger().warn(f'hazard detected: HRS start ({HRS_METHOD})')

    def next_hrs_goal(self):
        """전략 조합에 따라 다음 칸을 골라 간다. 고를 칸이 없으면 끝낸다."""
        if self.hrs_no_gain >= HRS_PATIENCE:
            self.finish_hrs(f'no improvement in {HRS_PATIENCE} steps')
            return
        if self.hrs_step >= HRS_MAX_STEPS:
            self.finish_hrs(f'max {HRS_MAX_STEPS} steps')
            return
        first, search = METHODS[HRS_METHOD]
        strategy = first if self.hrs_step == 0 else search  # 첫 목표 / 이후 탐색
        target = SELECTORS[strategy](self.gas_map, self.gmrf_cells, self.hrs_visited)
        if target is None:
            self.finish_hrs('no cells left')
            return
        self.hrs_visited.add(target)
        self.hrs_step += 1
        self.current_goal = target
        self.get_logger().info(
            f'HRS step {self.hrs_step} ({strategy}): target=({target[0]:.2f}, {target[1]:.2f})')
        self.send_goal(target[0], target[1], 0.0)

    def update_hrs_best(self, value):
        """최고값을 넘으면 최고값을 바꾸고, 못 넘으면 연속 정체 횟수를 1 늘린다."""
        if self.hrs_best is None or value > self.hrs_best:
            self.hrs_best = value
            self.hrs_no_gain = 0
        else:
            self.hrs_no_gain += 1

    def finish_hrs(self, reason):
        """HRS를 끝낸다."""
        self.phase = 'DONE'
        best = 'none' if self.hrs_best is None else f'{self.hrs_best:.3f}'  # 측정이 하나도 없으면 none
        self.get_logger().warn(f'HRS done: {reason} (steps={self.hrs_step}, best={best})')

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

        # nav2 ready
        if not self.nav_ready:
            self.check_nav_ready()

        # LRS patrol
        if self.patrol_queue and not self.navigating and self.nav_ready:
            goal_x, goal_y = self.patrol_queue.pop(0) # 다음 순찰 지점을 꺼냄
            self.current_goal = (goal_x, goal_y)           
            done = len(self.patrol_point) - len(self.patrol_queue)
            self.get_logger().info(f'patrol {done}/{len(self.patrol_point)}')
            self.send_goal(goal_x, goal_y, 0.0)
        elif self.patrol_queue == [] and not self.navigating:
            self.finish_lap(x, y)

        # HRS search
        if self.phase == 'HRS' and not self.navigating:
            self.next_hrs_goal()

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
