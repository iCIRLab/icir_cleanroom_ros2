import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.parameter import Parameter
from geometry_msgs.msg import Point
from std_msgs.msg import Float64, Header
from visualization_msgs.msg import Marker

from icir_cleanroom_msgs.msg import GasMeasurement, SearchResult

from icir_cleanroom import markers
from icir_cleanroom.grid import reachable_mask
from icir_cleanroom.gmrf import GasMap
from icir_cleanroom.hrs import METHODS, HrsSearch
from icir_cleanroom.lrs import Patrol, patrol_points
from icir_cleanroom.navigator import Navigator

MAP_FRAME = 'map'                       # 지도 기준점
BASE_FRAME = 'ns1_rviz_base_footprint'  # 로봇 바닥 중심
GMRF_RESOLUTION = 0.5                   # GMRF 칸 크기 [m]
LRS_CLUSTER_COUNT = 12                  # 순찰 클러스터 개수
DWELL_SECONDS = 2.0                     # 도착한 곳에서 머무르며 측정하는 시간
HAZARD_THRESHOLD = 0.15                 # 이 농도 이상이면 위험
HRS_PATIENCE = 10                       # 최고값을 이 횟수만큼 연속으로 못 넘으면 HRS 끝
HRS_MAX_STEPS = 100                     # HRS 목표를 이 횟수만큼 보내면 끝


class ControllerNode(Node):
    """순찰(LRS) -> 탐색(HRS) 흐름을 정하고, ROS 입출력과 측정을 맡는다.
    순찰 상태는 Patrol, HRS 상태는 HrsSearch, 이동은 Navigator, 메시지 모양은 markers가 맡는다."""

    def __init__(self):
        super().__init__('controller')

        # TF2
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)  # /tf 구독

        # 이동과 측정
        self.navigator = Navigator(self, MAP_FRAME)
        self.busy = False           # 한 지점에 가서 재는 중이면 True (이동 + 머무르기)
        self.current_goal = None    # 지금 가는 지점 (x, y)
        self.on_visited = None      # 지점 방문이 끝나면 부를 함수
        self.dwell_samples = None   # 머무는 동안 모은 센서 값 (머무는 중이 아니면 None)
        self.dwell_timer = None     # 머무는 시간 측정

        # Map
        self.map_msg = None
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)  # 늦게 구독해도 마지막 지도를 받음
        self.create_subscription(OccupancyGrid, 'map', self.on_map, map_qos)        # /ns1/map
        self.clearance = self.declare_parameter('clearance', Parameter.Type.DOUBLE).value  # launch에서 받음
        self.reachable = None       # 갈 수 있는 칸 표
        self.reachable_pub = self.create_publisher(OccupancyGrid, 'reachable_map', map_qos)  # /ns1/reachable_map

        # Gas
        self.gas_map = None         # GMRF 가스 지도
        self.gmrf_cells = None      # 갈 수 있는 GMRF 칸 가운데 좌표 (HRS 후보)
        self.create_subscription(Float64, 'gas_concentration', self.on_gas, 10)  # /ns1/gas_concentration
        self.estimate_pub = self.create_publisher(OccupancyGrid, 'gas_estimate', map_qos)  # /ns1/gas_estimate

        # 탐색 단계
        self.phase = 'LRS'          # 지금 하는 일: 'LRS' 순찰, 'HRS' 탐색, 'FINAL' 추정 위치로 이동, 'DONE' 끝
        self.patrol = None          # 순찰 상태 (Patrol)
        self.hrs = None             # HRS 상태 (HrsSearch)
        self.hrs_method = self.declare_parameter('hrs_method', 'M3').value  # HRS 전략 조합 (launch에서 받음)
        if self.hrs_method not in METHODS:
            raise ValueError(f'hrs_method must be one of {list(METHODS)}: {self.hrs_method}')
        self.patrol_point_pub = self.create_publisher(Marker, 'patrol_points', map_qos)  # /ns1/patrol_points
        self.clusters_pub = self.create_publisher(Marker, 'patrol_clusters', map_qos)    # /ns1/patrol_clusters
        self.source_pub = self.create_publisher(Marker, 'estimated_source', map_qos)     # /ns1/estimated_source

        # 측정 결과
        self.measurement_pub = self.create_publisher(GasMeasurement, 'gas_measurement', 100)    # /ns1/gas_measurement
        self.result_pub = self.create_publisher(SearchResult, 'search_result', map_qos)         # /ns1/search_result

        self.create_timer(1.0, self.on_timer)   # 1초마다 다음 할 일을 정함
        self.get_logger().info('controller started')

    # ---------- 입력 ----------

    def on_map(self, msg):
        """지도 메시지를 받으면 저장하고 GMRF 가스 지도를 만든다."""
        self.map_msg = msg
        self.gas_map = GasMap(msg.info, GMRF_RESOLUTION)
        info = msg.info
        self.get_logger().info(
            f'map received: {info.width}x{info.height} cells, '
            f'resolution={info.resolution:.2f} m, '
            f'origin=({info.origin.position.x:.2f}, {info.origin.position.y:.2f})')

    def on_gas(self, msg):
        """센서 값이 오면, 머무르는 중일 때만 모은다."""
        if self.dwell_samples is not None:
            self.dwell_samples.append(msg.data)

    def robot_pose(self):
        """지도 위 로봇 위치 (x, y, 방향[rad])를 돌려준다. TF가 없으면 None"""
        try:
            t = self.tf_buffer.lookup_transform(MAP_FRAME, BASE_FRAME, Time())
        except TransformException:
            return None
        p = t.transform.translation
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))   # 쿼터니언 -> 오일러 각 변환
        return p.x, p.y, yaw

    # ---------- 준비 ----------

    def make_reachable(self, x, y):
        """지금 로봇 위치를 시작점으로 갈 수 있는 칸과 순찰 지점을 계산하고 첫 바퀴를 시작한다."""
        self.reachable = reachable_mask(self.map_msg, self.clearance, x, y)
        count = int(self.reachable.sum())                   # True 칸 개수
        area = count * self.map_msg.info.resolution ** 2    # 칸 개수 x 칸 넓이 = 넓이 [m^2]
        self.get_logger().info(
            f'reachable cells: {count} ({area:.1f} m2), clearance={self.clearance:.2f} m')

        points, cells, labels = patrol_points(
            self.reachable, self.map_msg.info, self.gas_map.info, LRS_CLUSTER_COUNT)
        self.get_logger().info(f'patrol points: {len(points)}, cells: {len(cells)}')
        self.patrol = Patrol(points, HAZARD_THRESHOLD)
        self.gmrf_cells = cells
        self.start_lap(x, y)

        self.reachable_pub.publish(markers.grid(
            self.header(), self.map_msg.info, np.where(self.reachable, 0, 100)))  # 갈 수 있는 칸 = 0
        self.clusters_pub.publish(markers.clusters(
            self.header(), cells, labels, LRS_CLUSTER_COUNT, GMRF_RESOLUTION))

    # ---------- 한 지점 방문 (이동 -> 머무르며 측정) ----------

    def visit(self, x, y, on_visited):
        """(x, y)로 가서 머무르며 잰다. 끝나면 on_visited(도착 여부, 평균 농도, 잰 칸)를 부른다. 못 쟀으면 농도와 칸은 None"""
        self.busy = True
        self.current_goal = (x, y)
        self.on_visited = on_visited
        self.navigator.go(x, y, self.on_arrived)

    def on_arrived(self, arrived):
        """이동이 끝나면: 도착했으면 머무르며 측정을 시작하고, 못 갔으면 방문을 끝낸다."""
        if not arrived:
            self.finish_visit(False, None, None)
            return
        self.dwell_samples = []
        self.dwell_timer = self.create_timer(DWELL_SECONDS, self.on_dwell_done)

    def on_dwell_done(self):
        """머무는 시간이 끝나면, 모은 센서 값의 평균을 GMRF에 넣고 방문을 끝낸다."""
        self.dwell_timer.cancel()
        pose = self.robot_pose()
        value, cell = None, None
        if pose is not None and self.dwell_samples:
            value = sum(self.dwell_samples) / len(self.dwell_samples)
            cell = self.gas_map.observe(pose[0], pose[1], value)
            self.get_logger().info(f'measured: {value:.3f} ({len(self.dwell_samples)} samples)')
            self.publish_measurement(pose[0], pose[1], cell, value, len(self.dwell_samples))
        self.dwell_samples = None
        self.finish_visit(True, value, cell)

    def finish_visit(self, arrived, value, cell):
        """방문을 끝내고 결과를 넘긴다. cell: 값을 잰 GMRF 칸의 가운데 (x, y) (못 쟀으면 None)"""
        self.busy = False
        on_visited, self.on_visited = self.on_visited, None
        on_visited(arrived, value, cell)

    # ---------- LRS 순찰 ----------

    def start_lap(self, x, y):
        """순찰 한 바퀴를 시작한다. (x, y): 로봇 현재 위치"""
        self.patrol.start(x, y)
        self.publish_patrol()
        self.get_logger().info(f'LRS lap {self.patrol.lap} start')

    def step_lrs(self, x, y):
        """다음 순찰 지점으로 간다. 이번 바퀴에 남은 지점이 없으면 바퀴를 마무리한다."""
        point = self.patrol.next_point()
        if point is None:
            self.finish_lap(x, y)
            return
        self.get_logger().info(f'patrol {self.patrol.done_count()}/{len(self.patrol.points)}')
        self.visit(point[0], point[1], self.on_patrol_visited)

    def on_patrol_visited(self, arrived, value, cell):
        """순찰 지점 방문 결과를 적고 색을 바꾼다."""
        if not arrived:
            self.patrol.fail(self.current_goal)
        elif self.patrol.record(self.current_goal, value, cell):
            self.get_logger().warn(f'hazard: {value:.3f} >= {HAZARD_THRESHOLD:.2f}')
        self.publish_patrol()

    def finish_lap(self, x, y):
        """한 바퀴가 끝나면 위험이 있었으면 HRS, 없으면 다음 바퀴"""
        hazard = bool(self.patrol.hazard)
        self.get_logger().info(
            f'LRS lap {self.patrol.lap} complete: max={self.patrol.max_value:.3f}, '
            f'threshold={HAZARD_THRESHOLD:.2f}, hazard={hazard}')
        if hazard:
            self.start_hrs()
        else:
            self.start_lap(x, y)

    # ---------- HRS 탐색 ----------

    def start_hrs(self):
        """위험이 감지되면 HRS 탐색을 시작한다."""
        self.phase = 'HRS'
        self.hrs = HrsSearch(self.hrs_method, HRS_PATIENCE, HRS_MAX_STEPS, self.patrol.samples)
        self.get_logger().warn(f'hazard detected: HRS start ({self.hrs_method})')

    def step_hrs(self):
        """끝낼 조건이 아니면 전략에 따라 다음 칸으로 간다."""
        reason = self.hrs.stop_reason()
        if reason is None:
            target, strategy = self.hrs.next_target(self.gas_map, self.gmrf_cells)
            if target is None:
                reason = 'spiral exhausted' if strategy == 'spiral' else 'no cells left'
        if reason is not None:
            self.finish_hrs(reason)
            return
        self.get_logger().info(
            f'HRS step {self.hrs.step} ({strategy}): target=({target[0]:.2f}, {target[1]:.2f})')
        self.visit(target[0], target[1], self.on_hrs_visited)

    def on_hrs_visited(self, arrived, value, cell):
        """HRS 칸 방문 결과로 최고값과 정체 횟수를 갱신한다. (못 갔거나 못 쟀으면 그대로)"""
        if value is not None:
            self.hrs.record(value, cell)

    def finish_hrs(self, reason):
        """HRS를 끝내고, 최고값을 잰 칸(발원지 추정 위치)으로 마지막 이동을 한다."""
        best = 'none' if self.hrs.best is None else f'{self.hrs.best:.3f}'  # 측정이 하나도 없으면 none
        self.get_logger().warn(f'HRS done: {reason} (steps={self.hrs.step}, best={best})')
        if self.hrs.best_cell is None:      # 측정이 하나도 없으면 갈 곳이 없음
            self.complete(reason, False)
            return
        x, y = self.hrs.best_cell
        self.phase = 'FINAL'
        self.source_pub.publish(markers.source(self.header(), x, y, GMRF_RESOLUTION))
        self.get_logger().info(f'final approach to source estimate ({x:.2f}, {y:.2f})')
        self.navigator.go(x, y, lambda arrived: self.complete(reason, arrived))

    def complete(self, reason, arrived):
        """마지막 이동이 끝나면 (도착했든 못 했든) 전체 탐색을 끝낸다.
        reason: HRS가 끝난 이유"""
        self.phase = 'DONE'
        cell = self.hrs.best_cell
        estimate = 'none' if cell is None else f'({cell[0]:.2f}, {cell[1]:.2f})'
        self.get_logger().warn(f'search complete: source estimate={estimate}, arrived={arrived}')
        self.publish_result(reason, arrived)

    # ---------- RViz ----------

    def header(self):
        """지도 기준, 지금 시각의 메시지 머리"""
        return Header(frame_id=MAP_FRAME, stamp=self.get_clock().now().to_msg())

    def publish_patrol(self):
        """순찰 지점을 상태별 색 점으로 publish"""
        statuses = [self.patrol.status(point) for point in self.patrol.points]
        self.patrol_point_pub.publish(markers.patrol_points(self.header(), self.patrol.points, statuses))

    def publish_estimate(self):
        """GMRF로 추정한 가스 지도를 publish (농도 0~1 -> 0~100)"""
        values = np.round(self.gas_map.estimate() * 100)
        self.estimate_pub.publish(markers.grid(self.header(), self.gas_map.info, values))
        
    # ---------- 측정 결과 ----------

    def publish_measurement(self, x, y, cell, value, samples):
        """측정 한 번을 publish. (x, y): 로봇 위치, cell: 값을 넣은 GMRF 칸 가운데, samples: 평균에 쓴 값 개수"""
        msg = GasMeasurement()
        msg.header = self.header()
        msg.phase = self.phase
        msg.lap = self.patrol.lap
        msg.hrs_step = self.hrs.step if self.phase == 'HRS' else 0
        msg.position = Point(x=x, y=y)
        msg.cell = Point(x=cell[0], y=cell[1])
        msg.value = value
        msg.samples = samples
        self.measurement_pub.publish(msg)

    def publish_result(self, reason, arrived):
        """탐색 결과를 한 번 publish. reason: HRS가 끝난 이유, arrived: 추정 위치에 도착했는지"""
        cell = self.hrs.best_cell
        msg = SearchResult()
        msg.header = self.header()
        msg.method = self.hrs.method
        msg.found = cell is not None
        if cell is not None:
            msg.estimate = Point(x=cell[0], y=cell[1])
        msg.best_value = math.nan if self.hrs.best is None else self.hrs.best
        msg.laps = self.patrol.lap
        msg.hrs_steps = self.hrs.step
        msg.stop_reason = reason
        msg.arrived = arrived
        self.result_pub.publish(msg)

    # ---------- Loop (1 Hz) ----------

    def on_timer(self):
        """1초마다: 로봇 위치 확인, 처음 한 번 준비, 쉬고 있으면 지금 단계의 다음 일을 시작"""
        pose = self.robot_pose()
        if pose is None:
            self.get_logger().info('no tf (waiting for tf?)')
            return
        x, y, yaw = pose
        self.get_logger().info(f'robot pose: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad')

        if self.map_msg is not None and self.reachable is None:   # 지도도 있고 위치도 알면 한 번만 계산
            self.make_reachable(x, y)

        self.navigator.check_ready()
        ready = self.patrol is not None and self.navigator.ready
        if ready and not self.busy and self.phase == 'LRS':
            self.step_lrs(x, y)
        if ready and not self.busy and self.phase == 'HRS':  # 순찰이 방금 끝났으면 같은 차례에 바로 시작
            self.step_hrs()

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
