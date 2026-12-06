import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile

MAP_FRAME = 'map'                       # 지도 기준점
BASE_FRAME = 'ns1_rviz_base_footprint'  # 로봇 바닥 중심
TEST_GOAL = (2.0, 0.0, 0.0)  # 테스트용 목표 위치 (x, y, yaw)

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

        self.create_timer(1.0, self.print_pose)  # 1초마다 pose 출력
        self.get_logger().info('controller started')

    def on_map(self, msg):
        """지도 메시지를 받으면 저장한다."""
        self.map_msg = msg
        info = msg.info
        self.get_logger().info(
            f'map received: {info.width}x{info.height} cells, '
            f'resolution={info.resolution:.2f} m, '
            f'origin=({info.origin.position.x:.2f}, {info.origin.position.y:.2f})'
        )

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

    def print_pose(self):
        pose = self.robot_pose()
        if pose is None:
            self.get_logger().info('no tf (waiting for tf?)')
            return
        x, y, yaw = pose
        self.get_logger().info(f"robot pose: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad")
        if not self.goal_sent and self.nav_client.server_is_ready():
            self.send_goal(*TEST_GOAL)  # 테스트용 목표 전송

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
