import math

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from std_srvs.srv import Trigger

from icir_navigation.lifecycle import IS_ACTIVE_SERVICE


class Navigator:
    """Nav2로 목표 위치까지 이동시킨다. 이동이 끝나면 넘겨받은 done(성공 여부)를 부른다."""

    def __init__(self, node, frame):
        self.node = node
        self.frame = frame          # 목표 좌표의 기준 (지도)
        self.client = ActionClient(node, NavigateToPose, 'navigate_to_pose')  # /ns1/navigate_to_pose
        self.ready_client = node.create_client(Trigger, IS_ACTIVE_SERVICE)   # /ns1/lifecycle_manager_navigation/is_active
        self.ready = False          # nav2 노드가 모두 작동 중(active)이면 True
        self.ready_future = None    # 준비 확인 질문의 답을 기다리는 중이면 값이 있음
        self.busy = False           # 이동 중이면 True
        self.done = None            # 이동이 끝나면 부를 함수

    def check_ready(self):
        """nav2가 준비됐는지 아직 모르면 물어본다. 답은 on_ready로 온다. 여러 번 불러도 된다."""
        if self.ready or self.ready_future is not None or not self.ready_client.service_is_ready():
            return
        self.ready_future = self.ready_client.call_async(Trigger.Request())
        self.ready_future.add_done_callback(self.on_ready)

    def on_ready(self, future):
        """nav2 준비 확인의 답을 받는다."""
        self.ready_future = None
        if future.result().success:
            self.ready = True
            self.node.get_logger().info('nav2 ready')

    def go(self, x, y, done, yaw=0.0):
        """(x, y)로 이동을 시작한다. 끝나면 done(True: 도착, False: 거절이나 실패)를 부른다."""
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self.frame
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)  # yaw -> 쿼터니언 변환
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self.busy = True
        self.done = done
        self.node.get_logger().info(f'goal sent: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad')
        future = self.client.send_goal_async(goal)
        future.add_done_callback(self.on_goal_response)    # 받아들였는지 답이 오면 on_goal_response

    def on_goal_response(self, future):
        """목표를 받아들였는지 확인한다."""
        handle = future.result()
        if not handle.accepted:
            self.node.get_logger().warn('goal rejected')
            self.finish(False)
            return
        self.node.get_logger().info('goal accepted')
        handle.get_result_async().add_done_callback(self.on_result)   # 이동이 끝나면 on_result

    def on_result(self, future):
        """이동 결과를 받는다."""
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.node.get_logger().info('goal reached')
        else:
            self.node.get_logger().warn(f'goal failed (status={status})')
        self.finish(status == GoalStatus.STATUS_SUCCEEDED)

    def finish(self, succeeded):
        """이동을 끝내고 done을 부른다."""
        self.busy = False
        done, self.done = self.done, None
        done(succeeded)
