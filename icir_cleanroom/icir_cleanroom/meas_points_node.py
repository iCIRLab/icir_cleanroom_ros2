"""측정 포인트 노드: 측정 포인트 목록을 읽어서 HQP 컨트롤러에 보내고, RViz에 그린다.

- meas_points (PoseArray, 지도 좌표): HQP 컨트롤러가 받는다. 모드 106에서 포인트가 팔이 닿는
  거리에 들어오면 팔을 뻗는다. 한 번만 보내고 남겨 두므로(TRANSIENT_LOCAL) 컨트롤러가 늦게 켜져도 받는다.
  컨트롤러 로그의 "point i"는 이 목록의 i번째(0부터)다.
- meas_markers (MarkerArray): RViz에 공 + 이름. 팔이 닿는 범위(원기둥)는 HQP 컨트롤러가 같은 토픽에 그린다.
"""
import os
import xml.etree.ElementTree as ET            # XML 파일을 읽는 파이썬 기본 도구

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray

DESCRIPTION_PACKAGE = 'icir_panda_husky_description'   # 포인트 파일이 있는 패키지
MEAS_POINTS = 'robots/cleanroom_measurement_points.xml'   # 그 안의 포인트 파일 (<site name="meas_...">)
MEAS_PREFIX = 'meas'                          # 이름이 이것으로 시작하는 site가 측정 포인트
MAP_FRAME = 'map'                             # 포인트 좌표의 기준 (MuJoCo world 좌표 = 지도 좌표)
MARKER_PERIOD = 1.0                           # RViz 표시를 다시 보내는 주기 [초] (RViz를 나중에 켜도 보이게)


def read_meas_points(path):
    """측정 포인트 파일에서 (이름, [x, y, z]) 목록을 읽는다.

    <worldbody> 바로 아래의 <site name="meas_..." pos="x y z">가 측정 포인트다.
    예: [('meas_1', [1.0, 0.6, 0.4]), ('meas_2', [-2.0, 0.6, 0.4])]
    """
    points = []
    for site in ET.parse(path).getroot().find('worldbody').findall('site'):
        name = site.attrib.get('name', '')
        if not name.startswith(MEAS_PREFIX):  # 측정 포인트가 아니면 건너뜀
            continue
        points.append((name, [float(v) for v in site.attrib['pos'].split()]))
    return points


class MeasPointsNode(Node):
    def __init__(self):
        super().__init__('meas_points_node')
        default_file = os.path.join(get_package_share_directory(DESCRIPTION_PACKAGE), MEAS_POINTS)
        self.points_file = self.declare_parameter('points_file', default_file).value
        self.points = read_meas_points(self.points_file)

        self.get_logger().info(f'측정 포인트 {len(self.points)}개 ({self.points_file})')
        for i, (name, (x, y, z)) in enumerate(self.points):
            self.get_logger().info(f'  point {i} = {name} ({x:.2f}, {y:.2f}, {z:.2f})')

        # HQP 컨트롤러에 포인트 목록을 한 번 보냄
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.points_pub = self.create_publisher(PoseArray, 'meas_points', latched)   # /ns1/meas_points
        self.points_pub.publish(self.points_msg())

        # RViz 표시: 주기적으로 다시 보냄 (RViz 설정은 Volatile로 받음)
        self.marker_pub = self.create_publisher(MarkerArray, 'meas_markers', 10)    # /ns1/meas_markers
        self.markers = self.markers_msg()
        self.create_timer(MARKER_PERIOD, lambda: self.marker_pub.publish(self.markers))

    def points_msg(self):
        """포인트 목록을 PoseArray로 만든다. 위치만 쓰고 방향은 회전 없음."""
        msg = PoseArray()
        msg.header.frame_id = MAP_FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        for _, (x, y, z) in self.points:
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = x, y, z
            pose.orientation.w = 1.0
            msg.poses.append(pose)
        return msg

    def markers_msg(self):
        """포인트마다 공 하나와 그 위의 이름 글자를 만든다. 색은 한 가지."""
        msg = MarkerArray()
        for i, (name, (x, y, z)) in enumerate(self.points):
            sphere = Marker()
            sphere.header.frame_id = MAP_FRAME   # stamp 0 -> RViz가 최신 TF를 씀
            sphere.ns = 'meas_points'
            sphere.id = i
            sphere.type = Marker.SPHERE
            sphere.pose.position.x, sphere.pose.position.y, sphere.pose.position.z = x, y, z
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.1   # 공 지름 [m]
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = 1.0, 0.6, 0.0, 1.0   # 주황
            msg.markers.append(sphere)

            label = Marker()
            label.header.frame_id = MAP_FRAME
            label.ns = 'meas_labels'
            label.id = i
            label.type = Marker.TEXT_VIEW_FACING
            label.pose.position.x, label.pose.position.y, label.pose.position.z = x, y, z + 0.15   # 공 위
            label.pose.orientation.w = 1.0
            label.scale.z = 0.12                 # 글자 높이 [m]
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0   # 흰색
            label.text = name
            msg.markers.append(label)
        return msg


def main():
    rclpy.init()
    node = MeasPointsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
