import colorsys

import numpy as np
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker

# 순찰 지점 상태별 색: 위험 = 주황, 측정 끝 = 초록, 실패 = 빨강, 아직 = 회색
PATROL_COLORS = {
    'hazard': ColorRGBA(r=1.0, g=0.5, b=0.0, a=1.0),
    'measured': ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0),
    'failed': ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0),
    'pending': ColorRGBA(r=0.5, g=0.5, b=0.5, a=1.0),
}


def grid(header, info, values):
    """칸마다 값(0~100)이 든 2차원 배열을 지도 메시지로 만든다. info: 칸 개수, 크기, 위치"""
    msg = OccupancyGrid()
    msg.header = header
    msg.info = info
    msg.data = np.asarray(values).astype(np.int8).ravel().tolist()  # 2차원 배열 -> 한 줄
    return msg


def patrol_points(header, points, statuses):
    """순찰 지점을 상태별 색 점으로 만든다. statuses: 지점마다 PATROL_COLORS의 이름"""
    msg = Marker()
    msg.header = header
    msg.type = Marker.SPHERE_LIST
    msg.pose.orientation.w = 1.0                    # 회전 없음
    msg.scale.x = msg.scale.y = msg.scale.z = 0.4   # 점 지름 [m]
    msg.points = [Point(x=x, y=y) for x, y in points]
    msg.colors = [PATROL_COLORS[status] for status in statuses]
    return msg


def clusters(header, cells, labels, count, cell_size):
    """GMRF 칸을 무리마다 다른 색의 반투명 네모로 만든다. count: 무리 개수, cell_size: 칸 크기 [m]"""
    msg = Marker()
    msg.header = header
    msg.type = Marker.CUBE_LIST
    msg.pose.orientation.w = 1.0
    msg.scale.x = msg.scale.y = 0.9 * cell_size     # 칸보다 조금 작게
    msg.scale.z = 0.04                              # 얇은 판
    palette = []
    for index in range(count):
        r, g, b = colorsys.hsv_to_rgb(0.618 * index % 1.0, 0.72, 1.0)  # 무리마다 색상을 크게 바꿈
        palette.append(ColorRGBA(r=r, g=g, b=b, a=0.25))
    msg.points = [Point(x=x, y=y, z=0.02) for x, y in cells]
    msg.colors = [palette[label] for label in labels]
    return msg


def source(header, x, y, size):
    """발원지 추정 위치를 빨간 원기둥으로 만든다. size: 원기둥 지름 [m] (GMRF 칸 크기)"""
    msg = Marker()
    msg.header = header
    msg.type = Marker.CYLINDER
    msg.pose.position.x, msg.pose.position.y = x, y
    msg.pose.position.z = 0.5                       # 높이 1 m 원기둥의 가운데
    msg.pose.orientation.w = 1.0
    msg.scale.x = msg.scale.y = size
    msg.scale.z = 1.0
    msg.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.8)
    return msg
