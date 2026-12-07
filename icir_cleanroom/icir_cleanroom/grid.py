import numpy as np
from scipy.ndimage import distance_transform_edt, label

# 상하좌우만 이어진것으로 연결된 영역을 찾기 위함
FOUR_NEIGHBORS = [[0, 1, 0],
                  [1, 1, 1],
                  [0, 1, 0]] 


def world_to_cell(info, x, y):
    """지도 좌표계 (x, y)가 몇 번째 칸 (행, 열)인지 계산한다."""
    col = int((x - info.origin.position.x) // info.resolution)
    row = int((y - info.origin.position.y) // info.resolution)
    return row, col

def cell_center(info, row, col):
    """(행, 열) 칸의 가운데 지도 좌표 (x, y)를 계산한다."""
    return (info.origin.position.x + (col + 0.5) * info.resolution,
            info.origin.position.y + (row + 0.5) * info.resolution)

def reachable_mask(map_msg, clearance, start_x, start_y):
    """갈 수 있는 칸은 True, 아니면 False인 2차원 배열을 돌려준다."""
    info = map_msg.info
    cells = np.array(map_msg.data, dtype=np.int8).reshape(info.height, info.width) 
    free = cells == 0                                           # 조건1: 빈 칸
    distance = distance_transform_edt(free) * info.resolution   # 칸마다 벽(또는 모름)까지 거리 [m] 
    roomy = free & (distance >= clearance)                      # 조건2: 충분히 넓은 칸
    groups, _ = label(roomy, structure=FOUR_NEIGHBORS)          # 이어진 칸 그룹 번호
    row, col = world_to_cell(info, start_x, start_y)
    start_group = groups[row, col]                              # 로봇이 있는 칸이 속한 그룹 번호
    if start_group == 0:
        raise ValueError(f'robot start ({start_x:.2f}, {start_y:.2f}) is not in a reachable cell')
    return groups == start_group

