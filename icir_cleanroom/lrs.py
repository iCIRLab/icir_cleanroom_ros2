import numpy as np
from scipy.cluster.vq import kmeans2

RESTARTS = 10

def patrol_points(reachable, map_info, gmrf_info, count, seed=0):
    """가운데가 갈 수 있는 칸 위에 있는 GMRF 칸들을 count개수로 무리로 나눈다.
    return: 순찰 지점 (x, y), GMRF 칸 가운데 좌표 (N x 2), 칸마다 무리 번호 (N)"""
    xs = gmrf_info.origin.position.x + (np.arange(gmrf_info.width) + 0.5) * gmrf_info.resolution
    ys = gmrf_info.origin.position.y + (np.arange(gmrf_info.height) + 0.5) * gmrf_info.resolution
    x, y = np.meshgrid(xs, ys)
    rows = ((y - map_info.origin.position.y) // map_info.resolution).astype(int)
    cols = ((x - map_info.origin.position.x) // map_info.resolution).astype(int)
    rows = np.clip(rows, 0, map_info.height - 1)
    cols = np.clip(cols, 0, map_info.width - 1)
    inside = reachable[rows, cols]
    cells = np.column_stack([x[inside], y[inside]])

    best = None
    for attempt in range(RESTARTS):
        centers, labels = kmeans2(cells, count, minit='++', seed=seed + attempt)
        spread = ((cells - centers[labels]) ** 2).sum()  # 칸마다 자기 무리 중심까지 거리²를 모두 더한 값 (작을수록 잘 나뉨)
        if best is None or spread < best[0]:
            best = (spread, centers, labels)
    _, centers, labels = best

    patrol = []
    for index, center in enumerate(centers):
        members = cells[labels == index]
        nearest = members[np.argmin(((members - center) ** 2).sum(axis=1))]
        patrol.append((float(nearest[0]), float(nearest[1])))
    return patrol, cells, labels

def visit_order(points, start_x, start_y):
    """(start_x, start_y)에서 시작해, 매번 가장 가까운 남은 지점으로 가는 순서를 계산한다."""
    remaining = list(points)
    order = []
    x, y = start_x, start_y
    while remaining:
        nearest = min(remaining, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
        remaining.remove(nearest)
        order.append(nearest)
        x, y = nearest
    return order

