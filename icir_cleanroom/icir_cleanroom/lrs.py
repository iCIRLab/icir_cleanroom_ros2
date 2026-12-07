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


class Patrol:
    """순찰 상태: 몇 바퀴째인지, 이번 바퀴에 남은 지점, 지점마다 결과, 이번 바퀴 최고 농도"""

    def __init__(self, points, threshold):
        self.points = points            # 순찰 지점 (x, y)
        self.threshold = threshold      # 이 농도 이상이면 위험
        self.lap = 0                    # 몇 바퀴째인지
        self.queue = []                 # 이번 바퀴에 아직 안 간 지점 (가는 순서대로)
        self.measured = set()           # 측정을 끝낸 지점
        self.failed = set()             # 가지 못한 지점
        self.hazard = set()             # 위험 농도가 측정된 지점
        self.max_value = 0.0            # 이번 바퀴에서 잰 가장 높은 농도
        self.samples = []               # 이번 바퀴 측정값: (잰 칸 가운데 (x, y), 농도)

    def start(self, x, y):
        """새 바퀴를 시작한다. (x, y): 로봇 현재 위치 (여기서 가까운 지점부터 돈다)"""
        self.lap += 1
        self.measured.clear()
        self.failed.clear()
        self.hazard.clear()
        self.max_value = 0.0
        self.samples = []
        self.queue = visit_order(self.points, x, y)

    def next_point(self):
        """다음 지점을 꺼낸다. 이번 바퀴에 남은 지점이 없으면 None"""
        return self.queue.pop(0) if self.queue else None

    def done_count(self):
        """이번 바퀴에서 꺼낸 지점 개수"""
        return len(self.points) - len(self.queue)

    def record(self, point, value, cell):
        """도착한 지점의 측정 결과를 적는다. value: 평균 농도, cell: 잰 칸 가운데 (x, y) (못 쟀으면 둘 다 None). 위험이면 True"""
        self.measured.add(point)
        if value is None:
            return False
        self.samples.append((cell, value))
        self.max_value = max(self.max_value, value)
        if value >= self.threshold:
            self.hazard.add(point)
            return True
        return False

    def fail(self, point):
        """가지 못한 지점을 적는다."""
        self.failed.add(point)

    def status(self, point):
        """지점 상태: 'hazard', 'measured', 'failed', 'pending' (앞쪽이 우선)"""
        if point in self.hazard:
            return 'hazard'
        if point in self.measured:
            return 'measured'
        if point in self.failed:
            return 'failed'
        return 'pending'

