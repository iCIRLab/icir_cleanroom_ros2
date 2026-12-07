import numpy as np

from icir_cleanroom.grid import cell_center, world_to_cell

# 선택 방법은 모두 같은 입력을 받고, 고른 칸의 가운데 (x, y)를 돌려준다. 고를 칸이 없으면 None
#   gas_map: GMRF 가스 지도
#   cells: 갈 수 있는 GMRF 칸 가운데 좌표 (N x 2)
#   skip: 이미 목표로 골랐던 (x, y)
#   samples: HRS 시작 직전 LRS 바퀴의 측정값 [(잰 칸 가운데 (x, y), 농도), ...]


def nearest_cell(cells, x, y):
    """cells 중 (x, y)에 가장 가까운 칸의 가운데 (x, y)"""
    cells = np.asarray(cells)
    best = cells[np.argmin(((cells - (x, y)) ** 2).sum(axis=1))]
    return float(best[0]), float(best[1])


def select_ucb(gas_map, cells, skip, samples):
    """아직 측정 안 한 칸 중 GMRF 추정 농도가 가장 높은 칸"""

    estimate = gas_map.estimate()
    measured = gas_map.trust.reshape(estimate.shape) > 0 # 측정값이 들어간 칸 = True
    best = None
    for x, y in cells:
        x, y = float(x), float(y)
        row, col = world_to_cell(gas_map.info, x, y)
        if measured[row, col] or (x, y) in skip:
            continue
        if best is None or estimate[row, col] > best[0]:
            best = (estimate[row, col], (x, y))
    return None if best is None else best[1]


def select_lrs_max(gas_map, cells, skip, samples):
    """LRS 바퀴에서 농도가 가장 높았던 칸에 가장 가까운 칸 (측정한 칸도 고를 수 있음)"""
    if not samples:
        return None
    (x, y), _ = max(samples, key=lambda sample: sample[1])
    return nearest_cell(cells, x, y)


def select_lrs_centroid(gas_map, cells, skip, samples):
    """LRS 바퀴 측정 위치를 농도로 가중 평균한 점(농도 중심)의 칸에 가장 가까운 칸"""
    weights = [max(0.0, value) for _, value in samples]   # 음수 농도는 0으로
    total = sum(weights)
    if total <= 0:
        return None
    x = sum(cell[0] * w for (cell, _), w in zip(samples, weights)) / total
    y = sum(cell[1] * w for (cell, _), w in zip(samples, weights)) / total
    row, col = world_to_cell(gas_map.info, x, y)
    return nearest_cell(cells, *cell_center(gas_map.info, row, col))   # 농도 중심이 든 GMRF 칸의 가운데 기준


# 선택 방법 이름 -> 함수 (spiral은 나중에 추가)
SELECTORS = {
    'ucb': select_ucb,
    'lrs_max': select_lrs_max,
    'lrs_centroid': select_lrs_centroid,
}

# 전략 조합: (첫 목표 선택 방법, 이후 탐색 선택 방법) (M2, M4, M6은 나중에 추가)
METHODS = {
    'M1': ('lrs_max', 'ucb'),
    'M3': ('ucb', 'ucb'),
    'M5': ('lrs_centroid', 'ucb'),
}


class HrsSearch:
    """HRS 한 번의 상태: 목표로 골랐던 칸, 걸음 수, 최고값, 최고값을 못 넘은 연속 횟수"""

    def __init__(self, method, patience, max_steps, samples):
        self.method = method                            # 전략 조합 이름 (METHODS)
        self.samples = list(samples)                    # HRS 시작 직전 LRS 바퀴의 측정값 (복사해 둠)
        self.first, self.search = METHODS[method]       # 첫 목표 / 이후 탐색 선택 방법
        self.patience = patience                        # 최고값을 이 횟수만큼 연속으로 못 넘으면 끝
        self.max_steps = max_steps                      # 목표를 이 횟수만큼 보내면 끝
        self.visited = set()                            # 목표로 골랐던 칸 (x, y)
        self.step = 0                                   # 지금까지 고른 목표 개수
        self.best = None                                # 이번 HRS에서 잰 가장 높은 농도
        self.no_gain = 0                                # 최고값을 못 넘은 측정이 연속 몇 번인지
        self.best_cell = None                           # 최고값을 잰 칸의 가운데 (x, y) = 발원지 추정 위치

    def stop_reason(self):
        """끝낼 조건이 됐으면 그 이유, 아니면 None"""
        if self.no_gain >= self.patience:
            return f'no improvement in {self.patience} steps'
        if self.step >= self.max_steps:
            return f'max {self.max_steps} steps'
        return None

    def next_target(self, gas_map, cells):
        """전략에 따라 다음 칸을 고른다. (칸 (x, y) 또는 None, 쓴 선택 방법 이름)"""
        strategy = self.first if self.step == 0 else self.search
        target = SELECTORS[strategy](gas_map, cells, self.visited, self.samples)
        if target is not None:
            self.visited.add(target)
            self.step += 1
        return target, strategy

    def record(self, value, cell):
        """측정값이 최고값을 넘으면 최고값과 그 칸을 바꾸고, 못 넘으면 연속 정체 횟수를 1 늘린다.
        cell: 값을 잰 칸의 가운데 (x, y)"""
        if self.best is None or value > self.best:
            self.best = value
            self.best_cell = cell
            self.no_gain = 0
        else:
            self.no_gain += 1