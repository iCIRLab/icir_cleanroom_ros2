from icir_cleanroom.grid import world_to_cell

def select_ucb(gas_map, cells, skip):
    """아직 측정 안 한 칸 중 GMRF 추정 농도가 가장 높은 칸의 가운데 (x,y),
    없으면 None
    cells: 갈 수 있는 GMRF 칸 가운데 좌표(x,y)
    skip: 이미 목표로 골랐던 (x, y)"""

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

# 선택 방법 이름 -> 함수 (lrs_max, lrs_centroid, spiral은 나중에 추가)
SELECTORS = {
    'ucb': select_ucb,
}

# 전략 조합: (첫 목표 선택 방법, 이후 탐색 선택 방법) (M1, M2, M4~M6은 나중에 추가)
METHODS = {
    'M3': ('ucb', 'ucb'),
}


class HrsSearch:
    """HRS 한 번의 상태: 목표로 골랐던 칸, 걸음 수, 최고값, 최고값을 못 넘은 연속 횟수"""

    def __init__(self, method, patience, max_steps):
        self.method = method                            # 전략 조합 이름 (METHODS)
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
        target = SELECTORS[strategy](gas_map, cells, self.visited)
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