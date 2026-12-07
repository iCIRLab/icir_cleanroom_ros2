from icir_cleanroom.grid import cell_center, world_to_cell

# 선택 방법은 모두 같은 입력을 받고, 고른 칸의 가운데 (x, y)를 돌려준다. 고를 칸이 없으면 None
#   gas_map: GMRF 가스 지도
#   cells: 갈 수 있는 GMRF 칸 가운데 좌표 (N x 2)
#   skip: 이미 목표로 골랐던 (x, y)
#   samples: HRS 시작 직전 LRS 바퀴의 측정값 [(잰 칸 가운데 (x, y), 농도), ...]


def nearest_cell(cells, x, y, skip):
    """cells 중 skip에 없는 칸에서 (x, y)에 가장 가까운 칸의 가운데 (x, y), 없으면 None"""
    left = [(float(cx), float(cy)) for cx, cy in cells if (float(cx), float(cy)) not in skip]
    if not left:
        return None
    return min(left, key=lambda c: (c[0] - x) ** 2 + (c[1] - y) ** 2)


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
    return nearest_cell(cells, x, y, skip)


def select_lrs_centroid(gas_map, cells, skip, samples):
    """LRS 바퀴 측정 위치를 농도로 가중 평균한 점(농도 중심)의 칸에 가장 가까운 칸"""
    weights = [max(0.0, value) for _, value in samples]   # 음수 농도는 0으로
    total = sum(weights)
    if total <= 0:
        return None
    x = sum(cell[0] * w for (cell, _), w in zip(samples, weights)) / total
    y = sum(cell[1] * w for (cell, _), w in zip(samples, weights)) / total
    row, col = world_to_cell(gas_map.info, x, y)
    return nearest_cell(cells, *cell_center(gas_map.info, row, col), skip)   # 농도 중심이 든 GMRF 칸의 가운데 기준


# 나선 방향: (행, 열) 변화. 동 -> 북 -> 서 -> 남 (행이 커지면 y가 커짐 = 북)
SPIRAL_DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))


class Spiral:
    """중심 칸에서 바깥으로 네모 나선을 그리며 칸을 하나씩 고른다.
    중심이 바뀌면 새 중심에서 처음부터 다시 돈다. 한 번 지나간 칸은 다시 보지 않는다."""

    def __init__(self):
        self.center = None      # 나선 중심 칸의 가운데 (x, y) (아직 없으면 None)
        self.cursor = None      # 나선에서 다음 칸을 꺼내는 반복자 (중심이 바뀌면 None)

    def recenter(self, center):
        """나선 중심을 바꾼다. 다음 select에서 새 중심 바로 옆 칸부터 돈다."""
        self.center = center
        self.cursor = None

    def cells(self, info):
        """중심 다음 칸부터 나선 순서로 (행, 열)을 내놓는다. 지도 전체를 덮으면 끝
        한 변 길이: 1, 1, 2, 2, 3, 3, ... 칸"""
        row, col = world_to_cell(info, *self.center)
        radius = max(row, info.height - 1 - row, col, info.width - 1 - col)  # 중심에서 가장 먼 지도 끝까지 칸 수
        length = 1
        direction = 0
        for _ in range(2 * radius + 1):
            for _ in range(2):                  # 같은 길이로 두 변
                d_row, d_col = SPIRAL_DIRECTIONS[direction % 4]
                for _ in range(length):
                    row += d_row
                    col += d_col
                    yield row, col
                direction += 1
            length += 1

    def select(self, gas_map, cells, skip, samples):
        """나선 순서에서 다음으로 나오는, 갈 수 있고 아직 측정 안 했고 목표로 고른 적 없는 칸. 나선이 끝나면 None"""
        if self.center is None:
            return None
        info = gas_map.info
        if self.cursor is None:
            self.cursor = self.cells(info)
        measured = gas_map.trust.reshape(info.height, info.width) > 0  # 측정값이 들어간 칸 = True
        by_cell = {}                                                    # (행, 열) -> 갈 수 있는 칸 가운데 (x, y)
        for x, y in cells:
            x, y = float(x), float(y)
            by_cell[world_to_cell(info, x, y)] = (x, y)
        for row, col in self.cursor:
            target = by_cell.get((row, col))
            if target is not None and not measured[row, col] and target not in skip:
                return target
        return None


# 선택 방법 이름 -> 함수 (spiral은 HrsSearch마다 나선 상태가 따로 있어서 HrsSearch 안에서 붙임)
SELECTORS = {
    'ucb': select_ucb,
    'lrs_max': select_lrs_max,
    'lrs_centroid': select_lrs_centroid,
}

# 전략 조합: (첫 목표 선택 방법, 이후 탐색 선택 방법)
METHODS = {
    'M1': ('lrs_max', 'ucb'),
    'M2': ('lrs_max', 'spiral'),
    'M3': ('ucb', 'ucb'),
    'M4': ('ucb', 'spiral'),
    'M5': ('lrs_centroid', 'ucb'),
    'M6': ('lrs_centroid', 'spiral'),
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
        self.target = None                              # 마지막으로 고른 목표 (x, y)
        self.spiral = Spiral()                          # spiral 방법의 나선 상태
        self.selectors = dict(SELECTORS, spiral=self.spiral.select)

    def stop_reason(self):
        """끝낼 조건이 됐으면 그 이유, 아니면 None"""
        if self.no_gain >= self.patience:
            return f'no improvement in {self.patience} steps'
        if self.step >= self.max_steps:
            return f'max {self.max_steps} steps'
        return None

    def next_target(self, gas_map, cells):
        """전략에 따라 다음 칸을 고른다. (칸 (x, y) 또는 None, 쓴 선택 방법 이름)
        첫 측정에 성공하기 전까지는 첫 목표 선택 방법, 그 뒤로는 이후 탐색 선택 방법을 쓴다."""
        strategy = self.first if self.best is None else self.search
        target = self.selectors[strategy](gas_map, cells, self.visited, self.samples)
        if target is not None:
            self.visited.add(target)
            self.step += 1
            self.target = target
        return target, strategy

    def record(self, value, cell):
        """측정값이 최고값을 넘으면 최고값과 그 칸을 바꾸고, 못 넘으면 연속 정체 횟수를 1 늘린다.
        cell: 값을 잰 칸의 가운데 (x, y)
        spiral 방법이면 나선 중심을 옮긴다: 첫 측정은 첫 목표 칸, 그 뒤로는 최고값을 넘은 칸"""
        first = self.best is None
        if first or value > self.best:
            if self.search == 'spiral':
                self.spiral.recenter(self.target if first else cell)
            self.best = value
            self.best_cell = cell
            self.no_gain = 0
        else:
            self.no_gain += 1