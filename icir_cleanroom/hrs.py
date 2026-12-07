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