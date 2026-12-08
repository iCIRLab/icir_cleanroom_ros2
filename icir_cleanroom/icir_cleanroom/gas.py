import math
import random

import numpy as np

from icir_cleanroom.grid import cell_center

# 시드로 가스소스를 뽑을 때의 범위
SOURCE_STRENGTH_RANGE = (0.5, 1.0)      # 세기
SOURCE_SIGMA_RANGE = (1.5, 3.0)         # 퍼짐 정도 [m]
DETECTION_THRESHOLD = 0.2               # 순찰 지점 중 하나라도 이 농도 이상이어야 받아들임
MAX_ATTEMPTS = 1000                     # 이만큼 뽑아도 못 찾으면 오류
TARGET_TIE = 1e-9                       # 도착 위치: 거리 차이가 이 값 이하면 같은 거리로 봄 [m]


def concentration(source, x, y):
    """ 가스 발생원(source)에서 (x, y)까지 멀수록 작아지는 농도."""
    source_x, source_y, strength, sigma = source
    distance_sq = (x - source_x) ** 2 + (y - source_y) ** 2
    return strength * np.exp(-distance_sq / (2.0 * sigma ** 2))


def source_bounds(info, reachable, step):
    """갈 수 있는 칸을 감싸는 네모 (x 최소, x 최대, y 최소, y 최대). 네 끝을 step의 배수로 바깥쪽에 맞춤"""
    rows, cols = np.nonzero(reachable)
    min_x, min_y = cell_center(info, rows.min(), cols.min())
    max_x, max_y = cell_center(info, rows.max(), cols.max())
    return (math.floor(min_x / step) * step, math.ceil(max_x / step) * step,
            math.floor(min_y / step) * step, math.ceil(max_y / step) * step)


def grid_axis(minimum, maximum, step):
    """minimum부터 maximum까지 step 간격의 좌표 (양 끝 포함)"""
    count = int(math.floor((maximum - minimum) / step + 1e-9))
    return [minimum + index * step for index in range(count + 1)]


def random_source(seed, bounds, step, patrol):
    """시드로 가스소스 (x, y, 세기, 퍼짐)를 뽑는다. 같은 시드면 항상 같은 결과
    위치는 bounds 안의 step 간격 격자점 중 하나. 순찰 지점(patrol) 중 하나라도
    DETECTION_THRESHOLD 이상이 되는 가스소스만 받아들인다 (LRS가 감지할 수 있게)."""
    rng = random.Random(seed)
    xs = grid_axis(bounds[0], bounds[1], step)
    ys = grid_axis(bounds[2], bounds[3], step)
    for _ in range(MAX_ATTEMPTS):
        source = (rng.choice(xs), rng.choice(ys),
                  rng.uniform(*SOURCE_STRENGTH_RANGE), rng.uniform(*SOURCE_SIGMA_RANGE))
        if any(concentration(source, x, y) >= DETECTION_THRESHOLD for x, y in patrol):
            return source
    raise ValueError(f'no detectable gas source in {MAX_ATTEMPTS} attempts (seed={seed})')

def source_targets(cells, x, y):
    """가스소스 (x, y)를 찾았을 때 로봇이 도착해야 하는 위치들.
    = 갈 수 있는 GMRF 칸(cells) 중 가스소스에서 가장 가까운 칸의 가운데.
    가스소스가 갈 수 있는 칸 안에 있으면 그 칸, 벽 안이면 가장 가까운 칸 (거리가 같은 칸이 여럿이면 모두)"""
    cells = np.asarray(cells)
    distance = np.hypot(cells[:, 0] - x, cells[:, 1] - y)
    return [(float(cx), float(cy)) for cx, cy in cells[distance <= distance.min() + TARGET_TIE]]
