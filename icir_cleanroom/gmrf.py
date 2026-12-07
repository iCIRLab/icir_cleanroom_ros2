import math

import numpy as np
from nav_msgs.msg import MapMetaData
from scipy.sparse import diags, identity, kron
from scipy.sparse.linalg import spsolve

from icir_cleanroom.grid import world_to_cell

SMOOTHNESS = 1.0            # 이웃 칸끼리 값이 비슷해야 하는 정도
PRIOR_PRECISION = 1.0       # 측정 없는 칸이 0으로 가려는 정도
MEASUREMENT_VARIANCE = 0.01 # 센서 오차 크기 (작을수록 측정값을 강하게 믿음)


def chain_neighbors(n):
    """한 줄로 늘어선 칸 n개의 이웃 관계 행렬."""
    degree = np.full(n, 2.0)
    degree[[0, -1]] = 1.0
    side = -np.ones(n - 1)
    return diags([side, degree, side], [-1, 0, 1])


class GasMap:
    def __init__(self, map_info, resolution):
        # map_info.resolution   : 원래 지도 0.05[m]
        # resolution            : GMRF 0.5[m]  
        self.info = MapMetaData()
        self.info.resolution = resolution
        self.info.width = math.ceil(map_info.width * map_info.resolution / resolution)
        self.info.height = math.ceil(map_info.height * map_info.resolution / resolution)
        self.info.origin = map_info.origin
        width, height = self.info.width, self.info.height
        neighbors = (kron(identity(height), chain_neighbors(width))
                     + kron(chain_neighbors(height), identity(width)))
        self.prior = SMOOTHNESS * neighbors + PRIOR_PRECISION * identity(width * height)
        self.trust = np.zeros(width * height)
        self.measured = np.zeros(width * height)

    def observe(self, x, y, value):
        """(x,y)가 들어 있는 칸에 측정값을 넣는다. 같은 칸이면 새 값으로 바꾼다. 넣은 칸의 가운데 (x, y)를 Return."""
        row, col = world_to_cell(self.info, x, y)
        index = row * self.info.width + col             # GMRF 계산을 위해 1차원 배열 index로 변환
        self.trust[index] = 1.0 / MEASUREMENT_VARIANCE  # 분산
        self.measured[index] = value                    # 측정 값
        return (self.info.origin.position.x + (col + 0.5) * self.info.resolution,   # 값을 넣은 칸의 가운데 (x, y)
                self.info.origin.position.y + (row + 0.5) * self.info.resolution)

    def estimate(self):
        """측정값과 이웃 규칙을 함께 만족하는 지도 전체 농도 (height x width)"""
        matrix = (self.prior + diags(self.trust)).tocsc()
        return spsolve(matrix, self.trust * self.measured).reshape(
            self.info.height, self.info.width)