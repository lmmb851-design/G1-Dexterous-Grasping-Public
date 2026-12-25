from world import *

positions = [
    (0.315, -0.27),
    (0.30, -0.28),
    (0.325, -0.26),
    (0.31, -0.29),
    (0.33, -0.275),
]


def start_pose(k, j):
    p = settle(k, 0.001)[-1, 1:8].copy()
    p[:2] = positions[j]
    return p


def nominal(k):
    return {
        "005": dict(a=80, z=83, roll=7, y=-17, x=-2, scale=0.84),
        "013": dict(a=80, z=43, pitch=85, y=-17, x=-2, scale=0.84),
        "017": dict(a=80, z=43, pitch=85, y=-17, x=-2, scale=0.84),
        "009": dict(a=80, z=74, roll=10),
        "006": dict(a=80, z=124, y=-17, x=-2, scale=0.84),
    }[k]
