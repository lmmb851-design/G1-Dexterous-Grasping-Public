import numpy as np

HOME = np.array([0.4, -0.55, 0, 1.1, 0, 0, 0])


def via(q):
    return np.array(
        [
            HOME,
            [0.4, -1.45, 0, 1.1, 0, 0, 0],
            [-0.25, -1.45, -0.45, 0.18, 0.35, -0.55, 0.20],
            q,
        ]
    )
