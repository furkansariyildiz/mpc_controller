import numpy as np

a_prev = 0.2 # m/s^2
U = np.array([0.6, 0.9])

H = np.array([
    [6.0, 2.0],
    [2.0, 4.0]
])

g = np.array([-8.0, -4.0])

def cost(U: np.ndarray):
    """
    @brief Cost function to convert cost from matrix.
    @param U: Input vector [U0, U1, ..., UN-1]
    @return cost value
    """
    return 0.5 * U.T @ H @ U + g.T @ U + 8

def original_cost(U: np.ndarray):
    """
    @brief Cost function to compare with original cost and matrix cost values
    @param U: Input vector [U0, U1, ..., UN-1]
    @return cost value
    """
    a0, a1 = U
    v1 = a0
    v2 = a0 + a1

    return (v1 - 2.0)**2 + (v2 - 2)**2 + a0**2 + a1**2

def margins(U: np.ndarray, a_prev: float):
    G = np.array([
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],

        [1.0, 0.0],
        [-1.0, 0.0],
        [-1.0, 1.0],
        [1.0, -1.0],

        [1.0, 0.0],
        [-1.0, 0.0],
        [1.0, 1.0],
        [-1.0, -1.0]
    ])

    h = np.array([
        1,
        1,
        1,
        1,

        0.5 + a_prev,
        0.5 - a_prev,
        0.5,
        0.5,

        2.0,
        0.0,
        2.0,
        0.0
    ])

    return h - G @ U

if __name__ == '__main__':
    print("Matrix cost function: ", cost(U))
    print("Original cost function: ", original_cost(U))
    print("Margins: ", margins(U, 0.2))
    print("Feasible:", np.all(margins(U, 0.2) >= -1e-9)) # that checks all margins are okay or not for the next step, to select the optimal control input.