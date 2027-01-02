import numpy as np
from scipy import sparse
from scipy.optimize import minimize
import osqp

N = 2

a_prev = 0.2 # m/s^2
U = np.array([0.6, 0.9])

H = np.array([
    [6.0, 2.0],
    [2.0, 4.0]
])

g = np.array([-8.0, -4.0])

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

def margins(U: np.ndarray):
    return h - G @ U

def solve_slsqp():
    result = minimize(
        fun=cost,
        x0=[0.0] * N,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": margins}],
        options={"ftol": 1e-10, "maxiter": 200}
    )

    return result

def create_osqp_solver():
    """
    @return osqp.OSQP()
    """
    solver = osqp.OSQP()

    solver.setup(
        P=sparse.csc_matrix(H),
        q=g,
        A=sparse.csc_matrix(G),
        l=np.full(h.shape, -np.inf),
        u=h,
        eps_abs=1e-9,
        eps_rel=1e-9,
        verbose=False,
    )

    return solver

if __name__ == '__main__':
    # Solve QP with SLSQP
    slsqp_result = solve_slsqp()
    if slsqp_result.success:
        print("SQLP Status: solved")
        print("Optimal solution: ", slsqp_result.x)
        print("Minimum cost:", slsqp_result.fun)
        print("Original cost:", original_cost(slsqp_result.x))
        print("Optimal margins:", margins(slsqp_result.x))
        print("Optimal feasible:", np.all(margins(slsqp_result.x) >= -1e-9))
    else:
        print("Optimization failed.")

    print("\n---\n")
    print("a_prev_tests: ", "\n---\n")
    # Solve QP with OSQP
    solver = create_osqp_solver()

    for a_prev_test in [0.0, 0.2, 0.5]:
        h_current = h.copy()
        h_current[4] = 0.5 + a_prev_test
        h_current[5] = 0.5 - a_prev_test

        solver.update(u=h_current)
        osqp_result = solver.solve()

        print("\nPrevious acceleration: ", a_prev_test)
        print("OSQP status: ", osqp_result.info.status)

        if osqp_result.info.status == "solved":
            U_opt = osqp_result.x
            current_margins = h_current - G @ U_opt

            print("Optimal inputs: ", U_opt)
            print("Original cost: ", original_cost(U_opt))
            print("Margins:", current_margins)
            print("Feasible: ", np.all(current_margins >= -1e-8))
        