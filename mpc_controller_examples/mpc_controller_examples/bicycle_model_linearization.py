import numpy as np
import math


def nonlinear_step(state: np.ndarray, u: np.ndarray, v: float, L: float, Ts: float):
    """
    @brief Calculate the next state of the bicycle model.
    @param state: Current state of the bicycle model [x, y, psi].
    @param u: Control input [delta].
    @param v: Velocity of the bicycle.
    @param L: Wheelbase of the bicycle.
    @param Ts: Sampling time.
    @return Next state of the bicycle model [x_next, y_next, psi_next].
    """
    x, y, psi = state
    delta, = u
    
    x_next = x + Ts * v * math.cos(psi)
    y_next = y + Ts * v * math.sin(psi)
    psi_next = psi + Ts * v / L * math.tan(delta)

    return np.array([x_next, y_next, psi_next])

def linearize(state_bar: np.ndarray, u_bar: np.ndarray, v: float, L: float, Ts: float):
    """
    @brief Calculate the linearize model around the operating point (x_bar, u_bar).
    @param state_bar: Operating point of system.
    @param u_bar: Operating point of input.
    @param v: Velocity of bicycle.
    @param L: Wheelbase of the bicycle.
    @param Ts: Sampling time.
    @return A, B
    """
    x_bar, y_bar, psi_bar = state_bar
    delta_bar, = u_bar
    
    A = np.array([
        [1, 0, -Ts * v * math.sin(psi_bar)],
        [0, 1, Ts * v * math.cos(psi_bar)],
        [0, 0, 1]
    ])

    B = np.array([
        [0],
        [0],
        [Ts * v / (L * math.cos(delta_bar)**2)]
    ])

    return A, B

def predict_linear_step(state: np.ndarray, u: np.ndarray, state_bar: np.ndarray, u_bar: np.ndarray, v: float, L: float, Ts: float):
    A, B = linearize(state_bar, u_bar, v, L, Ts)
    f_bar = nonlinear_step(state_bar, u_bar, v, L, Ts)

    return A @ (state - state_bar) + B @ (u - u_bar) + f_bar

def rollout_nonlinear(state_init: np.ndarray, U: np.ndarray, v: float, L: float, Ts: float):
    """
    @brief Rollout nonlinear function.
    @param state_init: Initial state, like Xbar0.
    @param U: Input vector.
    @param v: Velocity of bicycle.
    @param L: Wheelbase of the bicycle.
    @param Ts: Sampling time.
    @return X_list 
    """
    xi = state_init.copy() 
    X_list = [xi]
    
    for ui in U:
        xi = nonlinear_step(xi, ui, v, L, Ts)
        X_list.append(xi)

    return np.array(X_list)

def rollout_linear(state_init: np.ndarray, U: np.ndarray, X_bar: np.ndarray, U_bar: np.ndarray, v: float, L: float, Ts: float):
    """
    @brief Rollout linear function.
    @param state_init: Initial state, like Xhead0.
    @param U: Input vector like [U0, U1, ..., UN-1]
    @param X_bar: Nominal states [Xbar0, Xbar1, ..., XbarN].
    @param U_bar: Ubar vector like [ubar0, ubar1, ..., ubarN-1]
    @param v: Velocity of bicycle.
    @param L: Wheelbase of bicycle.
    @param Ts: Sampling time.
    @return Xhead
    """
    xi = state_init.copy()
    X_list = [xi]

    for i, ui in enumerate(U):
        xi = predict_linear_step(xi, ui, X_bar[i], U_bar[i], v, L, Ts)
        X_list.append(xi)

    return np.array(X_list)

if __name__ == '__main__':
    v, L, Ts = 4.0, 2.0, 0.1

    state_bar = np.array([0.0, 1.0, 0.0])
    U_bar = np.array([[0.1], [0.2]])

    U = np.array([[0.1], [0.0]])

    X_bar = rollout_nonlinear(state_bar, U_bar, v, L, Ts)

    X_head = rollout_linear(state_bar, U, X_bar, U_bar, v, L, Ts)

    X_nonlinear_head = rollout_nonlinear(state_bar, U, v, L, Ts)
    
    print("Xbar:\n", X_bar)
    print("Xhead:\n", X_head)
    print("Xnonlinearhead:\n", X_nonlinear_head)
    print("Absolute difference:\n", np.abs(X_head - X_nonlinear_head))