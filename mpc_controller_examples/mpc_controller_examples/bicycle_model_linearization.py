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
    @brief 
    @param state_init: Initial state, Xbar0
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

if __name__ == '__main__':
    state_bar = np.array([0.0, 1.0, 0.5])
    u_bar = np.array([0.3])

    state = np.array([0.0, 1.0, 0.55])
    u = np.array([0.32])

    v, L, Ts = 4.0, 2.0, 0.1

    linear_next = predict_linear_step(
        state, u, state_bar, u_bar, v, L, Ts
    )

    nonlinear_next = nonlinear_step(state, u, v, L, Ts)

    print("Linear: ", linear_next)
    print("Nonlinear: ", nonlinear_next)
    print("Absolute difference: ", np.abs(linear_next - nonlinear_next))

    U_bar = np.array([[0.0], [0.0]])

    state_bar = np.array([0.0, 1.0, 0.0])
    X_bar = rollout_nonlinear(state_bar, U_bar, v, L, Ts)
    print("Xbar: ", X_bar)