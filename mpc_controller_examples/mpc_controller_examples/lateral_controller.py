import math
from time import perf_counter
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# System Model: Xnext = A * X + B * U
# X = [x (m), y (m), psi (rad)], U = [delta (rad/s)]

# Initialize
x = 0.0 # m
y = 0.0 # m
psi = 0.0 # rad
delta_actual = 0.0 # rad 
delta_prev = 0.0 # rad
delta_delayed = 0.0 # rad
command_queue = []
v = 4.0 # m/s

L = 2.0 # m
L_model = L # m No model mismatch
L_plant = L # m No model mismatch
tau_model = 0.3 # Road wheel angle actuator time constant (s)
tau_plant = 0.3 # Road wheel angle actuator time constant (s)

Td = 0.2 # s Delay Time
Td_model = 0.2 # s Delay Time of the Model
Ts = 0.1 # s Sampling Time
simulation_step = 200 # Simulation Step
N = 10 # Horizon

disturbance_gain_x = 0.0 # m 
disturbance_gain_y = 0.0 # m
disturbance_gain_psi = 0.0 # rad

# Weights
Qy = 10
Qpsi = 5 
Rdelta = 1 
Sdelta = 1 

# Constrains:
delta_max = math.radians(25) # rad
delta_rate_max = math.radians(60) # rad/s
delta_change_max = delta_rate_max * Ts # rad

def closest_point_on_segment(position: list, A: list, B: list):
    """
    @brief Find closest point on the segment.
    @param position: [x, y]
    @param A: [x, y]
    @param B: [x, y]
    @return [x_ref, y_ref, psi_ref]
    """
    d = [b - a for a, b in zip(A, B)]
    w = [p - a for a, p in zip (A, position)]

    t = sum(wi * di for wi, di in zip (w, d)) / sum(di * di for di in d)
    t = max(0, min(1, t))

    x_ref, y_ref = [a + t * di for a, di in zip(A, d)] 
    psi_ref = math.atan2(B[1] - A[1], B[0] - A[0])

    return x_ref, y_ref, psi_ref
    
def find_reference(position: list, path: list, start_index: int = 0, end_index = None):
    """
    @brief Find reference with the path.
    @param position: [x, y]
    @param path: At least two point like [x, y]
    @param start_index: Start index of the path.
    @param end_index: End index of the path.
    return [x_ref, y_ref, psi_ref], best_index
    """
    if end_index is None:
        end_index = len(path) - 1
    min_distance_square = float(math.inf)
    x_ref, y_ref, psi_ref = [math.inf, math.inf, math.inf]
    x, y = position
    best_index = -1
    for i in range(start_index, end_index):
        x_ref_i, y_ref_i, psi_ref_i = closest_point_on_segment(position, path[i], path[i + 1])
        distance_square = (x - x_ref_i)**2 + (y - y_ref_i)**2
        if distance_square < min_distance_square:
            min_distance_square = distance_square
            x_ref, y_ref, psi_ref = x_ref_i, y_ref_i, psi_ref_i
            best_index = i
    
    return (x_ref, y_ref, psi_ref), best_index

def tracking_errors(state: list, reference: list):
    """
    @brief Calculates the tracking errors for the current state and reference.
    @param state: [x (m), y (m), psi (rad)] Current state of the system.
    @param reference: [x_ref (m), y_ref (m), psi_ref (rad)] Reference state of the system.
    @return Tracking errors [e_y (m), e_psi (rad)].
    """
    x, y, psi = state
    x_ref, y_ref, psi_ref = reference

    e_y = -math.sin(psi_ref) * (x - x_ref) + math.cos(psi_ref) * (y - y_ref)

    e_psi = math.atan2(math.sin(psi - psi_ref), math.cos(psi - psi_ref))

    return e_y, e_psi

def add_delay(queue: list, value: float, Td: float, Ts: float):
    """
    @brief Delay function to add delay to queue like FOPDT.
    @param queue: List to use delay values.
    @param value: Value to be delayed. 
    @param Td: Dead time.
    @param Ts: Sampling time.
    @return delayed_value, queue.

    """
    if Ts <= 0 or Td < 0:
        raise ValueError("Ts must be positive and Td nonnegative.")
    
    delay_steps = round(Td / Ts)

    if not math.isclose(Td, delay_steps * Ts, abs_tol=1e-9):
        raise ValueError("Td must be an integer multiple of Ts.")

    if delay_steps == 0:
        return value, queue

    queue.append(value)

    if len(queue) <= delay_steps:
        return 0.0, queue

    return queue.pop(0), queue    

# ------------------------ MPC Side ------------------------  
def predict(state_init: list, U: list, v: float, L: float, Ts: float, tau: float, Td: float, command_queue: list):
    """
    @brief Model of the system.
    @param state_init: [x (m), y (m), psi (rad)] First state of the system.
    @param U: Input list. [delta] (rad/s) 
    @param v: Constant speed. (m/s)
    @param Ts: Sampling time. (s)
    @param N: Horizon
    @param L: Vehicle wheelbase. (m)
    @param tau: Time constant of RWA (model side) (s)
    @param Td: Dead time of the model. (s)
    @param command_queue: Command queue to add delay. ([a, b])
    @return: Predicted states.
    """
    X = []
    x, y, psi, delta_actual = state_init

    prediction_queue = command_queue.copy()

    for delta_command in U:
        delta_delayed, prediction_queue = add_delay(prediction_queue, delta_command, Td, Ts)
        
        x_next = x + Ts * v * math.cos(psi)
        y_next = y + Ts * v * math.sin(psi)
        psi_next = psi + Ts * v / L * math.tan(delta_actual)

        delta_actual_next = delta_actual + Ts / tau * (delta_delayed - delta_actual)

        x, y, psi, delta_actual = (x_next, y_next, psi_next, delta_actual_next)
        
        X.append([x, y, psi, delta_actual])

    return X 

def solve_mpc(state_init: list, delta_prev: float, path: list[list], command_queue: list, U_guess: list = None):
    """
    @brief Calculates the optimal delta command for the current state.
    @param  state_init: [x (m), y (m), psi (rad)] First state of the system.
    @param delta_prev: Applied the previous delta command. (rad/s)
    @return: Optimal delta command.
    """
    _, current_index = find_reference(state_init[:2], path)
    start_index = max(0, current_index - 5)
    end_index = min(len(path) - 1, current_index + 21)
    queue_snapshot = command_queue.copy()

    def cost(U: list):
        """
        @brief Calculation of the cost function J
        @param U: Road wheel angle command list.
        @return Cost function -> J
        """
        X = predict(state_init, U, v, L_model, Ts, tau_model, Td_model, queue_snapshot)
        U_total = [delta_prev, *U]

        tracking_cost = 0.0
        input_cost = 0.0

        for i in range(0, len(U)):
            reference, _ = find_reference(X[i][:2], path, start_index, end_index)
            e_y, e_psi = tracking_errors(X[i][:3], reference)
            tracking_cost += Qy * e_y**2 + Qpsi * e_psi**2
            input_cost += (Rdelta * U_total[i + 1]**2) + (Sdelta * (U_total[i + 1] - U_total[i])**2)

        return tracking_cost + input_cost

    def margins(U: list):
        """
        @brief Calculation of margin function to use constrains on the optimiezr.
        @param U: Road wheel angle command list
        @return Margin list
        """
        U_total = [delta_prev, *U]

        values = []

        for i in range(0, len(U)):
            d_delta = U_total[i + 1] - U_total[i]

            values.extend([
                delta_max - U[i],
                U[i] + delta_max,
                delta_change_max - d_delta,
                d_delta + delta_change_max
            ])

        return values

    result = minimize(
        fun=cost,
        x0=U_guess if U_guess is not None else [0.0] * N,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": margins}],
        options={"ftol": 1e-10, "maxiter": 200}
    )

    return result

def plot_tracking(path, state_history, Ts):
    """
    @brief Plots the reference path and the vehicle path.
    @param path: List of reference points [[x, y], ...].
    @param state_history: List of vehicle states [[x, y, psi], ...].
    @param Ts: Sampling time (s).
    """
    path_x, path_y = zip(*path)
    vehicle_x = [s[0] for s in state_history]
    vehicle_y = [s[1] for s in state_history]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(path_x, path_y, "k--", label="Reference path")
    ax.plot(vehicle_x, vehicle_y, "b-", label="Vehicle path")
    ax.scatter(vehicle_x[0], vehicle_y[0], color="green",
               label="Start", zorder=3)

    ax.set(
        xlabel="x [m]",
        ylabel="y [m]",
        title="MPC — Sinusoidal Path Tracking",
    )
    ax.grid(True)
    ax.legend()

    annotation = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(15, 15),
        textcoords="offset points",
        bbox=dict(boxstyle="round", fc="white", alpha=0.9),
        arrowprops=dict(arrowstyle="->"),
    )
    annotation.set_visible(False)

    def on_hover(event):
        annotation.set_visible(False)

        if event.inaxes == ax:
            points = ax.transData.transform(
                list(zip(vehicle_x, vehicle_y))
            )
            distances = (
                (points[:, 0] - event.x)**2
                + (points[:, 1] - event.y)**2
            )
            index = int(distances.argmin())

            if distances[index] <= 12**2:
                annotation.xy = (vehicle_x[index], vehicle_y[index])
                annotation.set_text(
                    f"t = {index * Ts:.1f} s\n"
                    f"x = {vehicle_x[index]:.3f} m\n"
                    f"y = {vehicle_y[index]:.3f} m"
                )
                annotation.set_visible(True)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_hover)
    fig.tight_layout()

def plot_steering(delta_command_history, delta_actual_history, Ts):
    """
    @brief Plots the steering actuator response.
    @param delta_command_history: List of commanded road wheel angles [rad].
    @param delta_actual_history: List of actual road wheel angles [rad].
    @param Ts: Sampling time (s).
    """
    command_times = [
        i * Ts for i in range(len(delta_command_history))
    ]
    actual_times = [
        i * Ts for i in range(len(delta_actual_history))
    ]

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.step(
        command_times,
        [math.degrees(d) for d in delta_command_history],
        where="post",
        label="Command",
    )
    ax.plot(
        actual_times,
        [math.degrees(d) for d in delta_actual_history],
        label="Actual",
    )

    ax.set(
        xlabel="Time [s]",
        ylabel="Road wheel angle [deg]",
        title="Steering Actuator Response",
    )
    ax.grid(True)
    ax.legend()
    fig.tight_layout()

if __name__ == '__main__':
    # y_ref = sin(0.2 * x), x: 0-100 m, sample of example: 0.5 m
    x_samples = [0.5 * i for i in range(0, 201)]
    path = [[x, math.sin(0.2 * x)] for x in x_samples]
    position = [4.0, 1.5]

    delta_actual = 0.0
    delta_prev = 0.0

    psi_init = math.atan2(0.2 * math.cos(0.2 * position[0]), 1.0)
    state = [*position, psi_init, delta_actual]
    state_history = [state.copy()]
    U_guess = [0.0] * N 
    
    reference, best_index = find_reference(position, path)
    tracking_error = tracking_errors(state[:3], reference)

    solve_time_history = []
    solve_time_error_threshold = []
    e_y_history = []
    e_psi_history = []
    iteration_history = []

    # Initialize histories for the first iteration (First Order Model of the actuator - RWA)
    delta_actual_history = [delta_actual]
    delta_command_history = []

    for i in range(0, simulation_step):
        start = perf_counter()
        result = solve_mpc(state, delta_prev, path, command_queue, U_guess)
        solve_time = perf_counter() - start
        t = i * Ts

        # Disturbances
        disturbance_x = disturbance_gain_x if 8.0 <= t < 10.0 else 0.0
        disturbance_y = disturbance_gain_y if 8.0 <= t < 10.0 else 0.0
        disturbance_psi = disturbance_gain_psi if 8.0 <= t < 10.0 else 0.0

        if solve_time >= Ts:
            solve_time_error_threshold.append(solve_time)
        print(f"Solve time: {solve_time * 1000:.4f} ms")
        if result.success:
            delta_command = float(result.x[0])
            x, y, psi, delta_actual = state
            
            x_next = x + Ts * (v * math.cos(psi) + disturbance_x)
            y_next = y + Ts * (v * math.sin(psi) + disturbance_y)
            psi_next = psi + Ts * (v / L_plant * math.tan(delta_actual) + disturbance_psi)

            # Iteration of the first order model of the actuator (RWA)
            delta_delayed, command_queue = add_delay(command_queue, delta_command, Td, Ts)
            delta_actual_next = delta_actual + Ts / tau_plant * (delta_delayed - delta_actual)

            # State History
            state = [x_next, y_next, psi_next, delta_actual_next]
            state_history.append(state.copy())

            # Delta Command and Actual History
            delta_command_history.append(delta_command)
            delta_actual_history.append(delta_actual_next)

            delta_prev = delta_command
            U_guess = [*result.x[1:], float(result.x[-1])]

            reference, best_index = find_reference(state[:2], path)
            e_y, e_psi = tracking_errors(state[:3], reference)
            iteration = result.nit

            solve_time_history.append(solve_time)
            e_y_history.append(e_y)        
            e_psi_history.append(e_psi)
            iteration_history.append(iteration)

            print("Minimum Cost:", result.fun)
            print("Solver iterations:", iteration)
            print("Next state: ", state)
            print("Lateral Error: ", e_y)
            print("Heading Error: ", e_psi)
            print("Best index: ", best_index)
            print("Applied steering command [deg]: ", math.degrees(delta_prev))
            print("\n--------------------------------\n")
        else:
            print("MPC optimization failed at step ", i)
            print("Status:", result.status)
            print("Message:", result.message)
            print("Iterations:", result.nit)
            break

    mean_iteration = sum(iteration_history) / len(iteration_history)
    mean_solve_time = 1000 * sum(solve_time_history) / len(solve_time_history)
    count_solve_time_error = len(solve_time_error_threshold)
    rms_y = math.sqrt(sum(e_y_sample**2 for e_y_sample in e_y_history) / len(e_y_history))
    rms_y_first_5_seconds = math.sqrt(sum(e_y_history[i]**2 for i in range(min(len(e_y_history), int(5 / Ts)))) / min(len(e_y_history), int(5 / Ts)))
    rms_y_between_first_5_and_8_seconds = math.sqrt(sum(e_y_history[i]**2 for i in range(min(len(e_y_history), int(5 / Ts)), min(len(e_y_history), int(8 / Ts)))) / max(1, min(len(e_y_history), int(8 / Ts)) - min(len(e_y_history), int(5 / Ts))))
    rms_y_between_first_8_and_10_seconds = math.sqrt(sum(e_y_history[i]**2 for i in range(min(len(e_y_history), int(8 / Ts)), min(len(e_y_history), int(10 / Ts)))) / max(1, min(len(e_y_history), int(10 / Ts)) - min(len(e_y_history), int(8 / Ts))))
    rms_y_between_first_10_and_13_seconds = math.sqrt(sum(e_y_history[i]**2 for i in range(min(len(e_y_history), int(10 / Ts)), min(len(e_y_history), int(13 / Ts)))) / max(1, min(len(e_y_history), int(13 / Ts)) - min(len(e_y_history), int(10 / Ts))))
    rms_y_between_first_13_and_20_seconds = math.sqrt(sum(e_y_history[i]**2 for i in range(min(len(e_y_history), int(13 / Ts)), min(len(e_y_history), int(20 / Ts)))) / max(1, min(len(e_y_history), int(20 / Ts)) - min(len(e_y_history), int(13 / Ts))))
    rms_y_last_15_seconds = math.sqrt(sum(e_y_history[i]**2 for i in range(max(0, len(e_y_history) - int(15 / Ts)), len(e_y_history))) / min(len(e_y_history), int(15 / Ts)))

    print("Mean Iteration: ", mean_iteration)
    print("Mean Solve Time: ", mean_solve_time)
    print("RMS Lateral Error. ", rms_y)
    print("RMS Lateral Error (First 5 seconds): ", rms_y_first_5_seconds)
    print("RMS Lateral Error (Between 5 and 8 seconds): ", rms_y_between_first_5_and_8_seconds)
    print("RMS Lateral Error (Between 8 and 10 seconds): ", rms_y_between_first_8_and_10_seconds)
    print("RMS Lateral Error (Between 10 and 13 seconds): ", rms_y_between_first_10_and_13_seconds)
    print("RMS Lateral Error (Between 13 and 20 seconds): ", rms_y_between_first_13_and_20_seconds)
    print("RMS Lateral Error (Last 15 seconds): ", rms_y_last_15_seconds)
    print("Solve Time Error Threshold Count: ", count_solve_time_error)

    plot_tracking(path, state_history, Ts)
    plot_steering(delta_command_history, delta_actual_history, Ts)
    plt.show()
    
