import matplotlib.pyplot as plt
import numpy as np


def simulate_discrete_pid(
    kp: float,
    ki: float,
    kd: float,
    t: np.ndarray,
    setpoint: float = 1.0,
    u_limit: float = 8.0,
) -> dict[str, np.ndarray | float]:
    """Simula G(s) = 1/(s^2 + 3s + 2) discretizada con PID y saturacion de u."""
    n = len(t)
    dt = float(t[1] - t[0])

    # Discretizacion de G(s) = 1 / (s^2 + 3s + 2) en espacio de estados:
    # x1_dot = x2
    # x2_dot = -2*x1 - 3*x2 + u
    x1 = np.zeros(n)  # salida y(t)
    x2 = np.zeros(n)  # derivada dy/dt
    u = np.zeros(n)   # senal de control saturada

    integral = 0.0
    prev_error = setpoint - x1[0]

    for k in range(n - 1):
        error = setpoint - x1[k]
        integral += error * dt
        derivative = (error - prev_error) / dt

        u_raw = kp * error + ki * integral + kd * derivative
        u[k] = np.clip(u_raw, -u_limit, u_limit)

        # Integracion Euler hacia adelante de la planta de 2do orden
        x1[k + 1] = x1[k] + x2[k] * dt
        x2[k + 1] = x2[k] + (-2.0 * x1[k] - 3.0 * x2[k] + u[k]) * dt

        prev_error = error

    u[-1] = u[-2]

    # Metricas aproximadas: sobreimpulso (%) y tiempo de estabilizacion (+-2%)
    peak = float(np.max(x1))
    overshoot = max(0.0, (peak - setpoint) / setpoint * 100.0) if setpoint != 0 else 0.0

    band = 0.02 * abs(setpoint)
    settling_time = float(t[-1])
    for idx in range(n):
        if np.all(np.abs(x1[idx:] - setpoint) <= band):
            settling_time = float(t[idx])
            break

    return {
        "y": x1,
        "u": u,
        "overshoot": overshoot,
        "settling_time": settling_time,
        "u_peak": float(np.max(np.abs(u))),
    }


def plot_responses(
    t: np.ndarray,
    results: dict[str, dict[str, np.ndarray | float]],
    setpoint: float = 1.0,
    u_limit: float = 8.0,
) -> None:
    """Grafica salida y(t) arriba y senal de control u(t) abajo."""
    fig, (ax_y, ax_u) = plt.subplots(2, 1, figsize=(8.8, 6.8), sharex=True)

    for name, data in results.items():
        y = data["y"]
        u = data["u"]
        os_val = data["overshoot"]
        ts_val = data["settling_time"]

        ax_y.plot(
            t,
            y,
            linewidth=2.0,
            label=f"{name} | OS: {os_val:.1f}% | Ts: {ts_val:.2f}s",
        )
        ax_u.plot(t, u, linewidth=1.8, label=f"{name} (sat)")

    ax_y.axhline(setpoint, color="black", linestyle="--", linewidth=1.0, label="Escalon (1.0)")
    ax_y.axhline(setpoint * 1.02, color="gray", linestyle=":", linewidth=1.0, label="Banda +-2%")
    ax_y.axhline(setpoint * 0.98, color="gray", linestyle=":", linewidth=1.0)
    ax_y.set_title("Respuesta al Escalon y Senal de Control (Con Saturacion)")
    ax_y.set_ylabel("Salida y(t)")
    ax_y.grid(True, alpha=0.3)
    ax_y.legend(loc="lower right", fontsize=8.0)

    ax_u.axhline(u_limit, color="red", linestyle="--", linewidth=1.0, label=f"Limite +-{u_limit}")
    ax_u.axhline(-u_limit, color="red", linestyle="--", linewidth=1.0)
    ax_u.set_xlabel("Tiempo (s)")
    ax_u.set_ylabel("Control u(t)")
    ax_u.set_xlim(t[0], t[-1])
    ax_u.grid(True, alpha=0.3)
    ax_u.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    time_vec = np.linspace(0.0, 6.0, 601)
    u_max = 8.0

    pid_configs = {
        "Conservador": (1.5, 1.0, 0.8),
        "Balanceado": (4.5, 3.0, 0.9),
        "Agresivo": (10.0, 7.0, 0.3),
    }

    sim_results = {
        name: simulate_discrete_pid(kp, ki, kd, time_vec, setpoint=1.0, u_limit=u_max)
        for name, (kp, ki, kd) in pid_configs.items()
    }

    for label, data in sim_results.items():
        print(
            f"{label:12s} | "
            f"OS: {data['overshoot']:.1f}% | "
            f"Ts: {data['settling_time']:.2f}s | "
            f"|u| pico: {data['u_peak']:.2f}"
        )

    plot_responses(time_vec, sim_results, setpoint=1.0, u_limit=u_max)
