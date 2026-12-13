import matplotlib.pyplot as plt
import numpy as np


def simulate_discrete_pid(
    kp: float,
    ki: float,
    kd: float,
    t: np.ndarray,
    setpoint: float = 1.0,
    step_2_time: float | None = None,
    step_2_value: float = 1.0,
    disturbance_time: float | None = None,
    disturbance_amp: float = 0.0,
    u_limit: float = 8.0,
    deriv_filter_tau: float = 0.05,
    anti_windup: bool = True,
) -> dict[str, np.ndarray | float]:
    """
    Simula la planta G(s) = 1 / (s^2 + 3s + 2) en tiempo discreto
    con controlador PID discreto, filtro derivativo, anti-windup,
    saturacion de actuador y opcion de escalon secundario / perturbacion.
    """
    n = len(t)
    dt = float(t[1] - t[0])

    # Estados de la planta: x1 = salida y(t), x2 = derivada dy/dt
    x1 = np.zeros(n)
    x2 = np.zeros(n)
    u = np.zeros(n)
    sp = np.full(n, setpoint, dtype=float)

    if step_2_time is not None:
        sp[t >= step_2_time] = step_2_value

    integral = 0.0
    prev_error = sp[0] - x1[0]
    d_filtered = 0.0

    # Coeficiente de filtro de primer orden para el termino derivativo
    alpha = dt / (deriv_filter_tau + dt) if deriv_filter_tau > 0.0 else 1.0

    for k in range(n - 1):
        error = sp[k] - x1[k]

        # Derivada filtrada sobre el error
        raw_deriv = (error - prev_error) / dt
        d_filtered = (1.0 - alpha) * d_filtered + alpha * raw_deriv

        # Calculo tentativo de la integral
        candidate_integral = integral + error * dt
        u_unsat = kp * error + ki * candidate_integral + kd * d_filtered
        u_sat = float(np.clip(u_unsat, -u_limit, u_limit))

        # Anti-windup: solo acumula si no satura o si la senal tiende a salir de saturacion
        if not anti_windup:
            integral = candidate_integral
        else:
            not_saturated = abs(u_unsat) <= u_limit
            unwinding = (u_unsat > u_limit and error < 0.0) or (
                u_unsat < -u_limit and error > 0.0
            )
            if not_saturated or unwinding:
                integral = candidate_integral
                u_sat = float(np.clip(kp * error + ki * integral + kd * d_filtered, -u_limit, u_limit))

        u[k] = u_sat

        # Perturbacion externa opcional sobre la entrada de la planta
        dist = disturbance_amp if (disturbance_time is not None and t[k] >= disturbance_time) else 0.0

        # Integracion Euler de segundo orden: x2_dot = -2*x1 - 3*x2 + u + dist
        x1[k + 1] = x1[k] + x2[k] * dt
        x2[k + 1] = x2[k] + (-2.0 * x1[k] - 3.0 * x2[k] + u[k] + dist) * dt

        prev_error = error

    u[-1] = u[-2]

    # Metricas globales sobre la trayectoria
    final_sp = float(sp[-1])
    peak = float(np.max(x1))
    overshoot = max(0.0, (peak - final_sp) / abs(final_sp) * 100.0) if final_sp != 0.0 else 0.0
    steady_state_error = abs(final_sp - float(x1[-1]))

    # Tiempo de estabilizacion dentro de +-2% respecto al valor final esperado
    band = max(0.02 * abs(final_sp), 1e-4)
    settling_time = float(t[-1])
    for idx in range(n):
        if np.all(np.abs(x1[idx:] - sp[idx:]) <= band):
            settling_time = float(t[idx])
            break

    return {
        "y": x1,
        "u": u,
        "sp": sp,
        "overshoot": overshoot,
        "settling_time": settling_time,
        "sse": steady_state_error,
        "u_peak": float(np.max(np.abs(u))),
    }


def plot_responses(
    t: np.ndarray,
    results: dict[str, dict[str, np.ndarray | float]],
    u_limit: float = 8.0,
) -> None:
    """Grafica salida y(t) con referencia y senal de control u(t) con limites."""
    fig, (ax_y, ax_u) = plt.subplots(2, 1, figsize=(9.2, 7.2), sharex=True)

    first_sp = next(iter(results.values()))["sp"]
    ax_y.step(t, first_sp, where="post", color="black", linestyle="--", linewidth=1.2, label="Referencia")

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
        ax_u.plot(t, u, linewidth=1.8, label=f"{name}")

    ax_y.set_title("Simulador Discreto PID - Salida y(t) y Esfuerzo de Control u(t)")
    ax_y.set_ylabel("Salida y(t)")
    ax_y.grid(True, alpha=0.3)
    ax_y.legend(loc="lower right", fontsize=8.0)

    ax_u.axhline(u_limit, color="red", linestyle="--", linewidth=1.0, label=f"Saturacion +-{u_limit}")
    ax_u.axhline(-u_limit, color="red", linestyle="--", linewidth=1.0)
    ax_u.set_xlabel("Tiempo (s)")
    ax_u.set_ylabel("Control u(t)")
    ax_u.set_xlim(t[0], t[-1])
    ax_u.grid(True, alpha=0.3)
    ax_u.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    time_vec = np.linspace(0.0, 8.0, 801)
    u_max = 8.0

    pid_configs = {
        "Conservador": (1.5, 1.0, 0.8),
        "Balanceado": (4.5, 3.0, 0.9),
        "Agresivo": (10.0, 7.0, 0.3),
    }

    sim_results = {
        name: simulate_discrete_pid(
            kp,
            ki,
            kd,
            time_vec,
            setpoint=1.0,
            step_2_time=4.5,
            step_2_value=1.5,
            disturbance_time=2.5,
            disturbance_amp=-1.5,
            u_limit=u_max,
            deriv_filter_tau=0.05,
            anti_windup=True,
        )
        for name, (kp, ki, kd) in pid_configs.items()
    }

    print(f"{'Sintonía':12s} | {'OS (%)':>7s} | {'Ts (s)':>7s} | {'Error ss':>8s} | {'|u| max':>7s}")
    print("-" * 56)
    for label, data in sim_results.items():
        print(
            f"{label:12s} | "
            f"{data['overshoot']:7.1f} | "
            f"{data['settling_time']:7.2f} | "
            f"{data['sse']:8.4f} | "
            f"{data['u_peak']:7.2f}"
        )

    plot_responses(time_vec, sim_results, u_limit=u_max)
