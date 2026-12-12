import control as ct
import matplotlib.pyplot as plt
import numpy as np


def build_plant() -> ct.TransferFunction:
    """Planta de segundo orden: G(s) = 1 / (s^2 + 3s + 2)."""
    return ct.TransferFunction([1.0], [1.0, 3.0, 2.0])


def build_pid(kp: float, ki: float, kd: float) -> ct.TransferFunction:
    """Controlador PID paralelo: C(s) = Kp + Ki/s + Kd*s."""
    return ct.TransferFunction([kd, kp, ki], [1.0, 0.0])


def simulate_configs(
    plant: ct.TransferFunction,
    configs: dict[str, tuple[float, float, float]],
    t: np.ndarray,
) -> dict[str, tuple[np.ndarray, dict]]:
    """Simula la respuesta al escalon y obtiene metricas de desempeno."""
    results: dict[str, tuple[np.ndarray, dict]] = {}

    for name, (kp, ki, kd) in configs.items():
        pid = build_pid(kp, ki, kd)
        closed_loop = ct.feedback(pid * plant, 1.0)
        _, y = ct.step_response(closed_loop, T=t)
        info = ct.step_info(closed_loop, T=t)
        results[name] = (y, info)

    return results


def plot_step_responses(
    t: np.ndarray,
    results: dict[str, tuple[np.ndarray, dict]],
    setpoint: float = 1.0,
) -> None:
    """Grafica la respuesta al escalon y la banda de tolerancia del 2%."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for name, (y, info) in results.items():
        ax.plot(
            t,
            y,
            linewidth=2.0,
            label=f"{name} | OS: {info['Overshoot']:.1f}% | Ts: {info['SettlingTime']:.2f}s",
        )

    ax.axhline(setpoint, color="black", linestyle="--", linewidth=1.0, label="Escalon (1.0)")
    ax.axhline(setpoint * 1.02, color="gray", linestyle=":", linewidth=1.0, label="Banda +-2%")
    ax.axhline(setpoint * 0.98, color="gray", linestyle=":", linewidth=1.0)

    ax.set_title("Respuesta al Escalon - Comparacion de Sintonias PID")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Salida y(t)")
    ax.set_xlim(t[0], t[-1])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    plant = build_plant()
    time_vec = np.linspace(0.0, 6.0, 601)

    pid_configs = {
        "Conservador": (1.5, 1.0, 0.8),
        "Balanceado": (4.5, 3.0, 0.9),
        "Agresivo": (10.0, 7.0, 0.3),
    }

    sim_results = simulate_configs(plant, pid_configs, time_vec)

    for label, (_, metrics) in sim_results.items():
        print(
            f"{label:12s} | "
            f"Sobreimpulso: {metrics['Overshoot']:.1f}% | "
            f"Estabilizacion: {metrics['SettlingTime']:.2f}s"
        )

    plot_step_responses(time_vec, sim_results)
