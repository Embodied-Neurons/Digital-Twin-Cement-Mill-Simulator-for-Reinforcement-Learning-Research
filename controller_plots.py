from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def save_controller_plot(result, config, path):
    """Zapisuje wykres Blaine'a i RPM do jednego pliku PNG."""

    series = result.series
    times = series["time_min"]
    blaine = series["blaine_cm2_g"]
    rpm = series["separator_rpm"]

    target = config.controller.target_blaine
    tolerance = config.controller.blaine_tolerance

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    # Blaine produktu.
    axes[0].plot(times, blaine, label="Blaine produktu", linewidth=2)
    axes[0].axhline(
        target,
        linestyle="--",
        linewidth=1.5,
        label=f"Cel: {target:g} cm²/g",
    )
    axes[0].axhline(target + tolerance, linestyle=":", linewidth=1, label="Granice tolerancji")
    axes[0].axhline(target - tolerance, linestyle=":", linewidth=1)
    axes[0].set_ylabel("Blaine [cm²/g]")
    axes[0].set_title("Regulacja Blaine'a")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].step(times, rpm, where="post", label="Obroty separatora", linewidth=2)
    axes[1].set_xlabel("Czas symulacji [min]")
    axes[1].set_ylabel("Obroty [obr/min]")
    axes[1].set_title("Nastawa separatora")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    figure.tight_layout()

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)

    return output_path
