# from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def save_controller_plot(result, path, target_blaine, tolerance):
    series = result.series
    time_min = series["time_min"]
    blaine = series["blaine_cm2_g"]
    rpm = series["separator_rpm"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")

    axes[0].plot(time_min, blaine, label="Blaine", linewidth=1.8)
    axes[0].axhline(target_blaine, linestyle="--", label="Cel")
    axes[0].axhspan(target_blaine - tolerance, target_blaine + tolerance, alpha=0.15, label="Tolerancja")
    axes[0].set_ylabel("Blaine [cm²/g]")
    axes[0].set_title("Regulacja Blaine")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].step(time_min, rpm, where="post", label="Obroty separatora", linewidth=1.8)
    axes[1].set_xlabel("Czas symulacji [min]")
    axes[1].set_ylabel("RPM [obr/min]")
    axes[1].set_title("Zmiany obrotów separatora")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.suptitle("Sterownik odniesienia")
    fig.savefig(path, dpi=150)
    plt.close(fig)
