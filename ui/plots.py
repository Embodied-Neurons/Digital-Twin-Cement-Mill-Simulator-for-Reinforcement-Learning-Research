"""Saves simulation plots as PNG files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_plot(result, path):
    s = result.series
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    panels = [
        ("Flow rates", "t/h", [("feed_tph", "Feed"), ("product_tph", "Product"), ("recycle_tph", "Return")]),
        ("Chamber inventories", "t", [("chamber1_t", "Chamber 1"), ("chamber2_t", "Chamber 2")]),
        ("Estimated Blaine from D32", "cm²/g", [("blaine_cm2_g", "Blaine")]),
        ("Power draw", "kW", [("power_kw", "Mill and separator")]),
    ]
    for ax, (title, unit, columns) in zip(axes.flat, panels):
        for key, label in columns:
            ax.plot(s["time_min"], s[key], label=label)
        if s['terminated'][-1]:
            ax.axvline(s['time_min'][-1], color="#b52828", ls=":", label="Mill overfill")
        ax.set(title=title, xlabel="Time [min]", ylabel=unit)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Final settings: nadawa {s['feed_tph'][-1]:g} t/h"
                 f" · separator {s['separator_rpm'][-1]:g} rpm"
                 f" · resistance {s['hardness'][-1]:g} · gas flow {s['gas_flow_nm3_h'][-1]:.0f} Nm³/h")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_control_plot(trajectories, target_blaine, tolerance, title, path):
    fig, (quality, speed) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                        layout="constrained")
    quality.axhspan(target_blaine - tolerance, target_blaine + tolerance,
                    color="#dceee6", label="Tolerance band")
    quality.axhline(target_blaine, color="#637b70", linestyle="--", label="Setpoint")
    for label, trajectory in trajectories.items():
        line, = quality.plot(trajectory["time_min"], trajectory["blaine_cm2_g"], label=label)
        speed.step(trajectory["time_min"], trajectory["separator_rpm"], where="pre",
                   color=line.get_color(), label=label)
    quality.set(ylabel="Blaine [cm²/g]", title=title.capitalize())
    speed.set(xlabel="Simulation time [min]", ylabel="Separator speed [rpm]")
    for axis in (quality, speed):
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)

def save_hardness_comparison_plots(result_custom_hardness, result_constant_hardness, path):
    s_custom = result_custom_hardness.series
    s_constant = result_constant_hardness.series
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    panels = [
            ("Grinding resistance", "—", "hardness"),
            ("Production", "t/h", "product_tph"),
            ("Estimated Blaine from D32", "cm²/g", "blaine_cm2_g"),
            ("Power draw", "kW", "power_kw"),
        ]
    for ax, (title, unit, columns) in zip(axes.flat, panels):
        ax.plot(s_custom["time_min"], s_custom[columns], label="variable resistance")
        ax.plot(s_constant["time_min"], s_constant[columns], label="constant resistance")
        ax.set(title=title, xlabel="Time [min]", ylabel=unit)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Simulation with variable and constant grinding resistance")
    fig.savefig(path, dpi=140)
    plt.close(fig)
