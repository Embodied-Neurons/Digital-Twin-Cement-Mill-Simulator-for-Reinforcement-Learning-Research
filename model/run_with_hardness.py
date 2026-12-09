"""Runs simulations with variable and constant grinding resistance and saves a comparison."""

import math
import json
from pathlib import Path
from .hardness_controller import HardnessController
from .parameters import Inputs

def run_auto_steps(inputs, minutes, step_min, hardness_controller):
    """Wykonuje kroki symulacji z automatyczną zmianą oporu."""
    
    from .simulation import MillSimulation
    
    simulation = MillSimulation()
    rows = [simulation.reset(inputs)]
    print(f"\nStep mode: {step_min:g} min per step, ending after {minutes:g} min.")
    print("Feed is specified in t/h. Settings apply to the next step.")
    while simulation.time_min < minutes:
        current = simulation.inputs
        print(f"\nt = {simulation.time_min:g} min · feed {current.feed_tph:g} t/h"
              f" · separator {current.separator_rpm:g} rpm · resistance {current.hardness:g}")
        try:
            feed = inputs.feed_tph
            rpm = inputs.separator_rpm
            hardness = hardness_controller.get_hardness(simulation.time_min)
            rows[-1] = simulation.set_inputs(Inputs(feed, rpm, hardness))
        except (EOFError, KeyboardInterrupt):
            print('\nStep mode ended.')
            break
        observation = simulation.step(min(step_min, minutes - simulation.time_min))
        rows.append(observation)
        print(f"  Product {observation['product_tph']:.2f} t/h"
              f" · return {observation['recycle_tph']:.2f} t/h"
              f" · Estimated Blaine from D32 {observation['blaine_cm2_g']:.0f} cm2/g"
              f" · power {observation['power_kw']:.0f} kW")
    return simulation.result(rows)

def summary(result, output, title=""):
    from ui.plots import save_plot

    print("\nSimulation summary: " + title.replace("_", " ").capitalize())
    title = title+"_"
    (output / (title + "results.csv")).write_text(result.csv_text(), encoding="utf-8-sig")
    (output / (title + "metadata.json")).write_text(json.dumps(result.metadata(), indent=2, ensure_ascii=False), encoding="utf-8")
    save_plot(result, output / (title + "plot.png"))

    s = result.series
    print(f"\nAfter {s['time_min'][-1]:g} min:")
    print(f"  Product: {s['product_tph'][-1]:.2f} t/h")
    blaine = s['blaine_cm2_g'][-1]
    print(f"  Estimated Blaine from D32: {blaine:.0f} cm2/g" if math.isfinite(blaine)
            else "  Blaine: no product")
    residue = s['residue45_pct'][-1]
    print(f"  45 µm sieve residue: {residue:.2f}%" if math.isfinite(residue)
            else "  Sieve residue: no product")
    print(f"  Power: {s['power_kw'][-1]:.0f} kW")
    print(f"  Total production: {s['product_total_t'][-1]:.2f} t")
    print(f"  Energy used: {s['energy_kwh'][-1]:.2f} kWh")
    print(f"\nPlot: {output / (title + 'plot.png')}\nData:   {output / (title + 'results.csv')}")

def main():

    from ui.plots import save_hardness_comparison_plots
    from main import ask
    
    print("Cement mill simulator. Press Enter to accept the default.\n")
    try:
        args_feed = ask("Feed [t/h]", 50, 0, 200)
        args_rpm = ask("Separator speed [rpm]", 700, 500, 1800)
        args_hardness = ask("Grinding resistance (1 = reference)", 1, 0.5, 2)
        args_minutes = ask("Simulation time [min]", 120, 1)
        args_interval = ask("Step length [min]", 1.0, 0.02, 10.0)
    except (EOFError, KeyboardInterrupt):
        print("\nInterrupted.")
        return 1
    try:
        inputs = Inputs(args_feed, args_rpm, args_hardness)
        hardness_controller = HardnessController(initial_hardness=inputs.hardness)
        result_custom_hardness = run_auto_steps(inputs, args_minutes, args_interval, hardness_controller)
        inputs = Inputs(args_feed, args_rpm, args_hardness)
        hardness_controller = HardnessController(initial_hardness=inputs.hardness, hardness_data_path=None)
        result_constant_hardness = run_auto_steps(inputs, args_minutes, args_interval, hardness_controller)
    except (ValueError, RuntimeError) as error:
        print(f"\nError: {error}")
        return 1

    output = Path(__file__).resolve().parents[1] / "results_comparison"
    output.mkdir(exist_ok=True)
    summary(result_custom_hardness, output, title="variable_resistance")
    summary(result_constant_hardness, output, title="constant_resistance")
    save_hardness_comparison_plots(result_custom_hardness, result_constant_hardness, path = output / "resistance_comparison.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
