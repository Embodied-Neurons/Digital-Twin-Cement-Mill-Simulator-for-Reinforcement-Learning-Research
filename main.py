"""Runs the simulator from the console or a graphical window and saves the results."""
import argparse
from contextlib import closing
import math
import json
from pathlib import Path
import sys
from tempfile import mkdtemp


def ask(label, default, minimum, maximum=None):
    while True:
        raw = input(f"{label} [{default:g}]: ").strip()
        try:
            value = float(raw.replace(",", ".")) if raw else default
            if math.isfinite(value) and value >= minimum and (maximum is None or value <= maximum):
                return value
        except ValueError:
            pass
        print(f"Enter a finite number of at least {minimum:g}." if maximum is None
              else f"Enter a number from {minimum:g} to {maximum:g}.")


def run_steps(inputs, minutes, step_min):
    """Wykonuje kroki symulacji z ręczną zmianą nastaw."""
    from model.parameters import Inputs
    from model.simulation import MillSimulation
    simulation = MillSimulation()
    rows = [simulation.reset(inputs)]
    print(f"\nStep mode: {step_min:g} min per step, ending after {minutes:g} min.")
    print("Feed is specified in t/h. Settings apply to the next step.")
    while simulation.time_min < minutes and not simulation.terminated:
        current = simulation.inputs
        print(f"\nt = {simulation.time_min:g} min · feed {current.feed_tph:g} t/h"
              f" · separator {current.separator_rpm:g} rpm · resistance {current.hardness:g}"
              f" · gas flow {current.gas_flow_nm3_h:g} Nm3/h")
        try:
            command = input("Enter = next step, e = edit settings, q = quit: ").strip().lower()
            if command == 'q':
                break
            if command in ('e', 'z'):
                feed = ask('Feed [t/h]', current.feed_tph, 0, 200)
                rpm = ask('Separator speed [rpm]', current.separator_rpm, 500, 1800)
                hardness = ask('Grinding resistance', current.hardness, 0.5, 2)
                gas = ask('Mill outlet gas flow [Nm3/h]', current.gas_flow_nm3_h, 5000, 30000)
                rows[-1] = simulation.set_inputs(Inputs(feed, rpm, hardness, gas))
            elif command:
                print('Press Enter, e, or q.')
                continue
        except (EOFError, KeyboardInterrupt):
            print('\nStep mode ended.')
            break
        observation = simulation.step(min(step_min, minutes - simulation.time_min))
        rows.append(observation)
        print(f"  Product {observation['product_tph']:.2f} t/h"
              f" · return {observation['recycle_tph']:.2f} t/h"
              f" · Estimated Blaine from D32 {observation['blaine_cm2_g']:.0f} cm2/g"
              f" · power {observation['power_kw']:.0f} kW")
        print(f"  Charge filling: chamber 1 {observation['chamber1_fill_pct']:.1f}%"
              f" · chamber 2 {observation['chamber2_fill_pct']:.1f}%")
    return simulation.result(rows)


def run_gym_episode(inputs, minutes):
    """Uruchamia epizod Gymnasium przy stałych obrotach separatora."""
    import gymnasium as gym
    import numpy as np

    if not math.isfinite(minutes) or minutes < 1:
        raise ValueError("Episode duration must be finite and at least 1 minute.")
    steps = math.ceil(minutes)
    with closing(gym.make("rl.mill_env:CementMill-v0", initial_inputs=inputs,
                          step_minutes=minutes / steps, max_episode_steps=steps)) as env:
        env.reset()
        hold_rpm = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        for _ in range(steps):
            _, reward, terminated, truncated, info = env.step(hold_rpm)
            if terminated or truncated:
                break

    reason = "mill overfill" if terminated else "time limit"
    print(f"Gymnasium episode ended after {info['time_min']:g} min ({reason}).")
    print(f"  Separator: {info['separator_rpm']:g} rpm")
    print(f"  Product: {info['product_tph']:.2f} t/h")
    blaine = info['blaine_cm2_g']
    print(f"  Blaine: {blaine:.0f} cm2/g" if blaine is not None else "  Blaine: no product")
    print(f"  Final reward: {reward:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Cement mill simulator")
    parser.add_argument("--feed", type=float, help="Feed [t/h], default 50.")
    parser.add_argument("--rpm", type=float, help="Separator speed [rpm], default 669.9.")
    parser.add_argument("--hardness", type=float, default=1, help="Grinding resistance (0.5–2), default 1.")
    parser.add_argument("--gas-flow", type=float, help="Mill outlet gas flow [Nm³/h], default approximately 12616.")
    parser.add_argument("--minutes", type=float, default=120, help="Simulation duration [min], default 120.")
    parser.add_argument("--target-blaine", type=float, help="Blaine setpoint [cm2/g] for PPO visualization.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--view", action="store_true", help="Open the visualization window.")
    mode.add_argument("--gym", action="store_true", help="Run a Gymnasium episode at fixed separator speed.")
    mode.add_argument("--step", nargs='?', const=1.0, type=float, metavar='MIN',
                      help="Run console step mode with a step length in minutes. Default: 1.")
    args = parser.parse_args()
    if args.target_blaine is not None and not args.view:
        parser.error("--target-blaine requires --view and an adjustable-target PPO model.")
    if args.step is not None and (not math.isfinite(args.step) or args.step <= 0):
        parser.error('--step must be a positive, finite number of minutes.')
    from model.parameters import DEFAULT_INPUTS
    if args.feed is None:
        args.feed = DEFAULT_INPUTS.feed_tph
    if args.rpm is None:
        args.rpm = DEFAULT_INPUTS.separator_rpm
    if args.gas_flow is None:
        args.gas_flow = DEFAULT_INPUTS.gas_flow_nm3_h
    model = control = None
    if args.view:
        from ui.visualization import ask_parameters
        selection = ask_parameters(args.feed, args.rpm, args.hardness, args.minutes, args.gas_flow,
                                   enable_agent=True)
        if selection is None:
            return 0
        args.feed, args.rpm, args.hardness, args.minutes, args.gas_flow, model, hardness_scenario = selection
    elif len(sys.argv) == 1:
        print("Cement mill simulator. Press Enter to accept the default.\n")
        try:
            args.feed = ask("Feed [t/h]", args.feed, 0, 200)
            args.rpm = ask("Separator speed [rpm]", args.rpm, 500, 1800)
            args.hardness = ask("Grinding resistance (1 = reference)", 1, 0.5, 2)
            args.gas_flow = ask("Mill outlet gas flow [Nm3/h]", args.gas_flow, 5000, 30000)
            args.minutes = ask("Simulation time [min]", 120, 1)
        except (EOFError, KeyboardInterrupt):
            print("\nInterrupted.")
            return 1

    from model.parameters import Inputs, Scenario
    try:
        inputs = Inputs(args.feed, args.rpm, args.hardness, args.gas_flow)
        if args.gym:
            run_gym_episode(inputs, args.minutes)
            return 0

        scenario = Scenario(before=inputs, after=inputs, duration_min=args.minutes,
                            step_min=0, start_empty=True)
        if args.view:
            from ui.visualization import show_live
            if model is None:
                if args.target_blaine is not None:
                    raise ValueError("--target-blaine requires a PPO model.")
                result = show_live(inputs, minutes=args.minutes)
            else:
                from dataclasses import asdict
                from rl.agent_demo import AgentRun

                with closing(AgentRun(model, inputs, args.minutes, hardness_scenario,
                                      target_blaine=args.target_blaine)) as agent:
                    result = show_live(inputs, minutes=args.minutes, agent=agent)
                    control = {"model": str(agent.path), "hardness_scenario": agent.scenario,
                               "step_minutes": 1, "observations": "ideal",
                               "initial_inputs": asdict(inputs), **asdict(agent.config)}
        elif args.step is not None:
            result = run_steps(inputs, args.minutes, args.step)
        else:
            from model.simulation import simulate
            result = simulate(scenario)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    from ui.plots import save_plot

    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    metadata = result.metadata()
    if control is not None:
        from ui.plots import save_control_plot

        folder = output / "ppo_visualization"
        folder.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix=f"{model.stem}_", dir=folder))
        metadata["control"] = control
        save_control_plot({"PPO": result.series}, control["target_blaine"], control["tolerance"],
                          model.stem, output / "control.png")
    (output / "results.csv").write_text(result.csv_text(), encoding="utf-8-sig")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    save_plot(result, output / "plot.png")
    s = result.series
    print(f"\nAfter {s['time_min'][-1]:g} min:")
    if s['terminated'][-1]:
        print(f"  Overfill in chamber {s['jammed_chamber'][-1]}. "
              "The simulation ended at the filling limit.")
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
    print(f"\nPlot: {output / 'plot.png'}\nData:   {output / 'results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
