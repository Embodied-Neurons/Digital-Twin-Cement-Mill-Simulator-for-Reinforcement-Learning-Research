import argparse
from dataclasses import asdict
import json
from pathlib import Path

from scenarios import ControllerConfig, ExperimentConfig, Disturbance
from experiment_runner import run_reference_experiment
from controller_plots import save_controller_plot


def parse_args():
    parser = argparse.ArgumentParser(description="Sterownik odniesienia utrzymujący zadany Blaine")

    parser.add_argument("--cement", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=240.0)
    parser.add_argument("--feed", type=float, default=80.0)
    parser.add_argument("--rpm", type=float, default=1000.0)
    parser.add_argument("--hardness", type=float, default=1.0)

    parser.add_argument("--target", type=float, default=3500.0)
    parser.add_argument("--tolerance", type=float, default=50.0)
    parser.add_argument("--rpm-step", type=float, default=10.0)
    parser.add_argument("--control-interval", type=float, default=1.0)

    parser.add_argument(
        "--steady-start",
        action="store_true",
        help="Rozpocznij od stanu ustalonego zamiast od pustego młyna.",
    )

    parser.add_argument(
        "--disturbance-time",
        type=float,
        default=None,
        help="Minuta jednorazowego zakłócenia nadawy i/lub oporu.",
    )
    parser.add_argument("--feed-disturbance", type=float, default=0.0)
    parser.add_argument("--hardness-disturbance", type=float, default=0.0)

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/reference_controller"),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    disturbances = ()
    if args.disturbance_time is not None:
        disturbances = (
            Disturbance(
                time_min=args.disturbance_time,
                feed_delta_tph=args.feed_disturbance,
                hardness_delta=args.hardness_disturbance,
            ),
        )

    controller_config = ControllerConfig(
        target_blaine=args.target,
        blaine_tolerance=args.tolerance,
        rpm_step=args.rpm_step,
    )

    experiment_config = ExperimentConfig(
        duration_min=args.minutes,
        feed_tph=args.feed,
        initial_rpm=args.rpm,
        hardness=args.hardness,
        control_interval_min=args.control_interval,
        start_empty=not args.steady_start,
        controller=controller_config,
        disturbances=disturbances,
    )

    result = run_reference_experiment(
        config=experiment_config,
        cement_id=args.cement,
    )

    args.output.mkdir(parents=True, exist_ok=True)

    csv_path = args.output / "wyniki.csv"
    csv_path.write_text(result.csv_text(), encoding="utf-8")

    metadata = {
        "experiment_config": asdict(experiment_config),
        "model_metadata": result.metadata(),
    }

    metadata_path = args.output / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    plot_path = save_controller_plot(
        result,
        experiment_config,
        args.output / "blaine_i_obroty.png",
    )

    final_blaine = result.series["blaine_cm2_g"][-1]
    final_rpm = result.series["separator_rpm"][-1]

    print("Eksperyment zakończony.")
    print(f"Czas: {result.series['time_min'][-1]:.2f} min")
    if final_blaine == final_blaine:
        print(f"Końcowy Blaine: {final_blaine:.2f} cm²/g")
    else:
        print("Końcowy Blaine: brak produktu")
    print(f"Końcowe obroty: {final_rpm:.2f} obr/min")
    print(f"Wyniki CSV: {csv_path}")
    print(f"Metadane: {metadata_path}")
    print(f"Wykres: {plot_path}")


if __name__ == "__main__":
    main()
