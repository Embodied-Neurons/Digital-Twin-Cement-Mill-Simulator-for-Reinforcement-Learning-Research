"""Uruchamia eksperyment ze sterownikiem odniesienia."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from model.parameters import Inputs
from .scenarios import ControllerConfig, ExperimentConfig
from .experiment_runner import run_reference_experiment, calculate_controller_metrics
from .controller_plots import save_controller_plot


def main():
    parser = argparse.ArgumentParser(
        description="Eksperyment ze sterownikiem odniesienia Blaine"
    )
    parser.add_argument("--minutes", type=float, default=240.0)
    parser.add_argument("--feed", type=float, default=50.0)
    parser.add_argument("--rpm", type=float, default=669.9)
    parser.add_argument("--hardness", type=float, default=1.0)
    parser.add_argument("--cement", type=int, default=6)
    parser.add_argument("--target", type=float, default=3500.0)
    parser.add_argument("--tolerance", type=float, default=50.0)
    parser.add_argument("--rpm-step", type=float, default=10.0)
    parser.add_argument("--rpm-direction", type=int, choices=[-1, 1], default=1)
    parser.add_argument("--start-with-material", action="store_true")

    args = parser.parse_args()

    try:
        inputs = Inputs(
            feed_tph=args.feed,
            separator_rpm=args.rpm,
            hardness=args.hardness
        )
        controller_config = ControllerConfig(
            target_blaine=args.target,
            tolerance=args.tolerance,
            rpm_step=args.rpm_step,
            rpm_direction=args.rpm_direction
        )
        config = ExperimentConfig(
            inputs=inputs,
            duration_min=args.minutes,
            start_empty=not args.start_with_material,
            cement_id=args.cement,
            controller=controller_config
        )

        print("Uruchamianie eksperymentu...")
        print(f"Profil cementu: {args.cement}")
        print(f"Cel Blaine: {args.target:g} cm2/g")
        print(f"Tolerancja: +/- {args.tolerance:g} cm2/g")
        print(f"Krok RPM: {args.rpm_step:g}")
        print(f"Czas: {args.minutes:g} min")

        result = run_reference_experiment(config)
        metrics = calculate_controller_metrics(
            result,
            target_blaine=controller_config.target_blaine,
            tolerance=controller_config.tolerance
        )

        output_dir = Path(__file__).resolve().parent / "results" / "reference_controller"
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "wyniki.csv"
        csv_path.write_text(result.csv_text(), encoding="utf-8-sig")

        metadata = result.metadata()
        metadata["experiment_config"] = asdict(config)
        metadata["controller_metrics"] = metrics

        metadata_path = output_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8"
        )

        plot_path = output_dir / "blaine_i_obroty.png"
        save_controller_plot(
            result,
            plot_path,
            target_blaine=controller_config.target_blaine,
            tolerance=controller_config.tolerance
        )

        series = result.series
        print("\nEksperyment zakończony.")
        print(f"Czas końcowy: {series['time_min'][-1]:g} min")
        print(f"Końcowy Blaine: {series['blaine_cm2_g'][-1]:.2f}")
        print(f"Końcowe RPM: {series['separator_rpm'][-1]:.2f}")
        print("\nWskaźniki regulacji:")
        print(f"MAE: {metrics['mae_cm2_g']}")
        print(f"RMSE: {metrics['rmse_cm2_g']}")
        print(f"Czas w tolerancji: {metrics['time_in_tolerance_min']:.2f} min")
        print(f"Udział czasu w tolerancji: {metrics['time_in_tolerance_pct']}")
        print("Liczba zamieleń: niedostępna (model nie symuluje zamieleń)")
        print("\nZapisane pliki:")
        print(csv_path)
        print(metadata_path)
        print(plot_path)

    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
