import math
from model import Inputs, MillSimulation
from controller import BlaineReferenceController
from scenarios import ExperimentConfig

def _apply_controller(simulation, observation, controller, base_inputs):
    measured_blaine = observation["blaine_cm2_g"]
    current_rpm = simulation.inputs.separator_rpm

    decision = controller.update(blaine=measured_blaine,current_rpm=current_rpm)

    new_inputs = Inputs(
        feed_tph=base_inputs.feed_tph,
        separator_rpm=decision.separator_rpm,
        hardness=base_inputs.hardness)

    if new_inputs.separator_rpm != simulation.inputs.separator_rpm:
        simulation.set_inputs(new_inputs)

    # Blaine pozostaje pomiarem sprzed zmiany nastaw.
    # RPM w wierszu oznacza nastawę obowiązującą od tej chwili dalej.
    row = dict(observation)
    row["separator_rpm"] = decision.separator_rpm
    row["controller_measured_blaine_cm2_g"] = measured_blaine
    row["controller_target_blaine_cm2_g"] = controller.target_blaine
    row["controller_lower_limit"] = controller.target_blaine - controller.tolerance
    row["controller_upper_limit"] = controller.target_blaine + controller.tolerance
    row["controller_error_cm2_g"] = decision.error
    row["controller_action"] = decision.action

    return row


def run_reference_experiment(config=None, parameters=None):
    """Uruchamia symulację; decyzja sterownika zapada co jedną minutę."""
    config = config or ExperimentConfig()

    simulation = MillSimulation(parameters=parameters, cement_id=None if parameters is not None else config.cement_id)

    controller_config = config.controller
    controller = BlaineReferenceController(
        target_blaine=controller_config.target_blaine,
        tolerance=controller_config.tolerance,
        rpm_step=controller_config.rpm_step,
        min_rpm=controller_config.min_rpm,
        max_rpm=controller_config.max_rpm,
        rpm_direction=controller_config.rpm_direction
    )

    observation = simulation.reset(config.inputs, start_empty=config.start_empty)
    rows = []
    rows.append(_apply_controller(simulation, observation, controller, config.inputs))

    while simulation.time_min < config.duration_min:
        remaining_min = config.duration_min - simulation.time_min
        step_min = min(1.0, remaining_min)
        observation = simulation.step(step_min)
        rows.append(_apply_controller(simulation, observation, controller, config.inputs))
    return simulation.result(rows)


def calculate_controller_metrics(result, target_blaine, tolerance):
    """Oblicza błędy Blaine i udział czasu w tolerancji."""
    series = result.series
    times = series["time_min"]
    blaine_values = series["controller_measured_blaine_cm2_g"]

    errors = []
    for value in blaine_values:
        if math.isfinite(value):
            errors.append(value - target_blaine)

    if errors:
        mae = sum(abs(error) for error in errors) / len(errors)
        rmse = math.sqrt(sum(error ** 2 for error in errors) / len(errors))
        mean_error = sum(errors) / len(errors)
    else:
        mae = None
        rmse = None
        mean_error = None

    time_in_tolerance = 0.0
    valid_time = 0.0

    for index in range(len(times) - 1):
        duration = times[index + 1] - times[index]
        blaine = blaine_values[index]
        if not math.isfinite(blaine):
            continue
        valid_time += duration
        if abs(blaine - target_blaine) <= tolerance:
            time_in_tolerance += duration

    if valid_time > 0:
        time_in_tolerance_pct = 100.0 * time_in_tolerance / valid_time
    else:
        time_in_tolerance_pct = None

    # Aktualny model z model.py nie zawiera mechanizmu wykrywania zamielenia.
    jam_count = None

    return {
        "target_blaine_cm2_g": target_blaine,
        "tolerance_cm2_g": tolerance,
        "mae_cm2_g": mae,
        "rmse_cm2_g": rmse,
        "mean_error_cm2_g": mean_error,
        "time_in_tolerance_min": time_in_tolerance,
        "valid_measurement_time_min": valid_time,
        "time_in_tolerance_pct": time_in_tolerance_pct,
        "valid_measurements": len(errors),
        "jam_count": jam_count,
        "jam_count_available": False,
        "jam_count_note": "Model nie zawiera mechanizmu symulacji ani rejestracji zamielenia."
    }