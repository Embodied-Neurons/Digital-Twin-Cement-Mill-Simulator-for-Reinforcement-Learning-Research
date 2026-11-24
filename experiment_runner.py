import math
from model import Inputs, MillSimulation
from controller import BlaineReferenceController
from scenarios import ExperimentConfig

def _make_inputs(feed_tph, separator_rpm, hardness):

    return Inputs(feed_tph=float(feed_tph),
        separator_rpm=float(separator_rpm),
        hardness=float(hardness),)


def _decorate_observation(observation, config, action):
    """Dodaje do próbki informacje potrzebne do analizy sterowania."""
    row = dict(observation)
    row["target_blaine"] = config.controller.target_blaine
    row["blaine_tolerance"] = config.controller.blaine_tolerance
    row["blaine_lower_limit"] = config.controller.target_blaine - config.controller.blaine_tolerance
    row["blaine_upper_limit"] = config.controller.target_blaine + config.controller.blaine_tolerance
    row["control_action"] = action
    return row


def run_reference_experiment(config=None, cement_id=4, parameters=None):
    """Wykonuje eksperyment i zwraca obiekt Result z model.py

    Można przekazać cement_id albo własne Parameters.
    """

    config = config or ExperimentConfig()

    if parameters is not None and cement_id is not None:
        raise ValueError("Przekaż cement_id=None, jeśli podajesz własne parameters.")

    if parameters is None:
        simulation = MillSimulation(cement_id=cement_id)
    else:
        simulation = MillSimulation(parameters=parameters)

    controller = BlaineReferenceController(config.controller)

    feed_tph = config.feed_tph
    hardness = config.hardness
    rpm = config.initial_rpm

    disturbance_index = 0
    while disturbance_index < len(config.disturbances):
        disturbance = config.disturbances[disturbance_index]
        if not math.isclose(disturbance.time_min, 0.0, abs_tol=1e-9):
            break
        feed_tph += disturbance.feed_delta_tph
        hardness += disturbance.hardness_delta
        disturbance_index += 1

    inputs = _make_inputs(feed_tph, rpm, hardness)
    observation = simulation.reset(inputs, start_empty=config.start_empty)

    rows = [
        _decorate_observation(observation, config, "initial")
    ]

    next_control_time = config.control_interval_min
    duration = config.duration_min
    epsilon = 1e-8

    while simulation.time_min < duration - epsilon:
        current_time = simulation.time_min

        next_disturbance_time = duration
        if disturbance_index < len(config.disturbances):
            next_disturbance_time = config.disturbances[disturbance_index].time_min

        event_time = min(next_control_time, next_disturbance_time, duration)

        dt = event_time - current_time

        if dt > epsilon:
            observation = simulation.step(dt, inputs)
        else:
            observation = simulation.observe()

        disturbance_happened = False
        while disturbance_index < len(config.disturbances):
            disturbance = config.disturbances[disturbance_index]
            if not math.isclose(
                disturbance.time_min,
                simulation.time_min,
                rel_tol=0.0,
                abs_tol=epsilon,
            ):
                break

            feed_tph += disturbance.feed_delta_tph
            hardness += disturbance.hardness_delta
            disturbance_index += 1
            disturbance_happened = True

        if disturbance_happened:

            inputs = _make_inputs(feed_tph, rpm, hardness)
            observation = simulation.set_inputs(inputs)

        control_due = math.isclose(simulation.time_min, next_control_time,
            rel_tol=0.0, abs_tol=epsilon)

        if control_due and simulation.time_min < duration - epsilon:
            measured_observation = dict(observation)

            new_rpm, action = controller.decide(measured_observation, rpm)

            rpm = new_rpm
            inputs = _make_inputs(feed_tph, rpm, hardness)

            simulation.set_inputs(inputs)

            row = _decorate_observation(measured_observation, config, action)
            row["separator_rpm"] = rpm
            rows.append(row)

            next_control_time += config.control_interval_min

        elif disturbance_happened:
            rows.append(_decorate_observation(observation, config, "disturbance"))

        elif simulation.time_min >= duration - epsilon:
            rows.append(_decorate_observation(observation, config, "end"))

        if dt <= epsilon and not disturbance_happened and not control_due:
            raise RuntimeError("Runner nie może przejść do następnego zdarzenia.")

    return simulation.result(rows)
