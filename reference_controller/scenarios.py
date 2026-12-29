"""Konfiguracja eksperymentu ze sterownikiem odniesienia."""

from dataclasses import dataclass, field
import math

from model.parameters import Inputs


@dataclass(frozen=True)
class ControllerConfig:
    target_blaine: float = 3500.0
    tolerance: float = 50.0
    rpm_step: float = 10.0
    min_rpm: float = 500.0
    max_rpm: float = 1800.0
    rpm_direction: int = 1

    def __post_init__(self):
        values = (self.target_blaine, self.tolerance, self.rpm_step,
                  self.min_rpm, self.max_rpm)
        for value in values:
            if not math.isfinite(value):
                raise ValueError("Parametry sterownika muszą być skończone.")
        if self.tolerance < 0:
            raise ValueError("Tolerancja nie może być ujemna.")
        if self.rpm_step <= 0:
            raise ValueError("Krok RPM musi być dodatni.")
        if self.min_rpm >= self.max_rpm:
            raise ValueError("min_rpm musi być mniejsze niż max_rpm.")
        if self.rpm_direction not in (-1, 1):
            raise ValueError("rpm_direction musi wynosić -1 albo 1.")


@dataclass(frozen=True)
class ExperimentConfig:
    inputs: Inputs = field(default_factory=lambda: Inputs(50.0, 669.9, 1.0))
    duration_min: float = 240.0
    start_empty: bool = True
    cement_id: int = 6
    controller: ControllerConfig = field(default_factory=ControllerConfig)

    def __post_init__(self):
        if not math.isfinite(self.duration_min) or self.duration_min < 1:
            raise ValueError("Czas symulacji musi wynosić co najmniej 1 minutę.")
        if not isinstance(self.inputs, Inputs):
            raise ValueError("inputs musi być obiektem Inputs z model.py.")
        if not isinstance(self.controller, ControllerConfig):
            raise ValueError("controller musi być obiektem ControllerConfig.")
        if not isinstance(self.cement_id, int):
            raise ValueError("cement_id musi być liczbą całkowitą.")
