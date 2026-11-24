from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class Disturbance:
    time_min: float
    feed_delta_tph: float = 0.0
    hardness_delta: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.time_min) or self.time_min < 0:
            raise ValueError("Czas zakłócenia musi być nieujemną skończoną liczbą" )
        if not math.isfinite(self.feed_delta_tph):
            raise ValueError("Zmiana nadawy musi być skończoną liczbą")
        
        if not math.isfinite(self.hardness_delta):
            raise ValueError("Zmiana oporu musi być skończoną liczbą")


@dataclass(frozen=True)
class ControllerConfig:
    """Parametry regulatora Blaina."""

    target_blaine: float= 3500.0
    blaine_tolerance: float= 50.0
    rpm_step: float = 10.0
    min_rpm: float = 500.0
    max_rpm: float = 1800.0

    def __post_init__(self):
        if not math.isfinite(self.target_blaine) or self.target_blaine <= 0:
            raise ValueError("Docelowy Blaine musi być dodatni")
        if not math.isfinite(self.blaine_tolerance) or self.blaine_tolerance < 0:
            raise ValueError("Tolerancja Blaina nie może być ujemna")
        if not math.isfinite(self.rpm_step) or self.rpm_step <= 0:
            raise ValueError("Krok zmiany obrotów musi być dodatni")
        if not math.isfinite(self.min_rpm) or not math.isfinite(self.max_rpm):
            raise ValueError("Granice obrotów muszą być skończone")
        if self.min_rpm >= self.max_rpm:
            raise ValueError("Minimalne obroty muszą być mniejsze od maksymalnych")


@dataclass(frozen=True)
class ExperimentConfig:
    """Konfiguracja pojedynczego eksperymentu sterowania """

    duration_min: float = 240.0
    feed_tph: float = 80.0
    initial_rpm: float = 1000.0
    hardness: float = 1.0
    control_interval_min: float = 1.0
    start_empty: bool = True

    controller: ControllerConfig = field(default_factory=ControllerConfig)
    disturbances: tuple = ()

    def __post_init__(self):
        if not math.isfinite(self.duration_min) or not 1 <= self.duration_min <= 1440:
            raise ValueError("Czas eksperymentu musi należeć do zakresu 1–1440 min")
        if not math.isfinite(self.feed_tph) or not 0 <= self.feed_tph <= 200:
            raise ValueError("Nadawa musi należeć do zakresu 0–200 t/h")
        if not math.isfinite(self.initial_rpm):
            raise ValueError("Początkowe obroty muszą być skończone")
        if not self.controller.min_rpm <= self.initial_rpm <= self.controller.max_rpm:
            raise ValueError("Początkowe obroty są poza zakresem sterownika")
        if not math.isfinite(self.hardness) or not 0.5 <= self.hardness <= 2.0:
            raise ValueError("Opór rozdrabniania musi należeć do zakresu 0.5 – 2.0")
        if (not math.isfinite(self.control_interval_min)
                or self.control_interval_min <= 0):
            raise ValueError("Interwał sterowania musi być dodatni")

        previous_time = -1.0
        for disturbance in self.disturbances:
            if not isinstance(disturbance, Disturbance):
                raise ValueError("Każde zakłócenie musi być obiektem Disturbance")
            if disturbance.time_min < previous_time:
                raise ValueError("Zakłócenia muszą być posortowane rosnąco po czasie")
            if disturbance.time_min > self.duration_min:
                raise ValueError("Zakłócenie nie może wypadać po końcu eksperymentu")
            previous_time = disturbance.time_min
