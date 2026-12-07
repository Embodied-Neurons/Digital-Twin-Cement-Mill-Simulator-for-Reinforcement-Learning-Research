import math
from dataclasses import dataclass
from scenarios import ControllerConfig


@dataclass(frozen=True)
class ControllerDecision:
    separator_rpm: float
    action: str
    measured_blaine: float
    error: float
    in_tolerance: bool


class BlaineReferenceController:
    """
    Sterownik zmieniający obroty separatora małymi krokami.

    Zakładamy, że zwiększenie RPM zwiększa Blaine.
    Jeśli zależność w modelu jest odwrotna, można zmienić rpm_direction na -1.
    """

    def __init__(
        self,
        target_blaine=3500.0,
        tolerance=50.0,
        rpm_step=10.0,
        min_rpm=500.0,
        max_rpm=1800.0,
        rpm_direction=1
    ):
        values = (
            target_blaine,
            tolerance,
            rpm_step,
            min_rpm,
            max_rpm
        )

        for value in values:
            if not math.isfinite(value):
                raise ValueError("Parametry sterownika muszą być skończone.")

        if tolerance < 0:
            raise ValueError("Tolerancja nie może być ujemna.")

        if rpm_step <= 0:
            raise ValueError("Krok zmiany RPM musi być dodatni.")

        if min_rpm >= max_rpm:
            raise ValueError("min_rpm musi być mniejsze niż max_rpm.")

        if rpm_direction not in (-1, 1):
            raise ValueError("rpm_direction musi wynosić -1 albo 1.")

        self.target_blaine = target_blaine
        self.tolerance = tolerance
        self.rpm_step = rpm_step
        self.min_rpm = min_rpm
        self.max_rpm = max_rpm
        self.rpm_direction = rpm_direction

    def update(self, blaine, current_rpm):
        """
        Analizuje aktualny Blaine i wyznacza nowe obroty separatora.

        Jeśli produkt nie jest dostępny, pozostawia RPM bez zmian.
        """

        if not math.isfinite(current_rpm):
            raise ValueError("Aktualne RPM musi być skończone.")

        current_rpm = min(
            max(current_rpm, self.min_rpm),
            self.max_rpm)

        if blaine is None or not math.isfinite(blaine):
            return ControllerDecision(
                separator_rpm=current_rpm,
                action="no_product",
                measured_blaine=math.nan,
                error=math.nan,
                in_tolerance=False
            )

        error = blaine - self.target_blaine

        lower_limit = self.target_blaine - self.tolerance
        upper_limit = self.target_blaine + self.tolerance

        if lower_limit <= blaine <= upper_limit:
            return ControllerDecision(
                separator_rpm=current_rpm,
                action="hold",
                measured_blaine=blaine,
                error=error,
                in_tolerance=True
            )

        if blaine < lower_limit:
            new_rpm = current_rpm + self.rpm_direction * self.rpm_step
            action = "increase_rpm" if new_rpm > current_rpm else "decrease_rpm"

        else:
            new_rpm = current_rpm - self.rpm_direction * self.rpm_step
            action = "increase_rpm" if new_rpm > current_rpm else "decrease_rpm"

        new_rpm = min(
            max(new_rpm, self.min_rpm),
            self.max_rpm)

        if new_rpm == current_rpm:
            action = "rpm_limit"

        return ControllerDecision(
            separator_rpm=new_rpm,
            action=action,
            measured_blaine=blaine,
            error=error,
            in_tolerance=False
        )