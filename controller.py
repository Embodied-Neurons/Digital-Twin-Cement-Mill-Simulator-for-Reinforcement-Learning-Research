import math

from scenarios import ControllerConfig


class BlaineReferenceController:
    """Sterownik krokowy.

    Sterownik nie zna symulatora i nie wykonuje symulacji.
    Dostaje pomiar oraz aktualne obroty, a zwraca nowe obroty i opis decyzji.

    Założenie kierunku regulacji dla obecnego modelu:
    zwiększenie RPM separatora powinno zwiększać Blaine produktu.
    Wynika to z zależności separacji zastosowanej w model.py.
    """

    def __init__(self, config=None):
        self.config = config or ControllerConfig()

    def decide(self, observation, current_rpm):
        """Zwraca (nowe_rpm, akcja).

        Jeśli Blaine nie jest dostępny (NaN/inf/brak klucza), obroty
        pozostają bez zmian.
        """

        blaine = observation.get("blaine_cm2_g")

        if blaine is None or not math.isfinite(float(blaine)):
            return float(current_rpm), "no_product"

        lower_limit = self.config.target_blaine - self.config.blaine_tolerance
        upper_limit = self.config.target_blaine + self.config.blaine_tolerance

        if blaine < lower_limit:
            new_rpm = current_rpm + self.config.rpm_step
            action = "increase"
            
        elif blaine > upper_limit:
            new_rpm = current_rpm - self.config.rpm_step
            action = "decrease"
        else:
            new_rpm = current_rpm
            action = "hold"

        new_rpm = max(self.config.min_rpm, min(self.config.max_rpm, new_rpm))

        if new_rpm == current_rpm and action in ("increase", "decrease"):
            action = "limit"

        return float(new_rpm), action
