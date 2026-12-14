from dataclasses import dataclass, asdict
import math


CEMENT_ID = 6
CEMENT_NAME = "CEM I 52,5R-NA"
MODEL_STATUS = "cement 6 · historical comparison at 46–59 t/h · overload extrapolated"
MIN_SEPARATOR_RPM = 500
MAX_SEPARATOR_RPM = 1800
MIN_HARDNESS = 0.5
MAX_HARDNESS = 2.0

@dataclass(frozen=True)
class Inputs:
    feed_tph: float = 80.0
    separator_rpm: float = 1000.0
    hardness: float = 1.0
    gas_flow_nm3_h: float = 12616.05

    def __post_init__(self):
        for name, low, high in (("feed_tph", 0, 200),
                                ("separator_rpm", MIN_SEPARATOR_RPM, MAX_SEPARATOR_RPM),
                                ("hardness", MIN_HARDNESS, MAX_HARDNESS),
                                ("gas_flow_nm3_h", 5000, 30000)):
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name}: expected a value between {low} to {high}.")


@dataclass(frozen=True)
class Scenario:
    before: Inputs = Inputs()
    after: Inputs = Inputs(feed_tph=100.0)
    duration_min: float = 240.0
    step_min: float = 60.0
    start_empty: bool = False

    def __post_init__(self):
        if not math.isfinite(self.duration_min) or self.duration_min < 1:
            raise ValueError("Simulation duration must be finite and at least 1 minute.")
        if not math.isfinite(self.step_min) or not 0 <= self.step_min <= self.duration_min:
            raise ValueError("The input change must occur within the simulation duration.")


@dataclass(frozen=True)
class Parameters:
    classes: int = 14
    top_size_um: float = 25000.0
    diaphragm_um: float = 6250.0
    residence1_min: float = 0.84
    residence2_min: float = 7.67
    backmixing_ratio: float = 1.02
    breakage1_per_h: float = 24.00
    breakage2_per_h: float = 5.55
    mu1_um: float = 8000.0
    mu2_um: float = 1200.0
    alpha: float = 0.6
    breakage_lambda: float = 2.0
    phi: float = 0.87
    gamma: float = 0.59
    beta: float = 3.0
    mill_diameter_m: float = 4.5
    mill_length_m: float = 16.0
    material_density_t_m3: float = 3.0549
    ball_density_t_m3: float = 7.85
    ball_void_fraction: float = 0.4
    powder_void_fraction: float = 0.4
    max_charge_filling: float = 1 / 3
    ball_fill1: float = 0.284
    ball_fill2: float = 0.18
    reference_ball_fill: float = 0.3
    reference_void_filling: float = 1.0
    ball_diameter1_mm: float = 100.0
    ball_diameter2_mm: float = 25.0
    reference_ball_diameter1_mm: float = 80.0
    reference_ball_diameter2_mm: float = 25.0
    ball_size_exponent: float = 1.0
    load_sensitivity: float = 0.72
    cut_size_um: float = 110.42
    sharpness: float = 15.14
    bypass: float = 0.13
    feed_scale_um: float = 14000.0
    mill_lift_kw_per_t_m: float = 6.35
    separator_gas_power_kw: float = 32.98
    separator_material_power_kw: float = 115.65
    separator_reference_feed_tph: float = 200.0
    power_scale: float = 1.0
    gas_reference_nm3_h: float = 12616.05
    max_ventilation_correction: float = 0.15

    @classmethod
    def demonstration(cls):
        """Tworzy zestaw parametrów demonstracyjnych."""
        return cls(breakage1_per_h=35.0, breakage2_per_h=50.0,
                   cut_size_um=45.0, mill_lift_kw_per_t_m=2.50,
                   separator_gas_power_kw=20., separator_material_power_kw=80., power_scale=1.0)

    def __post_init__(self):
        if not isinstance(self.classes, int) or not 4 <= self.classes <= 40:
            raise ValueError("The number of size classes must be an integer between 4 and 40.")
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid parameter: {name}.")
            if name not in ("bypass", "phi", "mill_lift_kw_per_t_m", "separator_gas_power_kw",
                            "separator_material_power_kw", "backmixing_ratio",
                            "reference_void_filling", "load_sensitivity", "max_ventilation_correction") and value == 0:
                raise ValueError(f"Parameter {name} must be positive.")
        if self.max_ventilation_correction >= 1:
            raise ValueError("max_ventilation_correction must be in [0, 1).")
        if not 0 <= self.phi <= 1 or not 0 <= self.bypass < 1:
            raise ValueError("phi must be in [0, 1] and bypass must be in [0, 1).")
        for name in ('ball_fill1', 'ball_fill2', 'reference_ball_fill', 'ball_void_fraction',
                     'powder_void_fraction', 'max_charge_filling'):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f'{name} must be in (0, 1).')
        if self.max_charge_filling <= max(self.ball_fill1, self.ball_fill2):
            raise ValueError('The filling limit must exceed the ball filling fraction.')
        if self.diaphragm_um < self.top_size_um / 2 ** (self.classes - 1):
            raise ValueError("The diaphragm must pass at least the finest size class.")


DEFAULT_INPUTS = Inputs(50, 669.9, 1)
