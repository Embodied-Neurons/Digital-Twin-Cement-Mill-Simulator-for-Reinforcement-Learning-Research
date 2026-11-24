"""Uproszczony model obiegu cementu. Jednostki: t, h, µm, kW.

Inspiracja: Huusom et al. (2005), DOI 10.3182/20050703-6-CZ-1902.00059.
Opis uproszczeń znajduje się w README.md.
"""
from dataclasses import dataclass, asdict
import csv
import io
import math

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Inputs:
    feed_tph: float = 80.0
    separator_rpm: float = 1000.0
    hardness: float = 1.0

    def __post_init__(self):
        for name, low, high in (("feed_tph", 0, 200),
                                ("separator_rpm", 500, 1800),
                                ("hardness", 0.5, 2.0)):
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name}: wymagana wartość od {low} do {high}.")


@dataclass(frozen=True)
class Scenario:
    before: Inputs = Inputs()
    after: Inputs = Inputs(feed_tph=100.0)
    duration_min: float = 240.0
    step_min: float = 60.0
    start_empty: bool = False

    def __post_init__(self):
        if not math.isfinite(self.duration_min) or not 1 <= self.duration_min <= 1440:
            raise ValueError("Czas symulacji musi należeć do zakresu 1–1440 min.")
        if not math.isfinite(self.step_min) or not 0 <= self.step_min <= self.duration_min:
            raise ValueError("Moment zmiany musi mieścić się w czasie symulacji.")


@dataclass(frozen=True)
class Parameters:
    # Bazowy profil cementu 4; inne typy wybiera cement_id (profiles.py).
    # 5 CSTR z publikacji: 2 obszary w komorze 1 i 3 w komorze 2.
    classes: int = 14
    top_size_um: float = 25000.0
    diaphragm_um: float = 6250.0
    mixing_per_h: float = 180.0  # k1 z (9a); robocze założenie.
    availability_time_h: float = 1/3600  # 1 s; regularizacja rozruchu pustego CSTR.
    # (9b,c), robocza interpretacja źródłowych W[kg], q[kg/s] -> t, h.
    transport1_per_h: float = 0.0171 * 3600
    transport2_per_h: float = 0.00705 * 3600
    transport1_offset_tph: float = 0.0981 * 3.6
    transport2_offset_tph: float = 0.0717 * 3.6
    breakage1_per_h: float = 31.73091252766245
    breakage2_per_h: float = 45.32987503951778
    mu1_um: float = 8000.0
    mu2_um: float = 1200.0
    alpha: float = 0.6
    breakage_lambda: float = 2.0
    phi: float = 0.35
    gamma: float = 0.6
    beta: float = 3.0
    mill_diameter_m: float = 4.6  # UMS 46 x 14.0 z publikacji; geometria odniesienia.
    mill_length_m: float = 14.0
    material_density_t_m3: float = 3.1  # Poniższe wartości są założeniami.
    ball_void_fraction: float = 0.4
    ball_fill1: float = 0.3
    ball_fill2: float = 0.3
    reference_ball_fill: float = 0.3
    reference_void_filling: float = 0.6
    ball_diameter1_mm: float = 80.0
    ball_diameter2_mm: float = 25.0
    reference_ball_diameter1_mm: float = 80.0
    reference_ball_diameter2_mm: float = 25.0
    ball_size_exponent: float = 1.0  # N0 z (4b).
    load_sensitivity: float = 1.0  # c z (4c).
    cut_size_um: float = 99.20483003497309
    sharpness: float = 3.0
    bypass: float = 0.08
    feed_scale_um: float = 4000.0
    # Empiryczne przeliczenie sumy(udział masy / średnica [µm]) na cm²/g.
    # Współczynnik profilu 4; dopasowanie offline opisane w README.
    blaine_scale: float = 23246.05555767325
    idle_power_kw: float = 2653.762288141352
    load_power_kw: float = 453.42110023069813
    separator_power_kw: float = 223.74079930202274
    separator_idle_power_kw: float = 10.471630935880448
    power_scale: float = 1.0

    @classmethod
    def demonstration(cls):
        """Niedopasowany przykład na strukturze 5 CSTR; stara wersja jest w archiwum."""
        return cls(breakage1_per_h=35.0, breakage2_per_h=50.0,
                   cut_size_um=45.0, idle_power_kw=1000., load_power_kw=1200.,
                   separator_power_kw=80., separator_idle_power_kw=0., power_scale=1.0,
                   blaine_scale=60000 / 3.1)

    def __post_init__(self):
        if not isinstance(self.classes, int) or not 4 <= self.classes <= 40:
            raise ValueError("Liczba klas musi być całkowita, od 4 do 40.")
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Niepoprawny parametr: {name}.")
            if name not in ("bypass", "phi", "idle_power_kw", "load_power_kw",
                            "separator_power_kw", "separator_idle_power_kw", "mixing_per_h",
                            "transport1_offset_tph", "transport2_offset_tph",
                            "reference_void_filling", "load_sensitivity") and value == 0:
                raise ValueError(f"Parametr {name} musi być dodatni.")
        if not 0 <= self.phi <= 1 or not 0 <= self.bypass < 1:
            raise ValueError("phi musi być w [0, 1], bypass w [0, 1).")
        for name in ('ball_fill1', 'ball_fill2', 'reference_ball_fill', 'ball_void_fraction'):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f'{name} musi należeć do (0, 1).')
        if self.diaphragm_um < self.top_size_um / 2 ** (self.classes - 1):
            raise ValueError("Przepona musi przepuszczać co najmniej najmniejszą klasę.")


class CementMill:
    reactors = 5

    def __init__(self, parameters: Parameters | None = None):
        self.p = parameters or Parameters()
        p = self.p
        self.sizes = p.top_size_um / 2.0 ** np.arange(p.classes)
        self.lower = np.r_[self.sizes[1:], 0.0]
        self.screen = (self.sizes <= p.diaphragm_um).astype(float)
        # Rozkład nadawy Rosina–Rammlera obcięty przy maksymalnym rozmiarze.
        cdf = lambda x: -np.expm1(-(x / p.feed_scale_um) ** 1.1)
        self.feed_fractions = (cdf(self.sizes) - cdf(self.lower)) / cdf(self.sizes[0])
        self.breakage_distribution = self._fragment_distribution()
        self.k1 = self._rate_matrix(p.breakage1_per_h, p.mu1_um,
                                   p.ball_diameter1_mm, p.reference_ball_diameter1_mm)
        self.k2 = self._rate_matrix(p.breakage2_per_h, p.mu2_um,
                                   p.ball_diameter2_mm, p.reference_ball_diameter2_mm)
        volume = math.pi * p.mill_diameter_m**2 / 4 * p.mill_length_m
        # Pięć równych objętości CSTR: 2/5 i 3/5 objętości bębna.
        self.chamber_volumes_m3 = np.array([2/5, 3/5]) * volume

    @property
    def state_size(self):
        return self.reactors * self.p.classes + 3

    def inventories(self, state):
        """Masy [t], wiersze: CSTR1..5, kolumny: klasy ziaren."""
        return np.asarray(state)[:-3].reshape(self.reactors, self.p.classes)

    def chamber_masses(self, state):
        w = self.inventories(state)
        return np.array([w[:2].sum(), w[2:].sum()])

    def _fragment_distribution(self):
        """Każda kolumna rozbitego materiału sumuje się do 1 (masa, nie liczba)."""
        p = self.p
        b = np.zeros((p.classes, p.classes))
        for j in range(p.classes - 1):
            # Fragmenty trafiają tylko do klas mniejszych od klasy macierzystej.
            # Stałe phi i delta_N=0; dystrybuanta znormalizowana na tym zakresie.
            ratio = self.sizes[j + 1:] / self.sizes[j + 1]
            cumulative = p.phi * ratio ** p.gamma + (1 - p.phi) * ratio ** p.beta
            b[j + 1:, j] = cumulative - np.r_[cumulative[1:], 0.0]
        return b

    def _rate_matrix(self, a, mu, diameter_mm, reference_diameter_mm):
        # (3a,b), (4a,b): C1 zmienia rozmiar graniczny, C2 skalę szybkości.
        c1 = (diameter_mm / reference_diameter_mm)**2
        c2 = (reference_diameter_mm / diameter_mm)**self.p.ball_size_exponent
        rate = (a * (self.sizes / 1000.0) ** self.p.alpha * c2
                / (1 + (self.sizes / (c1 * mu)) ** self.p.breakage_lambda))
        rate[-1] = 0.0  # Najdrobniejsza klasa gromadzi wszystkie mniejsze fragmenty.
        return self.breakage_distribution * rate[np.newaxis, :] - np.diag(rate)

    def void_filling(self, state):
        """U: objętość materiału / przestrzeń między kulami, osobno dla komór."""
        p = self.p
        void_volume = self.chamber_volumes_m3 * np.array([p.ball_fill1, p.ball_fill2]) * p.ball_void_fraction
        return np.maximum(self.chamber_masses(state), 0) / p.material_density_t_m3 / void_volume

    def breakage_factors(self, state, inputs):
        """C3 z (4c); hardness pozostaje własnym mnożnikiem materiałowym, nie HGI."""
        p = self.p
        filling = np.array([p.ball_fill1, p.ball_fill2])
        packing = (1 + 6.6 * p.reference_ball_fill**2.3) / (1 + 6.6 * filling**2.3)
        exponent = -p.load_sensitivity * (self.void_filling(state) - p.reference_void_filling)
        return packing * np.exp(np.clip(exponent, -700, 700)) / inputs.hardness

    def acceptance(self, inputs: Inputs):
        """Uproszczenie równania (10): beta1=0, beta2=1, bez fish-hook."""
        p = self.p
        d50 = p.cut_size_um * 1000.0 / inputs.separator_rpm  # własna zależność
        # Stabilna numerycznie postać, bez exp(dużej dodatniej liczby).
        decay = np.exp(-p.sharpness * self.sizes / d50)
        e = np.expm1(p.sharpness)
        return (1 - p.bypass) * e * decay / (1 + (e - 1) * decay)

    def flows(self, state, inputs):
        p = self.p
        w = np.maximum(self.inventories(state), 0)
        masses = np.array([w[:2].sum(), w[2:].sum()])
        q1 = max(p.transport1_per_h * masses[0] - p.transport1_offset_tph, 0.)
        q2 = max(p.transport2_per_h * masses[1] - p.transport2_offset_tph, 0.)
        def distribute(rate, inventory):
            total = float(inventory.sum())
            # (9b,c) są osobliwe przy zerowej masie. Ograniczenie tylko przy
            # pustym/prawie pustym obszarze zapewnia dostępność materiału.
            rate = min(rate, total / p.availability_time_h)
            return rate * inventory / total if total > 0 else np.zeros(p.classes)
        # (9b,c): tylko CSTR2 zasila przeponę, tylko CSTR5 zasila separator.
        transfer = distribute(q1, self.screen * w[1])
        discharge = distribute(q2, w[4])
        product = self.acceptance(inputs) * discharge
        return transfer, product, discharge - product

    def power(self, state, inputs):
        """Łączna moc młyna i separatora; energia korzysta z tej samej wartości."""
        return sum(self.power_components(state, inputs))

    def power_components(self, state, inputs):
        """Osobne uproszczone zależności mocy młyna i separatora [kW]."""
        load = max(float(np.sum(state[:-3])), 0.0)
        p = self.p
        mill = p.power_scale * (p.idle_power_kw + p.load_power_kw * load / (load + 40.0))
        separator = p.power_scale * (p.separator_idle_power_kw
                                    + p.separator_power_kw * (inputs.separator_rpm / 1000.0) ** 3)
        return mill, separator

    def rhs(self, _time, state, inputs):
        p = self.p
        w = self.inventories(state)
        transfer, product, recycle = self.flows(state, inputs)
        factor1, factor2 = self.breakage_factors(state, inputs)
        dw = np.empty_like(w)
        dw[:2] = factor1 * (w[:2] @ self.k1.T)
        dw[2:] = factor2 * (w[2:] @ self.k2.T)
        # (8a-e), (9a): przepływy w obu kierunkach wewnątrz fizycznych komór.
        for a, b in ((0, 1), (2, 3), (3, 4)):
            net = p.mixing_per_h * (w[a] - w[b])
            dw[a] -= net
            dw[b] += net
        dw[0] += inputs.feed_tph * self.feed_fractions + recycle
        dw[1] -= transfer
        dw[2] += transfer
        dw[4] -= product + recycle
        # Całki: produkt [t], świeża nadawa [t], energia [kWh].
        return np.r_[dw.ravel(), product.sum(), inputs.feed_tph, self.power(state, inputs)]

    def initial_state(self, inputs, empty=False):
        state = np.zeros(self.state_size)
        if empty or inputs.feed_tph == 0:
            return state
        for _ in range(12):  # Maksymalnie 48 godzin rozruchu poza eksperymentem.
            solution = self._integrate(state, inputs, (0, 4))
            state = solution.y[:, -1]
            residual = np.max(np.abs(self.rhs(0, state, inputs)[:-3]))
            if residual < 1e-6 * max(inputs.feed_tph, 1):
                state[-3:] = 0
                return state
        raise ValueError("Nie uzyskano stanu ustalonego. Zmniejsz nadawę lub wybierz start z pustego młyna.")

    def _integrate(self, state, inputs, interval, times=None, rtol=1e-7):
        solution = solve_ivp(lambda t, y: self.rhs(t, y, inputs), interval,
                             state, t_eval=times, method="BDF", rtol=rtol,
                             atol=1e-9, max_step=1/30)
        if not solution.success or not np.isfinite(solution.y).all():
            raise RuntimeError("Nie udało się rozwiązać równań modelu.")
        if np.min(solution.y[:-3]) < -1e-6:
            raise RuntimeError("Solver zwrócił ujemne masy poza tolerancją numeryczną.")
        return solution

    def passing(self, fractions, sieve_um):
        """Udział poniżej sita; wewnątrz klasy interpolacja po log(rozmiar)."""
        weights = np.zeros(self.p.classes)
        weights[self.sizes <= sieve_um] = 1.0
        for i, (upper, lower) in enumerate(zip(self.sizes, self.lower)):
            if lower < sieve_um < upper:
                weights[i] = (math.log(sieve_um / lower) / math.log(upper / lower)
                              if lower > 0 else sieve_um / upper)
        return float(np.dot(fractions, weights))

    def blaine(self, fractions):
        """Szacowany Blaine [cm²/g], nie wynik pomiaru przepuszczalności.

        Średnice reprezentatywne: średnia geometryczna granic klasy;
        w ostatniej, otwartej przy zerze, połowa górnej granicy.
        Skala obejmuje m.in. gęstość, kształt i nierozdzielone drobne ziarna.
        """
        diameters = np.sqrt(self.sizes * np.where(self.lower > 0, self.lower,
                                                 self.sizes / 4))
        return self.p.blaine_scale * float(np.dot(fractions, 1 / diameters))


@dataclass
class Result:
    scenario: Scenario | None
    parameters: Parameters
    series: dict
    psd: dict
    cement_id: int | None = None

    def csv_text(self):
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(self.series)
        writer.writerows(zip(*self.series.values()))
        return buffer.getvalue()

    def metadata(self):
        return {"scenario": asdict(self.scenario) if self.scenario is not None else None,
                "parameters": asdict(self.parameters),
                "cement_id": self.cement_id,
                "model": "five_cstr_v1",
                "state_layout": "CSTR1..5 size-class masses [t], cumulative product [t], feed [t], energy [kWh]",
                "blaine": {"unit": "cm2/g", "unit_assumed": True,
                           "method": "blaine_scale * sum(product_mass_fraction / representative_diameter_um)",
                           "estimated": True},
                "max_mass_error_t": float(max(abs(x) for x in self.series["mass_error_t"]))}


class MillSimulation:
    """Stan procesu do sterowania: reset(), observe(), step(dt_min, inputs).

    Czas kroku podajemy w minutach, nadawę w t/h. Krok zwraca słownik
    pomiarów na jego końcu. Brak historii w silniku pozwala na długie treningi.
    """

    def __init__(self, parameters=None, *, cement_id=None, rtol=1e-7):
        if not math.isfinite(rtol) or rtol <= 0:
            raise ValueError('rtol musi być dodatnią, skończoną liczbą.')
        self.default_inputs = Inputs()
        if cement_id is not None:
            if parameters is not None:
                raise ValueError('Wybierz cement_id albo własne parameters, nie oba jednocześnie.')
            from profiles import get_profile
            profile = get_profile(cement_id)
            parameters = Parameters(**profile['parameters'])
            self.default_inputs = Inputs(profile['suggested_inputs']['feed'],
                                         profile['suggested_inputs']['rpm'])
        self.model = CementMill(parameters)
        self.cement_id = cement_id
        self.rtol = rtol
        self.reset()

    @property
    def time_min(self):
        return self._time_h * 60

    @property
    def state(self):
        """Kopia: 5 × liczba klas mas [t], produkt [t], nadawa [t], energia [kWh]."""
        return self._state.copy()

    def reset(self, inputs=None, *, start_empty=True):
        """Nowy eksperyment; zeruje czas i liczniki. Opcjonalnie start ustalony."""
        inputs = self.default_inputs if inputs is None else inputs
        if not isinstance(inputs, Inputs):
            raise ValueError('Nastawy muszą być obiektem Inputs.')
        state = self.model.initial_state(inputs, empty=start_empty)
        self._state = state
        self.inputs = inputs
        self._time_h = 0.0
        self.initial_mass = float(state[:-3].sum())
        return self.observe()

    def _advance(self, end_h, inputs, times=None):
        # Najpierw rozwiązanie; błąd solvera nie zmienia zapamiętanego stanu.
        sol = self.model._integrate(self._state, inputs, (self._time_h, end_h), times, self.rtol)
        self._state = sol.y[:, -1].copy()
        self._time_h = end_h
        self.inputs = inputs
        return sol

    def step(self, dt_min=1.0, inputs=None):
        """Utrzymuje wybrane nastawy przez dt_min; zachowuje cały stan procesu."""
        if not math.isfinite(dt_min) or dt_min <= 0:
            raise ValueError('Długość kroku musi być dodatnią, skończoną liczbą minut.')
        inputs = self.inputs if inputs is None else inputs
        if not isinstance(inputs, Inputs):
            raise ValueError('Nastawy muszą być obiektem Inputs.')
        end_h = self._time_h + dt_min / 60
        if not math.isfinite(end_h) or end_h <= self._time_h:
            raise ValueError('Krok jest zbyt mały lub czas przekracza zakres liczbowy.')
        self._advance(end_h, inputs, [end_h])
        return self.observe()

    def observe(self):
        """Bieżące wyniki; Blaine, R45 i kWh/t to NaN bez produktu."""
        return self._snapshot(self._state, self._time_h, self.inputs)

    def set_inputs(self, inputs):
        """Zmienia nastawy w bieżącej chwili, zachowując masy, czas i liczniki."""
        if not isinstance(inputs, Inputs):
            raise ValueError('Nastawy muszą być obiektem Inputs.')
        self.inputs = inputs
        return self.observe()

    def _snapshot(self, state, time_h, inputs):
        model = self.model
        transfer, product, recycle = model.flows(state, inputs)
        rate = float(product.sum())
        mill_power, separator_power = model.power_components(state, inputs)
        power = mill_power + separator_power
        r45 = 100 * (1 - model.passing(product / rate, 45)) if rate > 1e-8 else math.nan
        blaine = model.blaine(product / rate) if rate > 1e-8 else math.nan
        masses = model.chamber_masses(state)
        reactor_masses = model.inventories(state).sum(axis=1)
        return dict(time_min=time_h*60, feed_tph=inputs.feed_tph,
                    separator_rpm=inputs.separator_rpm, hardness=inputs.hardness,
                    product_tph=rate, recycle_tph=float(recycle.sum()),
                    transfer_tph=float(transfer.sum()), discharge_tph=rate + float(recycle.sum()),
                    chamber1_t=float(masses[0]), chamber2_t=float(masses[1]),
                    **{f'cstr{i+1}_t': float(mass) for i, mass in enumerate(reactor_masses)},
                    residue45_pct=r45, blaine_cm2_g=blaine, power_kw=power,
                    mill_power_kw=mill_power, separator_power_kw=separator_power,
                    specific_energy_kwh_t=power/rate if rate > 1e-8 else math.nan,
                    product_total_t=float(state[-3]), feed_total_t=float(state[-2]),
                    energy_kwh=float(state[-1]),
                    mass_error_t=float(state[:-3].sum() + state[-3] - self.initial_mass - state[-2]))

    def result(self, observations, scenario=None):
        """Pakuje zebrane przez wywołującego obserwacje do CSV/wykresu/podglądu."""
        if not observations:
            raise ValueError('Brak obserwacji do zapisania.')
        if observations[-1]['time_min'] != self.time_min:
            raise ValueError('Ostatnia obserwacja musi odpowiadać bieżącemu czasowi.')
        def normalized(flow):
            total = flow.sum()
            return (flow / total).tolist() if total > 1e-8 else [0.0] * self.model.p.classes
        _, product, recycle = self.model.flows(self._state, self.inputs)
        return Result(scenario, self.model.p,
                      {key: [row[key] for row in observations] for key in observations[0]},
                      {'upper_um': self.model.sizes.tolist(), 'feed': self.model.feed_fractions.tolist(),
                       'product': normalized(product), 'recycle': normalized(recycle)}, self.cement_id)


def simulate(scenario: Scenario | None = None, parameters: Parameters | None = None,
             sample_seconds=30.0, rtol=1e-7, cement_id: int | None = None) -> Result:
    scenario = scenario or Scenario()
    if not math.isfinite(sample_seconds) or sample_seconds < 1:
        raise ValueError("Odstęp zapisu musi wynosić co najmniej 1 s.")
    simulation = MillSimulation(parameters, cement_id=cement_id, rtol=rtol)
    simulation.reset(scenario.before, start_empty=scenario.start_empty)
    end, step = scenario.duration_min / 60, scenario.step_min / 60
    grid = np.unique(np.r_[np.arange(0, end, sample_seconds / 3600), step, end])
    all_times, all_states = [], []
    # Solver nigdy nie przechodzi przez skok nastaw w jednym kroku.
    boundaries = sorted(set([0.0, step, end]))
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        inputs = scenario.before if a < step else scenario.after
        times = np.unique(np.r_[a, grid[(grid > a) & (grid < b)], b])
        sol = simulation._advance(b, inputs, times)
        # Punkt skoku zostanie pokazany z nastawami po zmianie (stan jest ciągły).
        all_times.extend(sol.t[:-1])
        all_states.extend(sol.y[:, :-1].T)
    all_times.append(end)
    all_states.append(simulation.state)
    rows = [simulation._snapshot(y, t, scenario.before if t < step else scenario.after)
            for t, y in zip(all_times, all_states)]
    # Nastawy po skoku obowiązują również wtedy, gdy skok wypada na końcu przebiegu.
    simulation.inputs = scenario.after
    return simulation.result(rows, scenario)
