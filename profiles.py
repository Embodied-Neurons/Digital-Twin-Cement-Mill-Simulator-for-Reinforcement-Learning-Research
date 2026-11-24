"""Stałe współczynniki cementów. Symulator nie czyta pomiarów ani plików JSON."""
from dataclasses import asdict, replace

from model import Parameters


# ID: (rozdrabnianie komory 1 [1/h], komory 2 [1/h], odcięcie [µm],
#      domyślna nadawa [t/h], obroty separatora [obr/min])
# Dopasowanie 5 CSTR: archiwum/five_cstr/fit.json; podczas pracy stałe.
CEMENTS = {
    1: (37.63866746398506, 53.769524948550085, 113.70276562243119, 99, 559.3),
    4: (31.73091252766245, 45.32987503951778, 99.20483003497309, 90, 580.2),
    6: (20.672535429875705, 29.532193471251006, 75.99022120380447, 50, 669.9),
    7: (33.98126177764931, 48.54465968235615, 123.53662702101852, 94, 530.4),
    8: (28.16148639553246, 40.230694850760656, 93.14273929030644, 76, 599.6),
    11: (15.616574063479876, 22.309391519256966, 70.50847594888513, 46, 749.6),
    12: (35.55362885122745, 50.79089835889636, 106.72236679422491, 80, 584.9),
    13: (19.43116188258323, 27.75880268940461, 67.45706383248283, 50, 699.1),
    14: (22.06996738995312, 31.52852484279017, 82.66178663983914, 59, 694.7),
    15: (30.636684583508067, 43.766692262154386, 94.57292660801791, 94, 582.8),
}

# Jedno stałe przeliczenie powierzchni na Blaine'a dla każdego cementu.
# Dopasowane wyłącznie na oknach sprzed 2025 r.; archiwum/five_cstr/fit.json.
BLAINE_SCALES = {
    1: 26086.187020983987,
    4: 23246.05555767325,
    6: 25341.575676151973,
    7: 22735.51975664485,
    8: 23311.179558514024,
    11: 24102.57471710971,
    12: 23434.24875999833,
    13: 23178.44895643589,
    14: 25077.233536423122,
    15: 21581.847520894302,
}


def available_cements():
    return tuple(sorted(CEMENTS))


def get_profile(cement_id=4):
    if not isinstance(cement_id, int) or cement_id not in CEMENTS:
        raise ValueError(f"Brak profilu cementu {cement_id}. Dostępne: {available_cements()}.")
    first, second, cut, feed, rpm = CEMENTS[cement_id]
    parameters = replace(Parameters(), breakage1_per_h=first,
                         breakage2_per_h=second, cut_size_um=cut,
                         blaine_scale=BLAINE_SCALES[cement_id])
    status = "mało danych do oceny" if cement_id == 6 else "profil roboczy · wymaga weryfikacji"
    return dict(parameters=asdict(parameters), suggested_inputs=dict(feed=feed, rpm=rpm), status=status)


def parameters_for_cement(cement_id=4):
    return Parameters(**get_profile(cement_id)['parameters'])


def profile_label(result):
    if result.cement_id is None:
        if result.parameters == Parameters.demonstration():
            return 'Model demonstracyjny'
        return 'Bazowy profil roboczy (cement 4)' if result.parameters == Parameters() else 'Model z parametrami własnymi'
    profile = get_profile(result.cement_id)
    return f"Cement {result.cement_id} · {profile['status']}"
