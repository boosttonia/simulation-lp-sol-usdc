"""Tests du module TVE sur des données simulées dont les paramètres sont connus."""
import math

import numpy as np
import pytest
from scipy.stats import genpareto, norm

from simulateur import strategie as stg
from simulateur import tve

GRILLE = np.round(np.arange(0.01, 0.2001, 0.005), 6)
PRM = stg.Parametres(aligner_sur_ticks=False)


@pytest.mark.parametrize("xi, beta", [(0.2, 0.01), (0.0, 0.02), (-0.2, 0.015)])
def test_ajustement_gpd_retrouve_les_parametres(xi, beta):
    rng = np.random.default_rng(1)
    ech = genpareto.rvs(xi, scale=beta, size=20_000, random_state=rng)
    xi_e, beta_e = tve.ajuster_gpd(ech)
    assert xi_e == pytest.approx(xi, abs=0.04)
    assert beta_e == pytest.approx(beta, rel=0.06)


def test_survie_gpd_cas_limites():
    assert tve.survie_gpd(0, 0.3, 0.01) == pytest.approx(1)
    assert tve.survie_gpd(0.02, 0.0, 0.01) == pytest.approx(math.exp(-2))
    assert tve.survie_gpd(0.02, 0.5, 0.01) == pytest.approx((1 + 0.5 * 2) ** -2)
    assert tve.survie_gpd(1.0, -0.5, 0.01) == 0   # au-delà du support borné


def test_queue_continue_au_seuil_et_exacte_pour_une_exponentielle():
    rng = np.random.default_rng(2)
    lam = 50.0
    ech = rng.exponential(1 / lam, 200_000)
    u = float(np.quantile(ech, 0.95))
    q = tve.queue_depuis(ech, u)
    assert q.survie(u) == pytest.approx(q.survie(u + 1e-9), rel=1e-3)
    for x in (u * 1.2, u * 1.6, u * 2.2):
        assert q.survie(x) == pytest.approx(math.exp(-lam * x), rel=0.1)


def test_excursions_chemin_deterministe():
    logp = np.log(np.array([100, 101, 103, 102, 99, 100, 104], dtype=float))
    up, dn = tve.excursions(logp, 3, np.array([0, 3]))
    assert up[0] == pytest.approx(math.log(1.03)) and dn[0] == 0
    assert up[1] == pytest.approx(math.log(104 / 102)) and dn[1] == pytest.approx(math.log(102 / 99))


def test_probabilite_de_sortie_marche_aleatoire_gaussienne():
    """Mouvement brownien de vol σ connue : P(max sur h > x) = 2 (1 − Φ(x / σ√h)) (principe de réflexion)."""
    rng = np.random.default_rng(3)
    pas_par_heure, sigma_pas = 12, 0.002                    # pas de 5 min
    logp = np.cumsum(rng.normal(0, sigma_pas, 720 * 24 * pas_par_heure))   # 2 ans
    m = tve.calibrer(logp, pas_par_heure, horizon_h=12, seuil_quantile=0.95, pas_departs=3)
    sig_h = sigma_pas * math.sqrt(12 * pas_par_heure)
    for k in (1.5, 2.0, 2.5):
        x = k * sig_h
        theorie = 2 * (1 - norm.cdf(k))
        # suivi discret (pas de 5 min) : un peu moins de dépassements que le continu
        assert m.p_haut(x) == pytest.approx(theorie, rel=0.25)
        assert m.p_bas(x) == pytest.approx(theorie, rel=0.25)
    assert m.sigma_actuelle == pytest.approx(sigma_pas, rel=0.15)


def test_filtre_de_regime_selectionne_la_volatilite_actuelle():
    rng = np.random.default_rng(4)
    calme = rng.normal(0, 0.001, 30 * 96)
    agite = rng.normal(0, 0.004, 30 * 96)
    logp = np.cumsum(np.concatenate([calme, agite, calme, agite]))   # on finit en régime agité
    regime = {"actif": True, "vol_heures": 24, "facteur": 1.5, "min_echantillons": 100}
    avec = tve.calibrer(logp, 4, 12, regime=regime)
    sans = tve.calibrer(logp, 4, 12)
    assert avec.regime_filtre and not sans.regime_filtre
    x = 0.05
    assert avec.p_haut(x) > sans.p_haut(x) * 1.3


def test_choix_des_bornes_plus_larges_quand_la_vol_monte():
    rng = np.random.default_rng(5)
    largeurs = []
    for s in (0.001, 0.003):
        logp = np.cumsum(rng.normal(0, s, 60 * 96))
        m = tve.calibrer(logp, 4, 12)
        pa, pb, info = tve.choisir_bornes(m, 100.0, 50.0, 1300.0, 8e6, PRM, GRILLE)
        assert 0.01 <= info["d_bas"] <= 0.2 and 0.01 <= info["d_haut"] <= 0.2
        assert pa == pytest.approx(100 * (1 - info["d_bas"])) and pb == pytest.approx(100 * (1 + info["d_haut"]))
        assert 0 <= info["p_sortie"] <= 1
        largeurs.append(info["d_bas"] + info["d_haut"])
    assert largeurs[1] > largeurs[0]


def test_bornes_asymetriques_suivent_les_queues():
    """Sauts haussiers : queue haute plus lourde. En inversant les deux queues, les bornes s'inversent."""
    rng = np.random.default_rng(6)
    r = rng.normal(0, 0.002, 60 * 96)
    r += np.where(rng.random(len(r)) < 0.01, rng.exponential(0.02, len(r)), 0)
    m = tve.calibrer(np.cumsum(r - r.mean()), 4, 12)
    assert m.haut.p_u > m.bas.p_u and m.p_haut(0.08) > m.p_bas(0.08)
    _, _, a = tve.choisir_bornes(m, 100.0, 50.0, 1300.0, 8e6, PRM, GRILLE)
    miroir = tve.ModeleTVE(**{**m.__dict__, "haut": m.bas, "bas": m.haut})
    _, _, b = tve.choisir_bornes(miroir, 100.0, 50.0, 1300.0, 8e6, PRM, GRILLE)
    assert a["d_bas"] != a["d_haut"]
    assert b["d_bas"] == pytest.approx(a["d_haut"], abs=0.01) and b["d_haut"] == pytest.approx(a["d_bas"], abs=0.01)


def test_esperance_coherente():
    rng = np.random.default_rng(7)
    m = tve.calibrer(np.cumsum(rng.normal(0, 0.002, 60 * 96)), 4, 12)
    ev = tve.evaluer(m, 100.0, 50.0, 1300.0, 8e6, PRM, GRILLE)
    assert np.allclose(ev["esperance"], ev["frais"] - ev["cout"])
    # plus la plage est large, plus la probabilité de sortie baisse
    assert ev["p_sortie"][0, 0] > ev["p_sortie"][-1, -1]
    # plage étroite : plusieurs sorties attendues ; plage large : n_sorties = P(sortie)
    assert ev["n_sorties"][0, 0] > 1 and ev["n_sorties"][-1, -1] == pytest.approx(ev["p_sortie"][-1, -1])
    # sans frais, l'espérance est négative partout
    ev0 = tve.evaluer(m, 100.0, 50.0, 0.0, 8e6, PRM, GRILLE)
    assert (ev0["esperance"] <= 0).all()


def test_calibrateur_cache_et_recalibrage():
    rng = np.random.default_rng(8)
    prix = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 40 * 96)))
    t = np.arange(len(prix)) * 900.0
    cal = tve.Calibrateur(t, prix, {"fenetre_jours": 30, "seuil_quantile": 0.95, "recalibrage_h": 6,
                                    "pas_departs_h": 1, "regime": {"actif": False}})
    a = cal.modele(35 * 96, 12)
    b = cal.modele(35 * 96 + 5, 12)          # même tranche de 6 h → même modèle
    c = cal.modele(35 * 96 + 24, 12)         # 6 h plus tard → recalibré
    assert a is b and a is not c
