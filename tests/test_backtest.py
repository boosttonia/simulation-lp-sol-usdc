from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from simulateur import backtest as bt
from simulateur import strategie as st
from simulateur.config import charger_config

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
CALAGE = {"frais_jour_lp_usd": 24_000.0, "liquidite_active": 1e6, "prix_ref": 100.0, "modele_frais": "constant"}


def cfg_test(**strategies):
    cfg = charger_config()
    cfg["strategies"]["aligner_sur_ticks"] = False
    cfg["couts"]["couts_ouverture_initiale"] = False
    cfg["tve"]["fenetre_jours"] = 5
    cfg["tve"]["regime"]["actif"] = False
    cfg["strategies"].update(strategies)
    return cfg


def serie(prix, haut=None, bas=None, pas_h=1.0):
    haut = haut or prix
    bas = bas or prix
    return [(T0 + timedelta(hours=i * pas_h), p, h, b) for i, (p, h, b) in enumerate(zip(prix, haut, bas))]


def marche(cfg, s, calage=CALAGE):
    return bt.construire_marche(cfg, s, calage)


def test_prix_constant_frais_lineaires_sans_repositionnement():
    cfg = cfg_test()
    m = marche(cfg, serie([100.0] * 25))
    _, journal, r = bt.simuler(cfg, m, bt.spec_fixe(0.05, 0), 0, 24, detail=True)
    e, _ = st.ouvrir("x", 0.466, 100.0, st.Parametres.depuis_config(cfg, 0.05, 0))
    attendu = 24_000 * e.L / (1e6 + e.L)          # 24 h de frais
    assert r["frais_cumules"] == pytest.approx(attendu)
    assert r["nb_repositionnements"] == 0 and len(journal) == 1
    assert r["temps_dans_plage"] == 1 and r["drawdown_max"] == 0
    assert r["perte_impermanente"] == pytest.approx(0)
    assert r["valeur_finale"] == pytest.approx(46.6 + attendu)


def test_prorata_des_frais_avec_plus_haut_plus_bas():
    """Bougies qui débordent de la plage ±5 % (95–105) : seule la part dans la plage rapporte."""
    cfg = cfg_test()
    m = marche(cfg, serie([100.0] * 3, haut=[100, 110, 100], bas=[100, 100, 90]))
    _, _, r = bt.simuler(cfg, m, bt.spec_fixe(0.05, 0), 0, 2)
    e, _ = st.ouvrir("x", 0.466, 100.0, st.Parametres.depuis_config(cfg, 0.05, 0))
    base = 1000 * e.L / (1e6 + e.L)                # 1 h de frais à plein
    assert r["frais_cumules"] == pytest.approx(base * 0.5 + base * 0.5)
    assert r["temps_dans_plage"] == pytest.approx(0.5)
    assert st.fraction_dans_plage(95, 105, 104, 96) == 1
    assert st.fraction_dans_plage(95, 105, 120, 110) == 0


def test_sortie_de_plage_declenche_repositionnement():
    cfg = cfg_test()
    m = marche(cfg, serie([100.0, 100.0, 120.0, 120.0]))
    _, journal, r = bt.simuler(cfg, m, bt.spec_fixe(0.05, 0), 0, 3, detail=True)
    assert r["nb_repositionnements"] == 1
    j = journal[-1]
    assert j["type"] == "repositionnement" and j["raison"].startswith("sortie par le haut")
    assert j["ancienne_borne_haute"] == pytest.approx(105) and j["nouvelle_borne_basse"] == pytest.approx(114)
    assert j["ecart_vs_hodl_sol"] == pytest.approx(j["valeur_nette"] - 0.466 * 120)
    assert r["perte_impermanente"] < 0 and r["couts_cumules"] > 0


def test_modele_frais_volatilite_et_indexation():
    cfg = cfg_test()
    rng = np.random.default_rng(0)
    prix = list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 24 * 20))))
    cal_v = dict(CALAGE, modele_frais="volatilite")
    m_c, m_v = marche(cfg, serie(prix)), marche(cfg, serie(prix), cal_v)
    # indexation √prix
    assert m_c.frais_h[0] == pytest.approx(1000 * np.sqrt(prix[0] / 100))
    # la variante volatilité redistribue les frais sans changer leur ordre de grandeur
    assert 0.6 < m_v.frais_pas.sum() / m_c.frais_pas.sum() < 1.4
    assert m_v.frais_h.std() > m_c.frais_h.std()


def test_strategie_tve_tourne_et_journalise_la_decision():
    cfg = cfg_test()
    rng = np.random.default_rng(1)
    prix = list(100 * np.exp(np.cumsum(rng.normal(0, 0.004, 24 * 12))))
    m = marche(cfg, serie(prix))
    spec = bt.spec_tve(4, 0, 0.95, 5, "TVE 4 h")
    _, journal, r = bt.simuler(cfg, m, spec, 24 * 6, len(prix) - 1, detail=True)
    j0 = journal[0]
    assert j0["type"] == "ouverture" and 0 <= j0["proba_sortie"] <= 1
    assert j0["xi_haut"] is not None and j0["u"] > 0 and j0["d_bas"] >= 0.01
    assert r["type"] == "tve" and r["valeur_finale"] > 0


def test_walk_forward_hors_echantillon():
    cfg = cfg_test()
    cfg["walk_forward"].update(entrainement_jours=2, test_jours=1, fixes_largeurs=[0.02, 0.05], n_valeurs=[0],
                               tve_horizons_h=[4], tve_seuils=[0.95], tve_fenetres_jours=[3])
    cfg["strategies"].update(fixes=[0.05], tve_horizons_h=[4])
    cfg["tve"]["fenetre_jours"] = 3
    rng = np.random.default_rng(2)
    prix = list(100 * np.exp(np.cumsum(rng.normal(0, 0.004, 24 * 8))))
    m = marche(cfg, serie(prix))
    lignes = bt.walk_forward(cfg, m, 24 * 3, len(prix) - 1, journaliser=lambda *_: None)
    plis = {l["pli"] for l in lignes}
    assert plis == {1, 2}
    assert {l["famille"] for l in lignes} >= {"fixe optimisée", "TVE optimisée", "meilleure globale", "référence"}
    # le test commence là où l'entraînement s'arrête
    for l in lignes:
        assert l["entrainement"].split(" → ")[1] == l["test"].split(" → ")[0]
    synth = bt.synthese_walk_forward(lignes)
    assert all(s["plis"] == 2 for s in synth)


def test_pilote_bascule_vers_la_meilleure():
    """Prix constant : la plage étroite rapporte plus de frais, le pilote finit par la suivre."""
    cfg = cfg_test(fixes=[0.03, 0.10], tve_horizons_h=[])
    cfg["pilote"].update(actif=True, strategie_initiale="±10 %", fenetre_jours=14, revision_h=24, marge=0.005)
    m = marche(cfg, serie([100.0] * 73))
    resultats, vals = bt.simuler_defauts(cfg, m, 0, 72, detail=True)
    res = {r[2]["strategie"]: r for r in resultats}
    _, journal, rp = res["Pilote auto"]
    assert rp["type"] == "pilote" and rp["suit"] == "±3 %" and rp["nb_bascules"] == 1
    bascule = [j for j in journal if j["type"] == "bascule"]
    assert len(bascule) == 1 and bascule[0]["raison"].startswith("bascule ±10 % → ±3 %")
    assert bascule[0]["nouvelle_borne_basse"] == pytest.approx(97)
    # le pilote paie la bascule : il reste entre la stratégie de départ et la meilleure
    v = {n: a[-1] for n, a in vals.items()}
    assert v["±10 %"] < v["Pilote auto"] < v["±3 %"]
    assert len(vals["Pilote auto"]) == 73


def test_pilote_reste_si_ecart_sous_la_marge():
    from simulateur import pilote
    assert pilote.choisir_meneuse({"a": 0.010, "b": 0.013}, "a", 0.005) == "a"
    assert pilote.choisir_meneuse({"a": 0.010, "b": 0.020}, "a", 0.005) == "b"
    assert pilote.choisir_meneuse({}, "a", 0.005) == "a"
    assert pilote.performances({"a": 11.0, "b": 9.0}, {"a": 10.0, "b": 10.0}) == pytest.approx({"a": 0.1, "b": -0.1})
