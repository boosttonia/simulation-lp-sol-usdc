import pytest

from simulateur import clmm
from simulateur import strategie as st


def prm(**kw):
    base = dict(largeur=0.05, aligner_sur_ticks=False)
    base.update(kw)
    return st.Parametres(**base)


def test_ouverture_sans_couts_conserve_la_valeur():
    p = prm(couts_ouverture_initiale=False)
    e, evt = st.ouvrir("±5 %", 0.466, 100.0, p)
    assert e.valeur_nette(100.0) == pytest.approx(46.6)
    assert e.pa == pytest.approx(95) and e.pb == pytest.approx(105)
    assert evt["type"] == "ouverture" and evt["cout"] == 0
    assert e.reserve_sol * 100 == pytest.approx(0.56)
    assert e.hodl_initial(100.0) == pytest.approx(46.6)


def test_ouverture_avec_couts():
    p = prm()
    e, evt = st.ouvrir("±5 %", 0.466, 100.0, p)
    vu = clmm.valeur_unitaire(100, 95, 105)
    xu, _ = clmm.montants(1, 100, 95, 105)
    a_deployer = 46.6 - 0.56
    swap = (0.466 - 0.0056 - xu * a_deployer / vu) * 100
    attendu = swap * 0.0014 + 2 * 0.00002 * 100
    assert evt["cout"] == pytest.approx(attendu)
    assert e.valeur_nette(100.0) == pytest.approx(46.6 - attendu)


def test_frais_uniquement_dans_la_plage():
    e, _ = st.ouvrir("x", 0.466, 100.0, prm(n_hors_plage=5))
    st.pas(e, 101.0, 1.0, 1000.0, 1e6)
    gain = 1000.0 * e.L / (1e6 + e.L)
    assert e.frais_cumules == pytest.approx(gain)
    st.pas(e, 120.0, 1.0, 1000.0, 1e6)          # hors plage : aucun frais
    assert e.frais_cumules == pytest.approx(gain)
    assert e.heures_dans_plage == 1 and e.heures_totales == 2


def test_regle_n_releves():
    e, _ = st.ouvrir("x", 0.466, 100.0, prm(n_hors_plage=2))
    assert st.pas(e, 120, 1, 0, 1e6) is None
    assert st.pas(e, 120, 1, 0, 1e6) is None
    evt = st.pas(e, 120, 1, 0, 1e6)             # 3e relevé hors plage > N=2
    assert evt and evt["type"] == "repositionnement"
    assert e.nb_repositionnements == 1
    assert e.pa == pytest.approx(114) and e.pb == pytest.approx(126)
    # un retour dans la plage remet le compteur à zéro
    e2, _ = st.ouvrir("y", 0.466, 100.0, prm(n_hors_plage=1))
    st.pas(e2, 120, 1, 0, 1e6)
    st.pas(e2, 100, 1, 0, 1e6)
    assert st.pas(e2, 120, 1, 0, 1e6) is None


def test_repositionnement_couts_et_reinvestissement():
    e, _ = st.ouvrir("x", 0.466, 100.0, prm(couts_ouverture_initiale=False))
    e.frais_en_attente = e.frais_cumules = 2.0
    x, y = clmm.montants(e.L, 110.0, e.pa, e.pb)  # 100 % USDC
    assert x == 0
    valeur = y + 2.0
    avant = e.valeur_nette(110.0)
    evt = st.repositionner(e, 110.0)
    xu, _ = clmm.montants(1, 110, 104.5, 115.5)
    vu = clmm.valeur_unitaire(110, 104.5, 115.5)
    cout = xu * valeur / vu * 110 * 0.0014 + 3 * 0.00002 * 110
    assert evt["cout"] == pytest.approx(cout)
    assert e.valeur_nette(110.0) == pytest.approx(avant - cout)
    assert e.frais_en_attente == 0 and e.frais_cumules == 2.0


def test_pi_cumulee():
    e, _ = st.ouvrir("x", 0.466, 100.0, prm(couts_ouverture_initiale=False))
    pi1 = e.pi_courante(110.0)
    assert pi1 < 0
    st.repositionner(e, 110.0)
    assert e.pi_realisee == pytest.approx(pi1)
    assert e.pi_totale(110.0) == pytest.approx(pi1)


def test_serialisation():
    e, _ = st.ouvrir("x", 0.466, 100.0, prm())
    e2 = st.Etat.from_dict(e.to_dict())
    assert e2.valeur_nette(103) == pytest.approx(e.valeur_nette(103))


def test_bornes_asymetriques_et_choix_personnalise():
    p = prm(couts_ouverture_initiale=False)
    assert st.bornes_asymetriques(100, 0.02, 0.08, p) == pytest.approx((98, 108))
    choisir = lambda prix: (*st.bornes_asymetriques(prix, 0.02, 0.08, p), {"p_sortie": 0.3})
    e, evt = st.ouvrir("TVE", 0.466, 100.0, p, choisir)
    assert (e.pa, e.pb) == pytest.approx((98, 108)) and evt["proba_sortie"] == 0.3
    evt = st.pas(e, 97.0, 1, 0, 1e6, choisir)
    assert evt["raison"].startswith("sortie par le bas")
    assert (e.pa, e.pb) == pytest.approx((97 * 0.98, 97 * 1.08))
    assert e.valeur_nette(97 * 1.08 + 1) == pytest.approx(e.valeur_nette(97 * 1.08 + 1))


def test_drawdown():
    e, _ = st.ouvrir("x", 0.466, 100.0, prm(n_hors_plage=99))
    st.pas(e, 104, 1, 0, 1e6)
    v_haut = e.valeur_nette(104)
    st.pas(e, 90, 1, 0, 1e6)
    assert e.drawdown_max == pytest.approx(e.valeur_nette(90) / v_haut - 1)
    st.pas(e, 100, 1, 0, 1e6)
    assert e.drawdown_max == pytest.approx(e.valeur_nette(90) / v_haut - 1)


def test_reperes():
    assert st.hodl_sol(0.466, 100) == pytest.approx(46.6)
    assert st.staking(1, 100, 365, 0.052) == pytest.approx(105.2)
