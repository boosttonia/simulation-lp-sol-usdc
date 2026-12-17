import math

import pytest

from simulateur import clmm


def test_exemple_uniswap_v3_liquidite_depuis_montants():
    """Cas connu (Uniswap V3 Development Book) : prix 5000, plage 4545–5500,
    1 ETH et 5000 USDC → L_x ≈ 1519,437 ; L_y ≈ 1517,882 ; L = min."""
    p, pa, pb = 5000, 4545, 5500
    sp, sa, sb = map(math.sqrt, (p, pa, pb))
    lx = 1 / (1 / sp - 1 / sb)
    ly = 5000 / (sp - sa)
    assert lx == pytest.approx(1519.437, rel=1e-5)
    assert ly == pytest.approx(1517.882, rel=1e-5)
    assert clmm.liquidite_depuis_montants(1, 5000, p, pa, pb) == pytest.approx(ly)


def test_montants_aux_bornes():
    L, pa, pb = 100.0, 90.0, 110.0
    x, y = clmm.montants(L, 80, pa, pb)          # sous la plage : 100 % SOL
    assert y == 0 and x == pytest.approx(L * (1 / math.sqrt(pa) - 1 / math.sqrt(pb)))
    x, y = clmm.montants(L, 120, pa, pb)         # au-dessus : 100 % USDC
    assert x == 0 and y == pytest.approx(L * (math.sqrt(pb) - math.sqrt(pa)))
    # continuité aux bornes
    assert clmm.montants(L, pa, pa, pb)[0] == pytest.approx(clmm.montants(L, pa + 1e-9, pa, pb)[0])
    assert clmm.montants(L, pb, pa, pb)[1] == pytest.approx(clmm.montants(L, pb - 1e-9, pa, pb)[1])


def test_aller_retour_valeur_liquidite():
    p, pa, pb = 53.6, 50.9, 56.3
    L = clmm.liquidite_depuis_valeur(25.0, p, pa, pb)
    assert clmm.valeur_position(L, p, pa, pb) == pytest.approx(25.0)
    x, y = clmm.montants(L, p, pa, pb)
    assert clmm.liquidite_depuis_montants(x, y, p, pa, pb) == pytest.approx(L)


@pytest.mark.parametrize("k, attendu", [(1, 0.0), (1.25, -0.006192), (2, -0.057191), (4, -0.2), (0.5, -0.057191)])
def test_pi_plage_complete_valeurs_connues(k, attendu):
    assert clmm.perte_impermanente_plage_complete(k) == pytest.approx(attendu, abs=1e-6)


@pytest.mark.parametrize("k", [0.25, 0.5, 0.8, 1.0, 1.5, 4.0])
def test_pi_concentree_tend_vers_plage_complete(k):
    p0 = 100.0
    pi = clmm.perte_impermanente(p0, p0 * k, p0 / 1e8, p0 * 1e8)
    assert pi == pytest.approx(clmm.perte_impermanente_plage_complete(k), abs=1e-3)


@pytest.mark.parametrize("k", [0.95, 0.98, 1.02, 1.05])
def test_pi_concentree_forme_fermee(k):
    """Dans la plage : PI = (2√k − 1 − k) / (1 + k − √(pa/p0) − k·√(p0/pb))."""
    p0, pa, pb = 100.0, 94.0, 106.0
    attendu = (2 * math.sqrt(k) - 1 - k) / (1 + k - math.sqrt(pa / p0) - k * math.sqrt(p0 / pb))
    assert clmm.perte_impermanente(p0, p0 * k, pa, pb) == pytest.approx(attendu, rel=1e-9)


def test_pi_concentree_plus_forte_que_plage_complete():
    p0 = 100.0
    pi_conc = clmm.perte_impermanente(p0, 104, 95, 105)
    assert pi_conc < clmm.perte_impermanente_plage_complete(1.04) < 0


def test_pi_hors_plage_figee_en_tokens():
    """Hors plage la position est 100 % SOL : sa valeur suit le prix linéairement."""
    pa, pb = 95.0, 105.0
    v80 = clmm.valeur_position(1.0, 80, pa, pb)
    v90 = clmm.valeur_position(1.0, 90, pa, pb)
    assert v90 / v80 == pytest.approx(90 / 80)


def test_prix_depuis_sqrt_price_orca():
    # relevé réel du pool : sqrtPrice 4270242670685723779 ↔ prix ≈ 53,5878
    assert clmm.prix_depuis_sqrt_price_x64(4270242670685723779) == pytest.approx(53.5878, rel=1e-5)


def test_ticks_et_alignement():
    p = 53.5878
    t = clmm.prix_vers_tick(p)
    assert t == pytest.approx(-29266, abs=1)
    assert clmm.tick_vers_prix(-29266) == pytest.approx(p, rel=1e-4)
    pa, pb = clmm.aligner_bornes(p * 0.95, p * 1.05, 4)
    assert pa <= p * 0.95 and pb >= p * 1.05
    for b in (pa, pb):
        assert round(clmm.prix_vers_tick(b)) % 4 == 0


def test_liquidite_brute():
    assert clmm.facteur_liquidite_brute(9, 6) == pytest.approx(10 ** 7.5)
    # 1 SOL au prix 100 sur plage complète ~ L humaine 10 → brute 10 × 10^7,5
    assert clmm.liquidite_humaine(10 * 10 ** 7.5) == pytest.approx(10)


def test_part_des_frais():
    assert clmm.part_des_frais(1, 99) == pytest.approx(0.01)
    assert clmm.part_des_frais(0, 99) == 0
