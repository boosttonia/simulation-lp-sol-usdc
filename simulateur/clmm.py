"""Formules de liquidité concentrée (type Uniswap v3 / Orca Whirlpool).

Convention : token A = SOL (x), token B = USDC (y), prix p = USDC par SOL,
montants et liquidité L en unités « humaines » (SOL, USDC, √(SOL·USDC)).
La liquidité « brute » de la chaîne (unités de base) vaut L × 10^((déc_A + déc_B) / 2).
"""
from __future__ import annotations

import math

BASE_TICK = 1.0001


# --- Montants et valeur -------------------------------------------------------

def montants(L: float, p: float, pa: float, pb: float) -> tuple[float, float]:
    """Quantités (SOL, USDC) détenues par une liquidité L sur la plage [pa, pb] au prix p."""
    if not 0 < pa < pb:
        raise ValueError("bornes invalides")
    sp, sa, sb = math.sqrt(p), math.sqrt(pa), math.sqrt(pb)
    if p <= pa:      # sous la plage : 100 % SOL
        return L * (1 / sa - 1 / sb), 0.0
    if p >= pb:      # au-dessus : 100 % USDC
        return 0.0, L * (sb - sa)
    return L * (1 / sp - 1 / sb), L * (sp - sa)


def valeur_unitaire(p: float, pa: float, pb: float) -> float:
    """Valeur en USDC d'une unité de liquidité (L = 1) au prix p."""
    x, y = montants(1.0, p, pa, pb)
    return x * p + y


def valeur_position(L: float, p: float, pa: float, pb: float) -> float:
    return L * valeur_unitaire(p, pa, pb)


def liquidite_depuis_valeur(valeur: float, p: float, pa: float, pb: float) -> float:
    """Liquidité obtenue en déposant `valeur` USDC (répartie au bon ratio) sur [pa, pb]."""
    return valeur / valeur_unitaire(p, pa, pb)


def liquidite_depuis_montants(x: float, y: float, p: float, pa: float, pb: float) -> float:
    """Liquidité maximale déposable avec x SOL et y USDC (le token en excès reste à côté)."""
    sp, sa, sb = math.sqrt(p), math.sqrt(pa), math.sqrt(pb)
    if p <= pa:
        return x / (1 / sa - 1 / sb)
    if p >= pb:
        return y / (sb - sa)
    lx = x / (1 / sp - 1 / sb)
    ly = y / (sp - sa)
    return min(lx, ly)


# --- Perte impermanente ---------------------------------------------------------

def perte_impermanente(p0: float, p: float, pa: float, pb: float) -> float:
    """PI relative (≤ 0) d'une position ouverte à p0 sur [pa, pb], évaluée à p,
    par rapport à la simple détention des tokens déposés : V_lp / V_hold - 1."""
    x0, y0 = montants(1.0, p0, pa, pb)
    v_hold = x0 * p + y0
    return valeur_unitaire(p, pa, pb) / v_hold - 1


def perte_impermanente_plage_complete(k: float) -> float:
    """Formule classique (plage complète, Uniswap v2) pour un rapport de prix k = p / p0."""
    return 2 * math.sqrt(k) / (1 + k) - 1


# --- Ticks et unités brutes -------------------------------------------------------

def _echelle(dec_a: int, dec_b: int) -> float:
    return 10 ** (dec_b - dec_a)


def prix_vers_tick(p: float, dec_a: int = 9, dec_b: int = 6) -> float:
    return math.log(p * _echelle(dec_a, dec_b)) / math.log(BASE_TICK)


def tick_vers_prix(tick: int, dec_a: int = 9, dec_b: int = 6) -> float:
    return BASE_TICK ** tick / _echelle(dec_a, dec_b)


def aligner_bornes(pa: float, pb: float, tick_spacing: int, dec_a: int = 9, dec_b: int = 6) -> tuple[float, float]:
    """Arrondit pa vers le bas et pb vers le haut sur des ticks multiples de tick_spacing."""
    ta = math.floor(prix_vers_tick(pa, dec_a, dec_b) / tick_spacing) * tick_spacing
    tb = math.ceil(prix_vers_tick(pb, dec_a, dec_b) / tick_spacing) * tick_spacing
    if tb <= ta:
        tb = ta + tick_spacing
    return tick_vers_prix(ta, dec_a, dec_b), tick_vers_prix(tb, dec_a, dec_b)


def facteur_liquidite_brute(dec_a: int = 9, dec_b: int = 6) -> float:
    return 10 ** ((dec_a + dec_b) / 2)


def liquidite_humaine(L_brute: float, dec_a: int = 9, dec_b: int = 6) -> float:
    return L_brute / facteur_liquidite_brute(dec_a, dec_b)


def prix_depuis_sqrt_price_x64(sqrt_price_x64: int, dec_a: int = 9, dec_b: int = 6) -> float:
    return (sqrt_price_x64 / 2 ** 64) ** 2 / _echelle(dec_a, dec_b)


# --- Frais ----------------------------------------------------------------------------

def part_des_frais(L_position: float, L_active_pool: float) -> float:
    """Part des frais revenant à la position : L_pos / (L_active + L_pos)."""
    return L_position / (L_active_pool + L_position)


def bornes_centrees(p: float, largeur: float) -> tuple[float, float]:
    return p * (1 - largeur), p * (1 + largeur)
