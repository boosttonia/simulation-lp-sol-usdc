"""Plage dynamique par la théorie des valeurs extrêmes (TVE).

1. Excursions : pour chaque instant de départ t de la fenêtre glissante, on mesure sur l'horizon h
   la plus forte hausse  M+ = max_k ln(S_{t+k}/S_t)  et la plus forte baisse  M- = max_k -ln(S_{t+k}/S_t).
   (C'est le maximum du chemin qui compte : la plage est quittée dès que le prix la touche.)
2. Filtre de régime : on ne garde que les départs dont la volatilité récente ressemble à l'actuelle.
3. Peaks over threshold : seuil u = quantile (95 %) des excursions |r| ; loi de Pareto généralisée
   ajustée séparément sur les dépassements des hausses et des baisses :
       P(M > x) ≈ p_u × [1 + ξ (x − u) / β]^(−1/ξ)   pour x > u,   empirique en dessous.
4. Choix des bornes (asymétriques) qui maximisent l'espérance nette sur l'horizon :
       frais attendus − P(sortie haut) × (coût + PI à la borne haute) − P(sortie bas) × (coût + PI basse),
   ces deux derniers termes étant multipliés par le nombre de sorties attendu / P(sortie) quand une plage
   étroite risque d'être quittée plusieurs fois sur l'horizon.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import genpareto

from . import strategie as stg

XI_MIN, XI_MAX = -0.5, 1.0


# --- Ajustement GPD ------------------------------------------------------------------------

def ajuster_gpd(exces: np.ndarray) -> tuple[float, float]:
    """(ξ, β) par maximum de vraisemblance (scipy), loc = 0. Repli exponentiel si trop peu de points."""
    exces = np.asarray(exces, dtype=float)
    exces = exces[exces > 0]
    if len(exces) < 15:
        return 0.0, float(exces.mean()) if len(exces) else 1e-3
    m, v = exces.mean(), exces.var()
    xi0 = float(np.clip(0.5 * (1 - m * m / v), XI_MIN, XI_MAX)) if v > 0 else 0.0   # moments : point de départ
    try:
        xi, _, beta = genpareto.fit(exces, xi0, floc=0, scale=max(m * (1 - xi0), 1e-6))
    except Exception:  # noqa: BLE001
        xi, beta = xi0, m * (1 - xi0)
    xi = float(np.clip(xi, XI_MIN, XI_MAX))
    return xi, float(max(beta, 1e-9))


def survie_gpd(y, xi: float, beta: float):
    """P(Y > y) pour une GPD(ξ, β), y ≥ 0."""
    y = np.maximum(np.asarray(y, dtype=float), 0)
    if abs(xi) < 1e-6:
        return np.exp(-y / beta)
    base = 1 + xi * y / beta
    return np.where(base > 0, np.power(np.maximum(base, 1e-300), -1 / xi), 0.0)


@dataclass
class Queue:
    """Loi d'une excursion (hausses ou baisses) : empirique sous u, GPD au-delà."""
    u: float
    xi: float
    beta: float
    p_u: float
    n_exces: int
    echantillon: np.ndarray = field(repr=False)   # excursions triées

    def survie(self, x):
        x = np.asarray(x, dtype=float)
        emp = 1 - np.searchsorted(self.echantillon, x, side="right") / len(self.echantillon)
        gpd = self.p_u * survie_gpd(x - self.u, self.xi, self.beta)
        return np.where(x <= self.u, emp, gpd)


def queue_depuis(excursions: np.ndarray, u: float) -> Queue:
    ex = np.sort(np.asarray(excursions, dtype=float))
    exces = ex[ex > u] - u
    xi, beta = ajuster_gpd(exces)
    return Queue(u=u, xi=xi, beta=beta, p_u=len(exces) / len(ex), n_exces=len(exces), echantillon=ex)


# --- Excursions et régime ---------------------------------------------------------------------

def excursions(logp: np.ndarray, pas_horizon: int, departs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plus forte hausse et plus forte baisse (log) sur `pas_horizon` pas à partir de chaque départ."""
    fen = sliding_window_view(logp, pas_horizon + 1)[departs]
    rel = fen - fen[:, :1]
    return rel.max(axis=1), -rel.min(axis=1)


def volatilite_glissante(logp: np.ndarray, pas_vol: int) -> np.ndarray:
    """Écart-type des rendements sur les `pas_vol` pas précédant chaque instant (NaN au début)."""
    r = np.diff(logp, prepend=logp[0])
    c1 = np.concatenate([[0.0], np.cumsum(r)])
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])
    out = np.full(len(logp), np.nan)
    i = np.arange(pas_vol, len(logp) + 1)
    m = (c1[i] - c1[i - pas_vol]) / pas_vol
    out[i - 1] = np.sqrt(np.maximum((c2[i] - c2[i - pas_vol]) / pas_vol - m * m, 0))
    return out


@dataclass
class ModeleTVE:
    horizon_h: float
    seuil_quantile: float
    u: float
    haut: Queue
    bas: Queue
    sigma_actuelle: float          # vol des rendements par pas sur la fenêtre « récente »
    sigma_h: float                 # même chose ramenée à 1 h
    n_echantillons: int
    regime_filtre: bool

    def p_haut(self, x):
        return self.haut.survie(x)

    def p_bas(self, x):
        return self.bas.survie(x)

    def resume(self) -> dict:
        return {"horizon_h": self.horizon_h, "u": self.u, "seuil_quantile": self.seuil_quantile,
                "xi_haut": self.haut.xi, "beta_haut": self.haut.beta, "p_u_haut": self.haut.p_u,
                "xi_bas": self.bas.xi, "beta_bas": self.bas.beta, "p_u_bas": self.bas.p_u,
                "n_echantillons": self.n_echantillons, "regime_filtre": self.regime_filtre,
                "sigma_h": self.sigma_h}


def calibrer(logp: np.ndarray, pas_par_heure: float, horizon_h: float, seuil_quantile: float = 0.95,
             pas_departs: int = 1, regime: dict | None = None) -> ModeleTVE:
    """Calibre le modèle sur tout `logp` (la fenêtre glissante, déjà découpée), fin = maintenant."""
    H = max(1, int(round(horizon_h * pas_par_heure)))
    if len(logp) < H + 50:
        raise ValueError("historique trop court pour la TVE")
    departs = np.arange(0, len(logp) - H, max(1, pas_departs))
    up, dn = excursions(logp, H, departs)
    regime = regime or {}
    pas_vol = max(4, int(round(regime.get("vol_heures", 24) * pas_par_heure)))
    vol = volatilite_glissante(logp, pas_vol)
    sigma_now = float(vol[-1]) if not math.isnan(vol[-1]) else float(np.nanstd(np.diff(logp)))
    filtre = False
    if regime.get("actif", False) and sigma_now > 0:
        v = vol[departs]
        f = regime.get("facteur", 1.5)
        garde = (v >= sigma_now / f) & (v <= sigma_now * f)
        if garde.sum() >= regime.get("min_echantillons", 300):
            up, dn, filtre = up[garde], dn[garde], True
    u = float(np.quantile(np.concatenate([up, dn]), seuil_quantile))
    return ModeleTVE(horizon_h=horizon_h, seuil_quantile=seuil_quantile, u=u,
                     haut=queue_depuis(up, u), bas=queue_depuis(dn, u),
                     sigma_actuelle=sigma_now, sigma_h=sigma_now * math.sqrt(pas_par_heure),
                     n_echantillons=len(up), regime_filtre=filtre)


# --- Choix des bornes ---------------------------------------------------------------------------

def grille_largeurs(cfg_tve: dict) -> np.ndarray:
    n = int(round((cfg_tve["largeur_max"] - cfg_tve["largeur_min"]) / cfg_tve["pas_largeur"])) + 1
    return np.round(cfg_tve["largeur_min"] + np.arange(n) * cfg_tve["pas_largeur"], 6)


def evaluer(modele: ModeleTVE, prix: float, valeur: float, frais_lp_heure: float, L_active: float,
            prm: stg.Parametres, grille: np.ndarray) -> dict:
    """Espérance nette sur l'horizon pour toutes les paires (d_bas, d_haut) de la grille."""
    d_bas, d_haut = grille[:, None], grille[None, :]
    x_haut, x_bas = np.log1p(grille), -np.log1p(-grille)
    ph, pb_ = modele.p_haut(x_haut)[None, :], modele.p_bas(x_bas)[:, None]
    p_sortie = np.minimum(ph + pb_, 1.0)

    pa, pb = prix * (1 - d_bas), prix * (1 + d_haut)
    sp, sa, sb = math.sqrt(prix), np.sqrt(pa), np.sqrt(pb)
    vu = 2 * sp - prix / sb - sa                     # valeur d'une unité de L au prix actuel
    L = valeur / vu
    x0, y0 = L * (1 / sp - 1 / sb), L * (sp - sa)    # tokens déposés
    pi_haut = L * (sb - sa) - (x0 * pb + y0)         # PI (≤ 0) si le prix touche la borne haute
    pi_bas = L * (1 / sa - 1 / sb) * pa - (x0 * pa + y0)

    taux = frais_lp_heure * L / (L_active + L)       # frais/heure dans la plage
    temps = modele.horizon_h * (1 - p_sortie / 2)    # temps attendu dans la plage (sortie uniforme sur h)
    frais = taux * temps
    c = 0.5 * valeur * prm.cout_swap + prm.tx_par_repositionnement * prm.frais_reseau_sol * prix
    # Nombre de sorties attendu sur l'horizon : au moins P(sortie) ; pour une plage étroite, le prix
    # peut en sortir plusieurs fois (temps moyen de sortie d'une marche aléatoire = x_bas·x_haut / σ²).
    sorties_brownien = modele.horizon_h * modele.sigma_h ** 2 / (x_bas[:, None] * x_haut[None, :])
    n_sorties = p_sortie * np.maximum(1.0, sorties_brownien)
    poids = np.divide(n_sorties, np.maximum(ph + pb_, 1e-12))
    cout = poids * (ph * (c - pi_haut) + pb_ * (c - pi_bas))
    return {"esperance": frais - cout, "frais": frais, "cout": cout, "p_sortie": p_sortie, "n_sorties": n_sorties,
            "p_haut": np.broadcast_to(ph, p_sortie.shape), "p_bas": np.broadcast_to(pb_, p_sortie.shape)}


def choisir_bornes(modele: ModeleTVE, prix: float, valeur: float, frais_lp_heure: float, L_active: float,
                   prm: stg.Parametres, grille: np.ndarray) -> tuple[float, float, dict]:
    ev = evaluer(modele, prix, valeur, frais_lp_heure, L_active, prm, grille)
    i, j = np.unravel_index(int(np.argmax(ev["esperance"])), ev["esperance"].shape)
    d_bas, d_haut = float(grille[i]), float(grille[j])
    pa, pb = stg.bornes_asymetriques(prix, d_bas, d_haut, prm)
    info = {**modele.resume(), "d_bas": d_bas, "d_haut": d_haut,
            "p_sortie": float(ev["p_sortie"][i, j]), "p_sortie_haut": float(ev["p_haut"][i, j]),
            "p_sortie_bas": float(ev["p_bas"][i, j]), "n_sorties_attendu": float(ev["n_sorties"][i, j]),
            "frais_attendus": float(ev["frais"][i, j]),
            "cout_attendu": float(ev["cout"][i, j]), "esperance_nette": float(ev["esperance"][i, j])}
    return pa, pb, info


def p_sortie_plage(modele: ModeleTVE, prix: float, pa: float, pb: float) -> dict:
    """Probabilité de sortie d'une plage existante sur l'horizon, depuis le prix actuel."""
    if not pa < prix < pb:
        return {"p_sortie": 1.0, "p_sortie_haut": float(prix >= pb), "p_sortie_bas": float(prix <= pa)}
    ph = float(modele.p_haut(math.log(pb / prix)))
    pbas = float(modele.p_bas(math.log(prix / pa)))
    return {"p_sortie": min(1.0, ph + pbas), "p_sortie_haut": ph, "p_sortie_bas": pbas}


# --- Pilote (recalibrage périodique sur une série) -----------------------------------------------

class Calibrateur:
    """Calibre la TVE sur une série de prix et met les modèles en cache par instant de recalibrage."""

    def __init__(self, temps_s: np.ndarray, prix: np.ndarray, cfg_tve: dict):
        self.t = np.asarray(temps_s, dtype=float)
        self.logp = np.log(np.asarray(prix, dtype=float))
        self.cfg = cfg_tve
        dt = float(np.median(np.diff(self.t)))
        self.pas_par_heure = 3600 / dt
        self.cache: dict = {}

    def modele(self, i: int, horizon_h: float, seuil: float | None = None, fenetre_j: float | None = None):
        """Modèle valable à l'instant i (dernier recalibrage ≤ i)."""
        c = self.cfg
        seuil = seuil or c["seuil_quantile"]
        fenetre_j = fenetre_j or c["fenetre_jours"]
        pas_recal = max(1, int(round(c["recalibrage_h"] * self.pas_par_heure)))
        i_cal = (i // pas_recal) * pas_recal
        cle = (horizon_h, seuil, fenetre_j, i_cal)
        if cle not in self.cache:
            debut = max(0, i_cal + 1 - int(fenetre_j * 24 * self.pas_par_heure))
            self.cache[cle] = calibrer(
                self.logp[debut:i_cal + 1], self.pas_par_heure, horizon_h, seuil,
                max(1, int(round(c.get("pas_departs_h", 1) * self.pas_par_heure))), c.get("regime"))
        return self.cache[cle]


def courbes_survie(modele: ModeleTVE, x_max: float = 0.25, n: int = 120) -> dict:
    """Données pour le graphique des queues : survie empirique et GPD, hausses et baisses."""
    x = np.linspace(0, x_max, n)
    sortie = {"x": x.tolist()}
    for nom, q in (("haut", modele.haut), ("bas", modele.bas)):
        emp = 1 - np.searchsorted(q.echantillon, x, side="right") / len(q.echantillon)
        sortie[f"emp_{nom}"] = emp.tolist()
        sortie[f"modele_{nom}"] = q.survie(x).tolist()
    return sortie


def info_serialisable(info: dict) -> dict:
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in info.items()}


__all__ = ["ajuster_gpd", "survie_gpd", "calibrer", "choisir_bornes", "evaluer", "p_sortie_plage",
           "Calibrateur", "courbes_survie", "ModeleTVE", "Queue", "asdict"]
