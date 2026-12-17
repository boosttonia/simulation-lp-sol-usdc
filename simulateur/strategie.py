"""Moteur d'une stratégie LP : ouverture, frais, repositionnement, coûts.

Partagé par le backtest et la simulation en direct. Toutes les valeurs sont en USD (USDC).
Le choix des bornes est délégué à une fonction `choisir(prix) -> (pa, pb, info)` :
plage fixe symétrique par défaut, ou plage dynamique TVE (module tve).

Hypothèses :
- frais gagnés crédités en USDC « en attente », réinvestis à chaque repositionnement ;
- réserve (loyer) détenue en SOL hors position, récupérée puis réimmobilisée à chaque
  repositionnement (effet net nul) ;
- frais réseau déduits de la valeur de la stratégie.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

from . import clmm

Choix = Callable[[float], tuple[float, float, dict]]


@dataclass
class Parametres:
    largeur: float = 0.05
    n_hors_plage: int = 0
    frais_swap: float = 0.0004
    glissement: float = 0.001
    frais_reseau_sol: float = 0.00002
    tx_par_repositionnement: int = 3
    tx_ouverture: int = 2
    couts_ouverture_initiale: bool = True
    reserve_usd: float = 0.56
    aligner_sur_ticks: bool = True
    tick_spacing: int = 4
    dec_a: int = 9
    dec_b: int = 6

    @classmethod
    def depuis_config(cls, cfg: dict, largeur: float = 0.0, n: int | None = None,
                      facteur_glissement: float = 1.0) -> "Parametres":
        c, s, p = cfg["couts"], cfg["strategies"], cfg["pool"]
        return cls(
            largeur=largeur,
            n_hors_plage=s["n_pas_hors_plage"] if n is None else n,
            frais_swap=c["frais_swap"],
            glissement=c["glissement"] * facteur_glissement,
            frais_reseau_sol=c["frais_reseau_sol"],
            tx_par_repositionnement=c["tx_par_repositionnement"],
            tx_ouverture=c["tx_ouverture"],
            couts_ouverture_initiale=c["couts_ouverture_initiale"],
            reserve_usd=c["reserve_usd"],
            aligner_sur_ticks=s["aligner_sur_ticks"],
            tick_spacing=p["tick_spacing"],
            dec_a=p["decimales_a"],
            dec_b=p["decimales_b"],
        )

    @property
    def cout_swap(self) -> float:
        return self.frais_swap + self.glissement


@dataclass
class Etat:
    nom: str
    largeur: float
    n_hors_plage: int
    L: float = 0.0
    pa: float = 0.0
    pb: float = 0.0
    x_depot: float = 0.0           # SOL déposés à la dernière ouverture (référence PI)
    y_depot: float = 0.0
    reserve_sol: float = 0.0
    frais_en_attente: float = 0.0  # USD, réinvestis au prochain repositionnement
    frais_cumules: float = 0.0
    pi_realisee: float = 0.0       # PI cristallisée aux fermetures successives (USD)
    couts_cumules: float = 0.0
    nb_repositionnements: int = 0
    compteur_hors_plage: int = 0
    heures_dans_plage: float = 0.0
    heures_totales: float = 0.0
    capital_initial_usd: float = 0.0
    capital_sol: float = 0.0
    x_initial: float = 0.0         # répartition initiale (repère b), réserve incluse
    y_initial: float = 0.0
    valeur_max: float = 0.0
    drawdown_max: float = 0.0      # pire baisse depuis un sommet (fraction, ≤ 0)
    info: dict = field(default_factory=dict)   # dernière décision (TVE : ξ, β, u, P(sortie)…)
    params: dict = field(default_factory=dict)

    # --- Lecture -------------------------------------------------------------------------
    def dans_plage(self, p: float) -> bool:
        return self.pa <= p <= self.pb

    def valeur_position(self, p: float) -> float:
        return clmm.valeur_position(self.L, p, self.pa, self.pb)

    def valeur_nette(self, p: float) -> float:
        return self.valeur_position(p) + self.frais_en_attente + self.reserve_sol * p

    def pi_courante(self, p: float) -> float:
        return self.valeur_position(p) - (self.x_depot * p + self.y_depot)

    def pi_totale(self, p: float) -> float:
        return self.pi_realisee + self.pi_courante(p)

    def hodl_initial(self, p: float) -> float:
        return self.x_initial * p + self.y_initial

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Etat":
        return cls(**d)


def _p(etat: Etat) -> Parametres:
    return Parametres(**etat.params)


def aligner(pa: float, pb: float, prm: Parametres) -> tuple[float, float]:
    if prm.aligner_sur_ticks:
        return clmm.aligner_bornes(pa, pb, prm.tick_spacing, prm.dec_a, prm.dec_b)
    return pa, pb


def bornes(prix: float, prm: Parametres) -> tuple[float, float]:
    """Plage fixe symétrique ±largeur."""
    return aligner(*clmm.bornes_centrees(prix, prm.largeur), prm)


def bornes_asymetriques(prix: float, d_bas: float, d_haut: float, prm: Parametres) -> tuple[float, float]:
    return aligner(prix * (1 - d_bas), prix * (1 + d_haut), prm)


def choix_fixe(prm: Parametres) -> Choix:
    return lambda prix: (*bornes(prix, prm), {})


def _deployer(valeur: float, x_detenu: float, prix: float, pa: float, pb: float, prm: Parametres,
              n_tx: int, avec_couts: bool):
    """Coût de rééquilibrage vers la plage [pa, pb] et liquidité obtenue."""
    vu = clmm.valeur_unitaire(prix, pa, pb)
    xu, _ = clmm.montants(1.0, prix, pa, pb)
    x_cible = xu * valeur / vu
    montant_swap = abs(x_detenu - x_cible) * prix
    cout = 0.0
    if avec_couts:
        cout = montant_swap * prm.cout_swap + n_tx * prm.frais_reseau_sol * prix
    return (valeur - cout) / vu, cout


def ouvrir(nom: str, capital_sol: float, prix: float, prm: Parametres, choisir: Choix | None = None) -> tuple[Etat, dict]:
    """Ouvre une position à partir de `capital_sol` SOL (100 % SOL au départ)."""
    choisir = choisir or choix_fixe(prm)
    capital_usd = capital_sol * prix
    reserve_sol = prm.reserve_usd / prix
    pa, pb, info = choisir(prix)
    L, cout = _deployer(capital_usd - reserve_sol * prix, capital_sol - reserve_sol, prix, pa, pb, prm,
                        prm.tx_ouverture, prm.couts_ouverture_initiale)
    x, y = clmm.montants(L, prix, pa, pb)
    etat = Etat(
        nom=nom, largeur=prm.largeur, n_hors_plage=prm.n_hors_plage,
        L=L, pa=pa, pb=pb, x_depot=x, y_depot=y, reserve_sol=reserve_sol,
        couts_cumules=cout, capital_initial_usd=capital_usd, capital_sol=capital_sol,
        x_initial=x + reserve_sol, y_initial=y, info=info, params=asdict(prm),
    )
    etat.valeur_max = etat.valeur_nette(prix)
    return etat, _evenement(etat, prix, "ouverture", None, None, cout, "ouverture initiale")


def repositionner(etat: Etat, prix: float, choisir: Choix | None = None, raison: str = "") -> dict:
    """Ferme, collecte les frais, rééquilibre et rouvre une nouvelle plage autour de `prix`."""
    prm = _p(etat)
    choisir = choisir or choix_fixe(prm)
    ancienne = (etat.pa, etat.pb)
    x, y = clmm.montants(etat.L, prix, etat.pa, etat.pb)
    etat.pi_realisee += etat.pi_courante(prix)
    y += etat.frais_en_attente          # frais réinvestis
    etat.frais_en_attente = 0.0
    pa, pb, info = choisir(prix)
    L, cout = _deployer(x * prix + y, x, prix, pa, pb, prm, prm.tx_par_repositionnement, True)
    etat.pa, etat.pb, etat.L, etat.info = pa, pb, L, info
    etat.x_depot, etat.y_depot = clmm.montants(L, prix, pa, pb)
    etat.couts_cumules += cout
    etat.nb_repositionnements += 1
    etat.compteur_hors_plage = 0
    return _evenement(etat, prix, "repositionnement", *ancienne, cout, raison)


def fraction_dans_plage(pa: float, pb: float, haut: float, bas: float) -> float:
    """Part estimée de l'intervalle passée dans la plage, d'après le plus haut et le plus bas :
    recouvrement de [bas, haut] avec [pa, pb] (temps supposé réparti uniformément sur l'étendue)."""
    if haut <= bas:
        return 1.0 if pa <= haut <= pb else 0.0
    return max(0.0, min(haut, pb) - max(bas, pa)) / (haut - bas)


def pas(etat: Etat, prix: float, dt_heures: float, frais_pool_lp_usd: float, L_active: float,
        choisir: Choix | None = None, haut: float | None = None, bas: float | None = None) -> dict | None:
    """Avance d'un pas.

    frais_pool_lp_usd : frais revenant aux LP de tout le pool pendant l'intervalle (USD).
    L_active : liquidité active du pool (unités humaines), hors position simulée.
    haut / bas : extrêmes du prix sur l'intervalle (facultatifs). S'ils sont fournis, les frais sont
    crédités au prorata du temps estimé dans la plage ; sinon, tout l'intervalle compte si le prix
    final est dans la plage.
    Retourne l'événement de repositionnement éventuel.
    """
    etat.heures_totales += dt_heures
    evt = None
    if haut is not None and bas is not None:
        frac = fraction_dans_plage(etat.pa, etat.pb, max(haut, prix), min(bas, prix))
    else:
        frac = 1.0 if etat.dans_plage(prix) else 0.0
    if frac > 0:
        gain = frais_pool_lp_usd * clmm.part_des_frais(etat.L, L_active) * frac
        etat.frais_en_attente += gain
        etat.frais_cumules += gain
        etat.heures_dans_plage += dt_heures * frac
    if etat.dans_plage(prix):
        etat.compteur_hors_plage = 0
    else:
        etat.compteur_hors_plage += 1
        if etat.compteur_hors_plage > etat.n_hors_plage:
            sens = "haut" if prix > etat.pb else "bas"
            n = etat.compteur_hors_plage
            evt = repositionner(etat, prix, choisir, f"sortie par le {sens} ({n} pas hors plage)")
    v = etat.valeur_nette(prix)
    etat.valeur_max = max(etat.valeur_max, v)
    if etat.valeur_max > 0:
        etat.drawdown_max = min(etat.drawdown_max, v / etat.valeur_max - 1)
    return evt


def _evenement(etat: Etat, prix: float, type_: str, anc_basse, anc_haute, cout: float, raison: str) -> dict:
    return {
        "type": type_,
        "raison": raison,
        "prix": prix,
        "strategie": etat.nom,
        "ancienne_borne_basse": anc_basse,
        "ancienne_borne_haute": anc_haute,
        "nouvelle_borne_basse": etat.pa,
        "nouvelle_borne_haute": etat.pb,
        "proba_sortie": etat.info.get("p_sortie"),
        "frais_cumules": etat.frais_cumules,
        "perte_impermanente": etat.pi_totale(prix),
        "cout": cout,
        "couts_cumules": etat.couts_cumules,
        "valeur_nette": etat.valeur_nette(prix),
    }


def hodl_sol(capital_sol: float, prix: float) -> float:
    return capital_sol * prix


def staking(capital_sol: float, prix: float, jours: float, taux_annuel: float) -> float:
    return capital_sol * (1 + taux_annuel) ** (jours / 365) * prix
