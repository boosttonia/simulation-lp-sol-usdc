"""Pilote automatique : une 7e stratégie qui suit la meilleure des autres.

À chaque révision (toutes les `revision_h` heures), le pilote compare la performance récente des
stratégies de base sur les `fenetre_jours` derniers jours (rapport des valeurs nettes). Si une autre
stratégie fait mieux que celle qu'il suit d'au moins `marge` (en points de rendement), il bascule :
il ferme sa position et la rouvre avec la règle de plage de la nouvelle meneuse, en payant les coûts
d'un repositionnement. Entre deux révisions, il se comporte exactement comme la stratégie suivie.

Le pilote n'utilise que le passé : son résultat en backtest est donc « hors échantillon » par construction.
"""
from __future__ import annotations

from dataclasses import asdict

from . import strategie as st


def performances(actuelles: dict[str, float], reference: dict[str, float]) -> dict[str, float]:
    """Rendement de chaque stratégie depuis la référence (valeurs nettes)."""
    return {n: actuelles[n] / reference[n] - 1 for n in actuelles if reference.get(n)}


def choisir_meneuse(perf: dict[str, float], suivie: str, marge: float) -> str:
    """Stratégie à suivre : la meilleure, si elle bat la stratégie suivie d'au moins `marge`."""
    if not perf:
        return suivie
    meilleure = max(perf, key=perf.get)
    if meilleure == suivie or suivie not in perf:
        return meilleure
    return meilleure if perf[meilleure] - perf[suivie] > marge else suivie


def basculer(etat: st.Etat, prm: st.Parametres, prix: float, choisir: st.Choix | None,
             ancienne: str, nouvelle: str, perf: dict[str, float]) -> dict:
    """Adopte la règle de plage de `nouvelle` et repositionne immédiatement (coûts payés)."""
    etat.params = asdict(prm)
    etat.largeur, etat.n_hors_plage = prm.largeur, prm.n_hors_plage
    raison = (f"bascule {ancienne} → {nouvelle} "
              f"({perf.get(nouvelle, 0) * 100:+.2f} % contre {perf.get(ancienne, 0) * 100:+.2f} % sur la fenêtre)")
    evt = st.repositionner(etat, prix, choisir, raison)
    evt["type"] = "bascule"
    return evt
