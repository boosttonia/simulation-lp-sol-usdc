"""Lecture de la configuration (config.yaml à la racine du projet)."""
from __future__ import annotations

from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent.parent
DONNEES = RACINE / "data"


def charger_config(chemin: Path | str | None = None) -> dict:
    chemin = Path(chemin) if chemin else RACINE / "config.yaml"
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def libelle(largeur: float, n: int | None = None, n_defaut: int | None = None) -> str:
    """Nom lisible d'une stratégie fixe : « ±5 % » ou « ±5 % N=3 »."""
    txt = f"±{largeur * 100:g} %"
    if n is not None and n != n_defaut:
        txt += f" N={n}"
    return txt


def libelle_tve(horizon_h: float, suffixe: str = "") -> str:
    return f"TVE {horizon_h:g} h{suffixe}"
