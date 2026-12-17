"""Backtest (180 j au pas de 15 min), optimisation walk-forward et test de robustesse.

Usage : python -m simulateur.backtest [--rapide]
Résultats écrits dans data/backtest/ :
- resume.csv, series.csv, journal.csv, reperes.csv : stratégies par défaut sur toute la période ;
- optimisation.csv : toutes les combinaisons sur toute la période (EN échantillon) ;
- walk_forward.csv : calibrage sur 60 j → test sur les 30 j suivants (HORS échantillon) ;
- robustesse.csv : frais du pool -30 %, glissement ×2 ;
- meta.json : période, calage des frais, durées.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import donnees, pilote, tve
from . import strategie as stg
from .config import DONNEES, charger_config, libelle, libelle_tve

DOSSIER = DONNEES / "backtest"
HISTORIQUE = DONNEES / "historique_15m.csv"


# --- Marché : prix + modèle de frais -----------------------------------------------------------

@dataclass
class Marche:
    dates: list
    t: np.ndarray            # secondes
    prix: np.ndarray
    haut: np.ndarray         # plus haut / plus bas de chaque bougie
    bas: np.ndarray
    frais_pas: np.ndarray    # frais LP de tout le pool sur l'intervalle (i-1, i]
    frais_h: np.ndarray      # frais LP de tout le pool par heure à l'instant i
    L_active: float
    calage: dict
    cal_tve: tve.Calibrateur


def calibrer_frais(cfg: dict, serie, pool: dict | None) -> dict:
    """Frais journaliers revenant aux LP et liquidité active de référence (cf. README)."""
    bt = cfg["backtest"]
    part_lp = 1 - cfg["pool"]["part_protocole"]
    source_frais = "config"
    frais_jour = bt["frais_journaliers_usd"]
    if not frais_jour:
        if not pool:
            raise RuntimeError("API Orca indisponible : renseigne backtest.frais_journaliers_usd")
        if pool["frais_30j"]:
            frais_jour, source_frais = pool["frais_30j"] / 30, "Orca moyenne 30 j"
        else:
            frais_jour, source_frais = pool["frais_24h"], "Orca 24 h"
    L_active, source_L = bt["liquidite_active"], "config"
    if not L_active:
        historique = _liquidites_relevees()
        if len(historique) >= 96:
            L_active, source_L = statistics.median(historique), f"médiane de {len(historique)} relevés en direct"
        elif pool:
            L_active, source_L = pool["liquidite"], "Orca (instantané)"
        else:
            raise RuntimeError("API Orca indisponible : renseigne backtest.liquidite_active")
    fin = serie[-1][0].timestamp()
    prix_30j = [b[1] for b in serie if fin - b[0].timestamp() <= 30 * 86400]
    return {"frais_jour_total_usd": frais_jour, "frais_jour_lp_usd": frais_jour * part_lp, "part_lp": part_lp,
            "source_frais": source_frais, "liquidite_active": L_active, "source_liquidite": source_L,
            "prix_ref": sum(prix_30j) / len(prix_30j), "modele_frais": bt["modele_frais"]}


def _liquidites_relevees() -> list[float]:
    f = DONNEES / "releves.csv"
    if not f.exists():
        return []
    with open(f, encoding="utf-8") as fh:
        return [float(r["liquidite"]) for r in csv.DictReader(fh) if r.get("liquidite")]


def construire_marche(cfg: dict, serie, calage: dict, facteur_frais: float = 1.0,
                      cal_tve: tve.Calibrateur | None = None) -> Marche:
    dates = [b[0] for b in serie]
    t = np.array([d.timestamp() for d in dates])
    prix = np.array([b[1] for b in serie])
    haut = np.array([b[2] if len(b) > 2 else b[1] for b in serie])
    bas = np.array([b[3] if len(b) > 3 else b[1] for b in serie])
    pas_h = 3600 / float(np.median(np.diff(t)))
    base_h = calage["frais_jour_lp_usd"] / 24 * facteur_frais
    frais_h = base_h * np.sqrt(prix / calage["prix_ref"])          # rendement/TVL constant
    if calage["modele_frais"] == "volatilite":                      # plus de volume quand ça bouge
        vol = tve.volatilite_glissante(np.log(prix), max(4, int(24 * pas_h)))
        fv = vol / np.nanmean(vol)
        frais_h = frais_h * np.clip(np.nan_to_num(fv, nan=1.0), 0.25, 4.0)
    dt_h = np.diff(t, prepend=t[0]) / 3600
    cal_tve = cal_tve or tve.Calibrateur(t, prix, cfg["tve"])
    return Marche(dates, t, prix, haut, bas, frais_h * dt_h, frais_h, calage["liquidite_active"], calage, cal_tve)


# --- Stratégies ------------------------------------------------------------------------------------

def spec_fixe(largeur: float, n: int, nom: str | None = None) -> dict:
    return {"type": "fixe", "nom": nom or libelle(largeur, n), "largeur": largeur, "n": n}


def spec_tve(h: float, n: int, seuil: float, fenetre: float, nom: str | None = None) -> dict:
    return {"type": "tve", "nom": nom or libelle_tve(h, f" N={n} u={seuil:g} W={fenetre:g}j"),
            "horizon": h, "n": n, "seuil": seuil, "fenetre": fenetre}


def strategies_defaut(cfg: dict) -> list[dict]:
    n = cfg["strategies"]["n_pas_hors_plage"]
    t = cfg["tve"]
    return ([spec_fixe(w, n, libelle(w)) for w in cfg["strategies"]["fixes"]]
            + [spec_tve(h, n, t["seuil_quantile"], t["fenetre_jours"], libelle_tve(h))
               for h in cfg["strategies"]["tve_horizons_h"]])


def pilote_actif(cfg: dict) -> bool:
    return bool(cfg.get("pilote", {}).get("actif"))


def spec_pilote(cfg: dict) -> dict:
    return {"type": "pilote", "nom": cfg["pilote"]["nom"], "n": cfg["strategies"]["n_pas_hors_plage"]}


def candidats(cfg: dict) -> list[dict]:
    wf = cfg["walk_forward"]
    out = [spec_fixe(w, n) for w in wf["fixes_largeurs"] for n in wf["n_valeurs"]]
    out += [spec_tve(h, n, q, W) for h in wf["tve_horizons_h"] for q in wf["tve_seuils"]
            for W in wf["tve_fenetres_jours"] for n in wf["n_valeurs"]]
    return out


def simuler(cfg: dict, m: Marche, spec: dict, i0: int, i1: int, detail: bool = False,
            facteur_glissement: float = 1.0, pas_sortie: int = 8, valeurs_out: list | None = None,
            suivies: dict | None = None):
    """Simule une stratégie de l'indice i0 à i1 (inclus).

    valeurs_out : si fourni, reçoit la valeur nette à chaque pas (i0 … i1).
    suivies : pour le pilote, {"specs": {nom: spec}, "vals": {nom: valeurs nettes i0 … i1}}.
    """
    capital, taux = cfg["capital"]["sol"], cfg["reperes"]["taux_staking"]
    grille = tve.grille_largeurs(cfg["tve"])
    ref: list = [None]

    def prm_de(s: dict) -> stg.Parametres:
        return stg.Parametres.depuis_config(cfg, s.get("largeur", 0.0), s["n"], facteur_glissement)

    courant = {"spec": spec, "nom": spec["nom"]}
    if spec["type"] == "pilote":
        pc = cfg["pilote"]
        init = pc["strategie_initiale"] if pc["strategie_initiale"] in suivies["specs"] else next(iter(suivies["specs"]))
        courant = {"spec": suivies["specs"][init], "nom": init}
    prm = prm_de(courant["spec"])

    def choisisseur(i: int):
        s = courant["spec"]
        if s["type"] == "fixe":
            return None

        def choisir(p: float):
            mod = m.cal_tve.modele(i, s["horizon"], s["seuil"], s["fenetre"])
            e = ref[0]
            v = e.valeur_position(p) + e.reserve_sol * p if e else capital * p
            pa, pb, info = tve.choisir_bornes(mod, p, v, m.frais_h[i], m.L_active, prm, grille)
            return pa, pb, tve.info_serialisable(info)
        return choisir

    nom = spec["nom"]
    t0, p0 = m.dates[i0], m.prix[i0]
    etat, evt = stg.ouvrir(nom, capital, p0, prm, choisisseur(i0))
    ref[0] = etat
    journal, points = [], []

    def jours(i):
        return (m.t[i] - m.t[i0]) / 86400

    def noter_evt(i, e):
        p = m.prix[i]
        journal.append({"horodatage": m.dates[i].isoformat(), **e,
                        "ecart_vs_hodl_sol": e["valeur_nette"] - stg.hodl_sol(capital, p),
                        "ecart_vs_hodl_initial": e["valeur_nette"] - etat.hodl_initial(p),
                        "ecart_vs_staking": e["valeur_nette"] - stg.staking(capital, p, jours(i), taux),
                        **{k: etat.info.get(k) for k in ("horizon_h", "u", "xi_haut", "beta_haut", "xi_bas",
                                                         "beta_bas", "d_bas", "d_haut", "esperance_nette",
                                                         "n_sorties_attendu")}})

    def noter(i):
        p = m.prix[i]
        points.append({"horodatage": m.dates[i].isoformat(), "strategie": nom, "prix": round(p, 4),
                       "valeur_nette": round(etat.valeur_nette(p), 5), "frais_cumules": round(etat.frais_cumules, 5),
                       "perte_impermanente": round(etat.pi_totale(p), 5), "couts_cumules": round(etat.couts_cumules, 5),
                       "borne_basse": round(etat.pa, 4), "borne_haute": round(etat.pb, 4),
                       "dans_plage": int(etat.dans_plage(p)), "hodl_initial": round(etat.hodl_initial(p), 5),
                       "nb_repositionnements": etat.nb_repositionnements,
                       **({"suit": courant["nom"]} if spec["type"] == "pilote" else {})})

    if detail:
        noter_evt(i0, evt)
        noter(i0)
    if valeurs_out is not None:
        valeurs_out.append(etat.valeur_nette(p0))
    nb_bascules, t_rev = 0, m.t[i0]
    for i in range(i0 + 1, i1 + 1):
        dt_h = (m.t[i] - m.t[i - 1]) / 3600
        evt = stg.pas(etat, m.prix[i], dt_h, m.frais_pas[i], m.L_active, choisisseur(i), m.haut[i], m.bas[i])
        if detail and evt:
            noter_evt(i, evt)
        if suivies and m.t[i] - t_rev >= cfg["pilote"]["revision_h"] * 3600:
            t_rev = m.t[i]
            j = max(i0, int(np.searchsorted(m.t, m.t[i] - cfg["pilote"]["fenetre_jours"] * 86400)))
            perf = {n: v[i - i0] / v[j - i0] - 1 for n, v in suivies["vals"].items()}
            nouvelle = pilote.choisir_meneuse(perf, courant["nom"], cfg["pilote"]["marge"])
            if nouvelle != courant["nom"]:
                ancienne = courant["nom"]
                courant = {"spec": suivies["specs"][nouvelle], "nom": nouvelle}
                evt = pilote.basculer(etat, prm_de(courant["spec"]), m.prix[i], choisisseur(i), ancienne, nouvelle, perf)
                nb_bascules += 1
                if detail:
                    noter_evt(i, evt)
        if valeurs_out is not None:
            valeurs_out.append(etat.valeur_nette(m.prix[i]))
        if detail and ((i - i0) % pas_sortie == 0 or i == i1):
            noter(i)

    pf, j = m.prix[i1], jours(i1)
    v0, vf = etat.capital_initial_usd, etat.valeur_nette(pf)
    r = vf / v0 - 1
    r_sol = stg.hodl_sol(capital, pf) / v0 - 1
    r_init = etat.hodl_initial(pf) / v0 - 1
    r_stk = stg.staking(capital, pf, j, taux) / v0 - 1
    resume = {
        "strategie": nom, "type": spec["type"], "largeur": spec.get("largeur"), "n": spec["n"],
        "horizon_h": spec.get("horizon"), "seuil": spec.get("seuil"), "fenetre_j": spec.get("fenetre"),
        "debut": t0.isoformat(), "fin": m.dates[i1].isoformat(), "jours": round(j, 2),
        "valeur_initiale": v0, "valeur_finale": vf, "rendement_net": r,
        "rendement_annualise": (1 + r) ** (365 / j) - 1 if j > 0 and r > -1 else float("nan"),
        "frais_cumules": etat.frais_cumules, "perte_impermanente": etat.pi_totale(pf),
        "couts_cumules": etat.couts_cumules, "nb_repositionnements": etat.nb_repositionnements,
        "temps_dans_plage": etat.heures_dans_plage / etat.heures_totales if etat.heures_totales else 0,
        "drawdown_max": etat.drawdown_max,
        "rendement_hodl_sol": r_sol, "rendement_hodl_initial": r_init, "rendement_staking": r_stk,
        "ecart_vs_hodl_sol": r - r_sol, "ecart_vs_hodl_initial": r - r_init, "ecart_vs_staking": r - r_stk,
    }
    if spec["type"] == "pilote":
        resume |= {"suit": courant["nom"], "nb_bascules": nb_bascules}
    return points, journal, resume


def simuler_defauts(cfg: dict, m: Marche, i0: int, i1: int, detail: bool = False,
                    facteur_glissement: float = 1.0):
    """Stratégies par défaut, puis le pilote qui les suit. Retourne (résultats, valeurs nettes par stratégie)."""
    specs = strategies_defaut(cfg)
    resultats, vals = [], {}
    for s in specs:
        v: list = []
        resultats.append(simuler(cfg, m, s, i0, i1, detail, facteur_glissement, valeurs_out=v))
        vals[s["nom"]] = np.array(v)
    if pilote_actif(cfg):
        v = []
        suivies = {"specs": {s["nom"]: s for s in specs}, "vals": dict(vals)}
        resultats.append(simuler(cfg, m, spec_pilote(cfg), i0, i1, detail, facteur_glissement,
                                 valeurs_out=v, suivies=suivies))
        vals[cfg["pilote"]["nom"]] = np.array(v)
    return resultats, vals


def reperes(cfg: dict, m: Marche, i0: int, i1: int, pas_sortie: int = 8) -> list[dict]:
    capital, taux = cfg["capital"]["sol"], cfg["reperes"]["taux_staking"]
    out, vmax_sol, dd_sol = [], 0.0, 0.0
    for i in range(i0, i1 + 1):
        p = m.prix[i]
        v = stg.hodl_sol(capital, p)
        vmax_sol = max(vmax_sol, v)
        dd_sol = min(dd_sol, v / vmax_sol - 1)
        if (i - i0) % pas_sortie == 0 or i == i1:
            out.append({"horodatage": m.dates[i].isoformat(), "prix": round(p, 4), "hodl_sol": round(v, 5),
                        "staking": round(stg.staking(capital, p, (m.t[i] - m.t[i0]) / 86400, taux), 5),
                        "drawdown_hodl_sol": round(dd_sol, 5)})
    return out


# --- Walk-forward --------------------------------------------------------------------------------

def plis(cfg: dict, m: Marche, i_debut: int, i_fin: int):
    """Découpage glissant : (numéro, début entraînement, début test, fin test) en indices."""
    wf = cfg["walk_forward"]
    tr, te = wf["entrainement_jours"] * 86400, wf["test_jours"] * 86400
    k = 0
    while True:
        a = m.t[i_debut] + k * te
        b, c = a + tr, a + tr + te
        if c > m.t[i_fin] + 1:
            return
        ia, ib, ic = (int(np.searchsorted(m.t, x)) for x in (a, b, c))
        yield k, ia, ib, min(ic, i_fin)
        k += 1


def walk_forward_pilote(cfg: dict, m: Marche, v: np.ndarray, i_debut: int, i_fin: int) -> list[dict]:
    """Le pilote ne regarde que le passé : on découpe sa trajectoire sur toute la période selon les mêmes plis."""
    capital = cfg["capital"]["sol"]
    lignes = []
    for k, ia, ib, ic in plis(cfg, m, i_debut, i_fin):
        lignes.append({"pli": k + 1, "entrainement": f"{m.dates[ia]:%Y-%m-%d} → {m.dates[ib]:%Y-%m-%d}",
                       "test": f"{m.dates[ib]:%Y-%m-%d} → {m.dates[ic]:%Y-%m-%d}", "famille": "pilote",
                       "strategie": cfg["pilote"]["nom"],
                       "rendement_entrainement": v[ib - i_debut] / v[ia - i_debut] - 1,
                       "rendement_net_test": v[ic - i_debut] / v[ib - i_debut] - 1,
                       "rendement_hodl_sol_test": stg.hodl_sol(capital, m.prix[ic]) / stg.hodl_sol(capital, m.prix[ib]) - 1})
    return lignes


def walk_forward(cfg: dict, m: Marche, i_debut: int, i_fin: int, journaliser=print) -> list[dict]:
    cands, defauts = candidats(cfg), strategies_defaut(cfg)
    lignes = []
    for k, ia, ib, ic in plis(cfg, m, i_debut, i_fin):
        train = [simuler(cfg, m, s, ia, ib)[2] | {"_spec": s} for s in cands]
        meilleurs = {
            "fixe optimisée": max((r for r in train if r["type"] == "fixe"), key=lambda r: r["rendement_net"]),
            "TVE optimisée": max((r for r in train if r["type"] == "tve"), key=lambda r: r["rendement_net"]),
        }
        meilleurs["meilleure globale"] = max(meilleurs.values(), key=lambda r: r["rendement_net"])
        essais = [(fam, r["_spec"], r["rendement_net"]) for fam, r in meilleurs.items()]
        essais += [("référence", s, next((r["rendement_net"] for r in train if r["strategie"] == s["nom"]), None))
                   for s in defauts]
        for fam, spec, r_train in essais:
            if r_train is None:
                r_train = simuler(cfg, m, spec, ia, ib)[2]["rendement_net"]
            res = simuler(cfg, m, spec, ib, ic)[2]
            lignes.append({"pli": k + 1, "entrainement": f"{m.dates[ia]:%Y-%m-%d} → {m.dates[ib]:%Y-%m-%d}",
                           "test": f"{m.dates[ib]:%Y-%m-%d} → {m.dates[ic]:%Y-%m-%d}", "famille": fam,
                           "strategie": spec["nom"], "rendement_entrainement": r_train,
                           **{f"{x}_test": res[x] for x in ("rendement_net", "frais_cumules", "perte_impermanente",
                                                           "couts_cumules", "nb_repositionnements",
                                                           "temps_dans_plage", "drawdown_max", "rendement_hodl_sol",
                                                           "rendement_hodl_initial", "rendement_staking")}})
        journaliser(f"  pli {k + 1} : meilleure globale {meilleurs['meilleure globale']['strategie']} "
                    f"(entraînement {meilleurs['meilleure globale']['rendement_net'] * 100:+.1f} %)")
    return lignes


def synthese_walk_forward(lignes: list[dict]) -> list[dict]:
    """Rendement hors échantillon chaîné sur tous les plis, par famille / stratégie."""
    groupes: dict = {}
    for l in lignes:
        cle = l["famille"] if l["famille"] not in ("référence", "pilote") else l["strategie"]
        g = groupes.setdefault(cle, {"oos": 1.0, "is": [], "sol": 1.0, "plis": 0})
        g["oos"] *= 1 + l["rendement_net_test"]
        g["sol"] *= 1 + l["rendement_hodl_sol_test"]
        g["is"].append(l["rendement_entrainement"])
        g["plis"] += 1
    return [{"strategie": k, "plis": g["plis"], "rendement_hors_echantillon": g["oos"] - 1,
             "rendement_entrainement_moyen": sum(g["is"]) / len(g["is"]), "hodl_sol_meme_periode": g["sol"] - 1}
            for k, g in sorted(groupes.items(), key=lambda kv: -kv[1]["oos"])]


# --- Écriture ---------------------------------------------------------------------------------------

def ecrire_csv(chemin: Path, lignes: list[dict]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    champs: list[str] = []
    for l in lignes:
        champs += [k for k in l if k not in champs and not k.startswith("_")]
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
        w.writeheader()
        w.writerows(lignes)


def executer(cfg: dict, rapide: bool = False, sortie: Path = DOSSIER, journaliser=print) -> dict:
    debut_calcul = time.time()
    bt = cfg["backtest"]
    fen_max = max([cfg["tve"]["fenetre_jours"]] + list(cfg["walk_forward"]["tve_fenetres_jours"]))
    serie = donnees.historique_cache(HISTORIQUE, max(bt["jours"] + fen_max + 2, cfg["direct"]["historique_jours"]),
                                     bt["symbole"], bt["intervalle"])
    try:
        pool = donnees.lire_pool(cfg)
    except Exception as exc:  # noqa: BLE001
        journaliser(f"Avertissement : API Orca indisponible ({exc})")
        pool = None
    calage = calibrer_frais(cfg, serie, pool)
    m = construire_marche(cfg, serie, calage)
    i_fin = len(m.t) - 1
    i_debut = int(np.searchsorted(m.t, m.t[-1] - bt["jours"] * 86400))
    journaliser(f"Période testée : {m.dates[i_debut]:%Y-%m-%d %H:%M} → {m.dates[i_fin]:%Y-%m-%d %H:%M} "
                f"({i_fin - i_debut + 1} pas, historique total {len(m.t)})")

    series, journal, resumes = [], [], []
    resultats, vals = simuler_defauts(cfg, m, i_debut, i_fin, detail=True)
    for pts, jr, res in resultats:
        series += pts
        journal += jr
        resumes.append(res)
        extra = f", {res['nb_bascules']} bascules, suit {res['suit']}" if res["type"] == "pilote" else ""
        journaliser(f"  {res['strategie']:<11} {res['rendement_net'] * 100:+7.2f} %  "
                    f"({res['nb_repositionnements']} repos.{extra})")
    resumes.sort(key=lambda r: r["valeur_finale"], reverse=True)
    ecrire_csv(sortie / "series.csv", series)
    ecrire_csv(sortie / "reperes.csv", reperes(cfg, m, i_debut, i_fin))
    ecrire_csv(sortie / "journal.csv", journal)
    ecrire_csv(sortie / "resume.csv", resumes)

    robustesse = []
    rb = bt["robustesse"]
    scenarios = [("base", 1.0, 1.0), (f"frais pool ×{rb['facteur_frais']:g}", rb["facteur_frais"], 1.0),
                 (f"glissement ×{rb['facteur_glissement']:g}", 1.0, rb["facteur_glissement"]),
                 ("les deux", rb["facteur_frais"], rb["facteur_glissement"])]
    for nom_sc, ff, fg in scenarios:
        mm = m if ff == 1.0 else construire_marche(cfg, serie, calage, ff, m.cal_tve)
        for _, _, res in simuler_defauts(cfg, mm, i_debut, i_fin, facteur_glissement=fg)[0]:
            robustesse.append({"scenario": nom_sc, "strategie": res["strategie"], **{
                k: res[k] for k in ("rendement_net", "frais_cumules", "perte_impermanente", "couts_cumules",
                                    "nb_repositionnements", "drawdown_max", "ecart_vs_hodl_sol")}})
    ecrire_csv(sortie / "robustesse.csv", robustesse)

    optim, wf = [], []
    if not rapide:
        journaliser("Optimisation en échantillon (toute la période)…")
        optim = [simuler(cfg, m, s, i_debut, i_fin)[2] for s in candidats(cfg)]
        optim.sort(key=lambda r: r["valeur_finale"], reverse=True)
        for i, r in enumerate(optim, 1):
            r["rang"] = i
        ecrire_csv(sortie / "optimisation.csv", optim)
        journaliser("Walk-forward (hors échantillon)…")
        wf = walk_forward(cfg, m, i_debut, i_fin, journaliser)
        if pilote_actif(cfg):
            wf += walk_forward_pilote(cfg, m, vals[cfg["pilote"]["nom"]], i_debut, i_fin)
        ecrire_csv(sortie / "walk_forward.csv", wf)
        ecrire_csv(sortie / "walk_forward_synthese.csv", synthese_walk_forward(wf))

    meta = {"genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_prix": f"Binance {bt['symbole']} {bt['intervalle']}",
            "debut": m.dates[i_debut].isoformat(), "fin": m.dates[i_fin].isoformat(),
            "nb_points": i_fin - i_debut + 1, "capital_sol": cfg["capital"]["sol"],
            "n_pas_hors_plage": cfg["strategies"]["n_pas_hors_plage"], "calage": calage,
            "pilote": cfg.get("pilote"),
            "walk_forward": cfg["walk_forward"], "duree_calcul_s": round(time.time() - debut_calcul, 1)}
    (sortie / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"meta": meta, "resumes": resumes, "optimisation": optim, "walk_forward": wf, "robustesse": robustesse}


def _pct(x: float) -> str:
    return f"{x * 100:+.2f} %"


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest des stratégies LP SOL/USDC")
    ap.add_argument("--rapide", action="store_true", help="sans optimisation ni walk-forward")
    a = ap.parse_args()
    res = executer(charger_config(), a.rapide)
    m, c = res["meta"], res["meta"]["calage"]
    print(f"Frais LP/jour : {c['frais_jour_lp_usd']:,.0f} $ ({c['source_frais']}, modèle {c['modele_frais']}) — "
          f"liquidité active : {c['liquidite_active']:,.0f} ({c['source_liquidite']})")
    print(f"{'Stratégie':<10}{'Net':>10}{'Annualisé':>12}{'Frais $':>9}{'PI $':>9}{'Coûts $':>9}{'Repos':>7}"
          f"{'Plage':>8}{'Drawdown':>10}")
    for r in res["resumes"]:
        print(f"{r['strategie']:<10}{_pct(r['rendement_net']):>10}{_pct(r['rendement_annualise']):>12}"
              f"{r['frais_cumules']:>9.2f}{r['perte_impermanente']:>9.2f}{r['couts_cumules']:>9.2f}"
              f"{r['nb_repositionnements']:>7}{r['temps_dans_plage'] * 100:>7.1f}%{r['drawdown_max'] * 100:>9.1f}%")
    r0 = res["resumes"][0]
    print(f"Repères : 100 % SOL {_pct(r0['rendement_hodl_sol'])} | staking {_pct(r0['rendement_staking'])}")
    if res["walk_forward"]:
        print("Hors échantillon (walk-forward, chaîné) :")
        for s in synthese_walk_forward(res["walk_forward"]):
            print(f"  {s['strategie']:<20} {_pct(s['rendement_hors_echantillon'])}  "
                  f"(entraînement moyen {_pct(s['rendement_entrainement_moyen'])}, 100 % SOL {_pct(s['hodl_sol_meme_periode'])})")
    print(f"Calcul : {m['duree_calcul_s']} s")


if __name__ == "__main__":
    main()
