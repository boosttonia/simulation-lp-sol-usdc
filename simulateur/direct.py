"""Simulation en direct : un relevé du pool Orca, appelé toutes les 15 min par GitHub Actions.

Usage : python -m simulateur.direct
Fichiers (dossier data/) :
- etat.json            état de chaque stratégie (reprise d'un relevé à l'autre)
- releves.csv          relevés valides du pool
- valeurs.csv          valeur de chaque stratégie et des repères à chaque relevé
- journal.csv          ouvertures et repositionnements (avec la décision TVE)
- tve.json             modèle TVE actuel : ξ, β, u, queues, plage recommandée maintenant
- historique_15m.csv   bougies Binance 15 min (fenêtre de calibrage de la TVE)
Aucun wallet, aucune clé, aucune transaction : uniquement de la lecture d'API publiques.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

from . import clmm, donnees, pilote, tve
from . import strategie as st
from .config import DONNEES, charger_config, libelle, libelle_tve

REPERE_SOL = "Repère : 100 % SOL"
REPERE_STAKING = "Repère : staking"

CHAMPS_RELEVES = ["horodatage", "maj_api", "prix", "liquidite", "tvl", "volume_24h", "frais_24h",
                  "rendement_tvl_24h", "variation_24h", "part_protocole"]
CHAMPS_VALEURS = ["horodatage", "strategie", "prix", "valeur_nette", "frais_cumules", "perte_impermanente",
                  "couts_cumules", "borne_basse", "borne_haute", "dans_plage", "hodl_initial",
                  "nb_repositionnements", "drawdown_max", "p_sortie", "horizon_p_sortie_h"]
CHAMPS_JOURNAL = ["horodatage", "type", "raison", "prix", "strategie", "ancienne_borne_basse", "ancienne_borne_haute",
                  "nouvelle_borne_basse", "nouvelle_borne_haute", "proba_sortie", "horizon_h", "u", "xi_haut",
                  "beta_haut", "xi_bas", "beta_bas", "d_bas", "d_haut", "esperance_nette", "frais_cumules",
                  "perte_impermanente", "cout", "couts_cumules", "valeur_nette", "ecart_vs_hodl_sol",
                  "ecart_vs_hodl_initial", "ecart_vs_staking"]


def _ajouter(chemin: Path, champs: list[str], lignes: list[dict]) -> None:
    if not lignes:
        return
    nouveau = not chemin.exists() or chemin.stat().st_size == 0
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
        if nouveau:
            w.writeheader()
        w.writerows(lignes)


def _arrondir(d: dict) -> dict:
    return {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def verifier_fraicheur(releve: dict, etat: dict | None, maintenant: datetime, age_max_min: float) -> str | None:
    """Retourne la raison d'ignorer le relevé, ou None s'il est valable."""
    age = (maintenant - donnees.parse_iso(releve["maj_api"])).total_seconds() / 60
    if age > age_max_min:
        return f"données Orca trop anciennes ({age:.0f} min) : prix probablement en cache"
    if age < -5:
        return "horodatage Orca dans le futur"
    if etat:
        if releve["maj_api"] == etat.get("derniere_maj_api"):
            return "API non mise à jour depuis le dernier relevé"
        if releve["prix"] == etat.get("dernier_prix"):
            return "prix inchangé depuis le dernier relevé"
    if not releve["prix"] > 0 or not releve["liquidite"] > 0:
        return "prix ou liquidité invalide"
    return None


# --- TVE en direct -----------------------------------------------------------------------------------

class TVEDirect:
    """Modèles TVE par horizon, recalibrés toutes les `recalibrage_h` heures sur l'historique 15 min."""

    def __init__(self, cfg: dict, historique, etat: dict, maintenant: datetime):
        self.cfg = cfg
        self.modeles: dict[float, tve.ModeleTVE] = {}
        self.calibres_le: dict[str, str] = etat.setdefault("tve_calibre_le", {})
        if not historique:
            return
        t = np.array([b[0].timestamp() for b in historique])
        logp = np.log(np.array([b[1] for b in historique]))
        pas_h = 3600 / float(np.median(np.diff(t)))
        c = cfg["tve"]
        for h in cfg["strategies"]["tve_horizons_h"]:
            cle = f"{h:g}"
            dernier = self.calibres_le.get(cle)
            if not dernier or maintenant - datetime.fromisoformat(dernier) >= timedelta(hours=c["recalibrage_h"]):
                dernier = maintenant.isoformat(timespec="seconds")
                self.calibres_le[cle] = dernier
            # même données que lors du dernier calibrage → même modèle tant qu'on ne recalibre pas
            fin = datetime.fromisoformat(dernier).timestamp()
            garde = (t <= fin) & (t > fin - c["fenetre_jours"] * 86400)
            try:
                self.modeles[h] = tve.calibrer(logp[garde], pas_h, h, c["seuil_quantile"],
                                               max(1, int(round(c.get("pas_departs_h", 1) * pas_h))), c.get("regime"))
            except ValueError:
                pass

    def choisisseur(self, h: float, prm: st.Parametres, valeur: float, frais_h: float, L_active: float):
        m = self.modeles.get(h)
        if m is None:
            return None
        grille = tve.grille_largeurs(self.cfg["tve"])

        def choisir(p: float):
            pa, pb, info = tve.choisir_bornes(m, p, valeur, frais_h, L_active, prm, grille)
            return pa, pb, tve.info_serialisable(info)
        return choisir


# --- Notifications -----------------------------------------------------------------------------------

def message_telegram(evt: dict, cfg: dict) -> str:
    p, pa, pb = evt["prix"], evt["nouvelle_borne_basse"], evt["nouvelle_borne_haute"]
    dec_a, dec_b = cfg["pool"]["decimales_a"], cfg["pool"]["decimales_b"]
    ta, tb = (round(clmm.prix_vers_tick(x, dec_a, dec_b)) for x in (pa, pb))
    lignes = [f"🔁 {evt['strategie']} — {evt['type']} (simulation)",
              f"Raison : {evt.get('raison') or '-'}",
              f"Prix SOL : {p:.3f} USDC",
              f"Nouvelle plage : {pa:.3f} → {pb:.3f} USDC ({(pa / p - 1) * 100:+.2f} % / {(pb / p - 1) * 100:+.2f} %)",
              f"Ticks Orca : {ta} → {tb}"]
    if evt.get("proba_sortie") is not None:
        lignes.append(f"P(sortie) estimée TVE sur {evt.get('horizon_h') or 0:g} h : {evt['proba_sortie'] * 100:.1f} %")
    lignes.append(f"Valeur nette : {evt['valeur_nette']:.2f} $ · coût : {evt['cout']:.4f} $")
    return "\n".join(lignes)


def notifier(evenements: list[dict], cfg: dict) -> int:
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (cfg.get("notifications", {}).get("telegram") and token and chat):
        return 0
    envoyes = 0
    for e in evenements:
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              json={"chat_id": chat, "text": message_telegram(e, cfg)}, timeout=15)
            envoyes += r.ok
        except requests.RequestException as exc:
            print(f"Notification Telegram impossible : {exc}")
    return envoyes


# --- Relevé ----------------------------------------------------------------------------------------------

def executer(cfg: dict, releve: dict, maintenant: datetime, dossier: Path = DONNEES, historique=None) -> dict:
    dossier.mkdir(parents=True, exist_ok=True)
    f_etat = dossier / "etat.json"
    etat = json.loads(f_etat.read_text(encoding="utf-8")) if f_etat.exists() else None

    raison = verifier_fraicheur(releve, etat, maintenant, cfg["direct"]["age_max_minutes"])
    if raison:
        return {"statut": "ignoré", "raison": raison}

    h = maintenant.isoformat(timespec="seconds")
    p = releve["prix"]
    capital, taux = cfg["capital"]["sol"], cfg["reperes"]["taux_staking"]
    if etat is None:
        etat = {"debut": h, "prix_initial": p, "capital_sol": capital, "strategies": {}}
        dt_h, haut, bas = 0.0, None, None
    else:
        precedent = datetime.fromisoformat(etat["dernier_horodatage"])
        dt_h = max(0.0, min((maintenant - precedent).total_seconds() / 3600, cfg["direct"]["dt_max_heures"]))
        # extrêmes du prix depuis le relevé précédent (bougies Binance 15 min), pour le prorata des frais
        bougies = [b for b in (historique or []) if b[0] > precedent - timedelta(minutes=15)]
        haut = max([p, etat["dernier_prix"]] + [b[2] for b in bougies])
        bas = min([p, etat["dernier_prix"]] + [b[3] for b in bougies])

    part_lp = 1 - (releve.get("part_protocole") or cfg["pool"]["part_protocole"])
    frais_h = releve["frais_24h"] / 24 * part_lp
    frais_pool_lp = frais_h * dt_h
    jours = (maintenant - datetime.fromisoformat(etat["debut"])).total_seconds() / 86400
    v_sol, v_stk = st.hodl_sol(etat["capital_sol"], p), st.staking(etat["capital_sol"], p, jours, taux)

    modeles = TVEDirect(cfg, historique, etat, maintenant)
    horizons = cfg["strategies"]["tve_horizons_h"]
    h_ref = horizons[len(horizons) // 2] if horizons else None
    specs = [(libelle(w), w, None) for w in cfg["strategies"]["fixes"]] + [(libelle_tve(x), 0.0, x) for x in horizons]

    regles = {nom: (w, horizon) for nom, w, horizon in specs}
    pc = cfg.get("pilote") or {}
    if pc.get("actif"):
        specs.append((pc["nom"], None, None))
    journal, valeurs, notes, v_now = [], [], [], {}

    def noter(evt: dict, e: st.Etat) -> None:
        journal.append(_arrondir({
            "horodatage": h, **evt, **{k: e.info.get(k) for k in ("horizon_h", "u", "xi_haut", "beta_haut",
                                                                 "xi_bas", "beta_bas", "d_bas", "d_haut",
                                                                 "esperance_nette")},
            "ecart_vs_hodl_sol": evt["valeur_nette"] - v_sol,
            "ecart_vs_hodl_initial": evt["valeur_nette"] - e.hodl_initial(p),
            "ecart_vs_staking": evt["valeur_nette"] - v_stk}))

    for nom, w, horizon in specs:
        pil = None
        if w is None:                               # pilote : règle de la stratégie suivie
            pil = etat.setdefault("pilote", {"suit": None, "revise_le": None, "historique": []})
            if pil["suit"] not in regles:
                pil["suit"] = pc["strategie_initiale"] if pc["strategie_initiale"] in regles else next(iter(regles))
            w, horizon = regles[pil["suit"]]
        prm = st.Parametres.depuis_config(cfg, w)
        if nom in etat["strategies"]:
            e = st.Etat.from_dict(etat["strategies"][nom])
            valeur = e.valeur_position(p) + e.reserve_sol * p
        else:
            e, valeur = None, capital * p
        choisir = None
        if horizon is not None:
            choisir = modeles.choisisseur(horizon, prm, valeur, frais_h, releve["liquidite"])
            if choisir is None:
                notes.append(f"{nom} : historique insuffisant pour la TVE")
                if e is None:
                    continue
                # sans modèle, on garde les écarts de la dernière décision TVE (jamais une plage de largeur nulle)
                d_bas, d_haut = e.info.get("d_bas") or 0.05, e.info.get("d_haut") or 0.05
                choisir = lambda q, prm=prm, a=d_bas, b=d_haut: (*st.bornes_asymetriques(q, a, b, prm), {})  # noqa: E731
        if e is None:
            e, evt = st.ouvrir(nom, capital, p, prm, choisir)
        else:
            evt = st.pas(e, p, dt_h, frais_pool_lp, releve["liquidite"], choisir, haut, bas)
        if evt:
            noter(evt, e)
        if pil is not None:
            evt = reviser_pilote(cfg, pil, e, v_now, regles, modeles, p, frais_h, releve["liquidite"], maintenant)
            if evt:
                noter(evt, e)
        else:
            v_now[nom] = e.valeur_nette(p)
        etat["strategies"][nom] = e.to_dict()
        h_ps = horizon if horizon is not None else h_ref
        ps = tve.p_sortie_plage(modeles.modeles[h_ps], p, e.pa, e.pb)["p_sortie"] if h_ps in modeles.modeles else None
        valeurs.append(_arrondir({
            "horodatage": h, "strategie": nom, "prix": p, "valeur_nette": e.valeur_nette(p),
            "frais_cumules": e.frais_cumules, "perte_impermanente": e.pi_totale(p),
            "couts_cumules": e.couts_cumules, "borne_basse": e.pa, "borne_haute": e.pb,
            "dans_plage": int(e.dans_plage(p)), "hodl_initial": e.hodl_initial(p),
            "nb_repositionnements": e.nb_repositionnements, "drawdown_max": e.drawdown_max,
            "p_sortie": ps, "horizon_p_sortie_h": h_ps}))

    for nom, v in ((REPERE_SOL, v_sol), (REPERE_STAKING, v_stk)):
        valeurs.append(_arrondir({"horodatage": h, "strategie": nom, "prix": p, "valeur_nette": v}))

    ecrire_tve(dossier / "tve.json", cfg, modeles, etat, p, frais_h, releve["liquidite"], h)
    etat.update(derniere_maj_api=releve["maj_api"], dernier_horodatage=h, dernier_prix=p)
    _ajouter(dossier / "releves.csv", CHAMPS_RELEVES, [_arrondir({"horodatage": h, **releve})])
    _ajouter(dossier / "valeurs.csv", CHAMPS_VALEURS, valeurs)
    _ajouter(dossier / "journal.csv", CHAMPS_JOURNAL, journal)
    f_etat.write_text(json.dumps(etat, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"statut": "ok", "prix": p, "dt_heures": dt_h, "evenements": len(journal), "journal": journal,
            "notes": notes}


def reviser_pilote(cfg: dict, pil: dict, e: st.Etat, v_now: dict, regles: dict, modeles: TVEDirect,
                   p: float, frais_h: float, L_active: float, maintenant: datetime) -> dict | None:
    """Une fois par `revision_h` : mémorise les valeurs des stratégies et bascule si une autre fait mieux
    sur les `fenetre_jours` derniers jours. Retourne l'événement de bascule éventuel."""
    pc = cfg["pilote"]
    if pil["revise_le"] and maintenant - datetime.fromisoformat(pil["revise_le"]) < timedelta(hours=pc["revision_h"]):
        return None
    h = maintenant.isoformat(timespec="seconds")
    pil["revise_le"] = h
    debut_fenetre = maintenant - timedelta(days=pc["fenetre_jours"])
    hist = [x for x in pil["historique"] if datetime.fromisoformat(x["h"]) >= debut_fenetre - timedelta(days=2)]
    ref = next((x for x in hist if datetime.fromisoformat(x["h"]) >= debut_fenetre), None)
    pil["historique"] = hist + [{"h": h, "v": dict(v_now)}]
    if ref is None:
        return None
    perf = pilote.performances(v_now, ref["v"])
    nouvelle = pilote.choisir_meneuse(perf, pil["suit"], pc["marge"])
    if nouvelle == pil["suit"]:
        return None
    w, horizon = regles[nouvelle]
    prm = st.Parametres.depuis_config(cfg, w)
    choisir = None
    if horizon is not None:
        choisir = modeles.choisisseur(horizon, prm, e.valeur_position(p) + e.reserve_sol * p, frais_h, L_active)
        if choisir is None:
            return None                       # modèle TVE indisponible : on réessaiera à la prochaine révision
    ancienne, pil["suit"] = pil["suit"], nouvelle
    return pilote.basculer(e, prm, p, choisir, ancienne, nouvelle, perf)


def ecrire_tve(chemin: Path, cfg: dict, modeles: TVEDirect, etat: dict, p: float, frais_h: float,
               L_active: float, h: str) -> None:
    """Panneau TVE : paramètres, queues, plage recommandée maintenant, P(sortie) des plages actuelles."""
    sortie = {"horodatage": h, "prix": p, "horizons": {}}
    grille = tve.grille_largeurs(cfg["tve"])
    prm = st.Parametres.depuis_config(cfg)
    valeur = cfg["capital"]["sol"] * p
    for hz, m in modeles.modeles.items():
        pa, pb, info = tve.choisir_bornes(m, p, valeur, frais_h, L_active, prm, grille)
        plages = {}
        for nom, d in etat["strategies"].items():
            plages[nom] = {"borne_basse": d["pa"], "borne_haute": d["pb"], **tve.p_sortie_plage(m, p, d["pa"], d["pb"])}
        sortie["horizons"][f"{hz:g}"] = {
            "calibre_le": modeles.calibres_le.get(f"{hz:g}"),
            "recommandation": {"borne_basse": pa, "borne_haute": pb, **tve.info_serialisable(info)},
            "plages_actuelles": plages,
            "queues": tve.courbes_survie(m),
        }
    chemin.write_text(json.dumps(sortie, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    cfg = charger_config()
    maintenant = datetime.now(timezone.utc)
    try:
        releve = donnees.lire_pool(cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"Relevé impossible : {exc}")
        return 0  # on ne fait pas échouer le cron : le prochain relevé rattrapera
    try:
        historique = donnees.historique_cache(DONNEES / "historique_15m.csv", cfg["direct"]["historique_jours"],
                                              cfg["backtest"]["symbole"], cfg["backtest"]["intervalle"])
    except Exception as exc:  # noqa: BLE001
        print(f"Historique Binance indisponible ({exc}) : les stratégies TVE attendront le prochain relevé")
        historique = None
    res = executer(cfg, releve, maintenant, historique=historique)
    if res["statut"] == "ok":
        res["notifications"] = notifier(res["journal"], cfg)
    res.pop("journal", None)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
