import csv
import json
from datetime import datetime, timedelta, timezone

import numpy as np

from simulateur import direct
from simulateur.config import charger_config

T = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def releve(prix, minutes=0, maj=None):
    return {"maj_api": maj or (T + timedelta(minutes=minutes - 1)).isoformat().replace("+00:00", "Z"),
            "prix": prix, "prix_sqrt": prix, "liquidite": 7.8e6, "tvl": 13e6, "volume_24h": 7e7,
            "frais_24h": 28_000.0, "rendement_tvl_24h": 0.002, "variation_24h": 0.01, "frais_30j": 9e5,
            "fee_rate": 0.0004, "part_protocole": 0.13, "tick_spacing": 4}


def historique(jours=95, fin=T):
    rng = np.random.default_rng(0)
    n = jours * 96
    prix = np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    prix *= 53.6 / prix[-1]                    # dernier prix = 53,6
    return [(fin - timedelta(minutes=15 * (n - 1 - i)), p, p * 1.001, p * 0.999) for i, p in enumerate(prix)]


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_cycle_complet_avec_tve(tmp_path):
    cfg = charger_config()
    hist = historique()
    r1 = direct.executer(cfg, releve(53.6), T, tmp_path, hist)
    assert r1["statut"] == "ok" and r1["evenements"] == 7          # 3 fixes + 3 TVE + pilote
    j = lire(tmp_path / "journal.csv")
    tve_ouv = [l for l in j if l["strategie"].startswith("TVE")]
    assert len(tve_ouv) == 3 and all(0 <= float(l["proba_sortie"]) <= 1 and l["xi_haut"] for l in tve_ouv)
    # même horodatage API → ignoré
    r = direct.executer(cfg, releve(53.7, maj=releve(53.6)["maj_api"]), T + timedelta(minutes=15), tmp_path, hist)
    assert r["statut"] == "ignoré"
    r2 = direct.executer(cfg, releve(53.7, 15), T + timedelta(minutes=15), tmp_path, hist)
    assert r2["statut"] == "ok" and abs(r2["dt_heures"] - 0.25) < 1e-9
    # forte baisse → repositionnements
    r3 = direct.executer(cfg, releve(45.0, 30), T + timedelta(minutes=30), tmp_path, hist)
    assert r3["evenements"] >= 3
    rep = [l for l in lire(tmp_path / "journal.csv") if l["type"] == "repositionnement"]
    assert all(l["raison"].startswith("sortie par le bas") for l in rep)
    assert all(l["ecart_vs_hodl_sol"] != "" for l in rep)
    etat = json.loads((tmp_path / "etat.json").read_text(encoding="utf-8"))
    assert etat["strategies"]["±3 %"]["frais_cumules"] > 0
    v = lire(tmp_path / "valeurs.csv")
    assert len(v) == 3 * 9 and all(l["p_sortie"] != "" for l in v if not l["strategie"].startswith("Repère"))
    t = json.loads((tmp_path / "tve.json").read_text(encoding="utf-8"))
    assert set(t["horizons"]) == {"4", "12", "24"}
    reco = t["horizons"]["12"]["recommandation"]
    assert reco["borne_basse"] < 45.0 < reco["borne_haute"] and "xi_haut" in reco
    assert len(t["horizons"]["12"]["queues"]["x"]) == len(t["horizons"]["12"]["queues"]["modele_haut"])


def test_sans_historique_les_tve_attendent(tmp_path):
    r = direct.executer(charger_config(), releve(53.6), T, tmp_path, None)
    assert r["statut"] == "ok" and r["evenements"] == 3 and len(r["notes"]) == 4   # 3 TVE + pilote (suit TVE 12 h)


def test_donnees_perimees(tmp_path):
    r = direct.executer(charger_config(), releve(53.6, -120), T, tmp_path)
    assert r["statut"] == "ignoré" and "anciennes" in r["raison"]


def test_notification_telegram(monkeypatch):
    cfg = charger_config()
    cfg["notifications"]["telegram"] = True
    envoyes = []

    class Rep:
        ok = True

    monkeypatch.setenv("TELEGRAM_TOKEN", "jeton-de-test")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(direct.requests, "post", lambda url, json, timeout: envoyes.append((url, json)) or Rep())
    evt = {"strategie": "TVE 12 h", "type": "repositionnement", "raison": "sortie par le haut (1 pas hors plage)",
           "prix": 55.0, "nouvelle_borne_basse": 53.9, "nouvelle_borne_haute": 57.2, "proba_sortie": 0.31,
           "horizon_h": 12, "valeur_nette": 25.1, "cout": 0.02}
    assert direct.notifier([evt], cfg) == 1
    texte = envoyes[0][1]["text"]
    assert "53.900 → 57.200" in texte and "Ticks Orca" in texte and "31.0 %" in texte
    monkeypatch.delenv("TELEGRAM_TOKEN")
    assert direct.notifier([evt], cfg) == 0


def test_pilote_en_direct_bascule(tmp_path):
    cfg = charger_config()
    hist = historique()
    direct.executer(cfg, releve(53.6), T, tmp_path, hist)
    f = tmp_path / "etat.json"
    etat = json.loads(f.read_text(encoding="utf-8"))
    pil = etat["pilote"]
    assert pil["suit"] == "TVE 12 h" and len(pil["historique"]) == 1
    # on simule une révision due, avec une référence où « ±3 % » valait très peu (forte performance)
    pil["historique"][0]["v"]["±3 %"] = 1.0
    pil["revise_le"] = (T - timedelta(hours=25)).isoformat()
    f.write_text(json.dumps(etat), encoding="utf-8")
    r = direct.executer(cfg, releve(53.7, 15), T + timedelta(minutes=15), tmp_path, hist)
    assert r["statut"] == "ok"
    etat = json.loads(f.read_text(encoding="utf-8"))
    assert etat["pilote"]["suit"] == "±3 %"
    assert etat["strategies"]["Pilote auto"]["params"]["largeur"] == 0.03
    b = [l for l in lire(tmp_path / "journal.csv") if l["type"] == "bascule"]
    assert len(b) == 1 and b[0]["strategie"] == "Pilote auto" and "TVE 12 h → ±3 %" in b[0]["raison"]
