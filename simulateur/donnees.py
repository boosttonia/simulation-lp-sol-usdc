"""Accès aux données : API Orca (pool), CoinGecko / Binance (historique de prix)."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from . import clmm

UA = {"User-Agent": "simulation-lp-sol-usdc/1.0", "Accept": "application/json"}
TIMEOUT = 20


def _get(url: str, **params):
    r = requests.get(url, params=params or None, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def lire_pool(cfg: dict) -> dict:
    """Relevé normalisé du pool Orca."""
    pool = cfg["pool"]
    brut = _get(pool["api_url"].format(adresse=pool["adresse"]))["data"]
    s24, s30 = brut["stats"]["24h"], brut["stats"].get("30d") or {}
    dec_a, dec_b = pool["decimales_a"], pool["decimales_b"]
    return {
        "maj_api": brut["updatedAt"],
        "prix": float(brut["price"]),
        "prix_sqrt": clmm.prix_depuis_sqrt_price_x64(int(brut["sqrtPrice"]), dec_a, dec_b),
        "liquidite": clmm.liquidite_humaine(float(brut["liquidity"]), dec_a, dec_b),
        "tvl": float(brut.get("tvlUsdc") or 0),
        "volume_24h": float(s24.get("volume") or 0),
        "frais_24h": float(s24.get("fees") or 0),
        "rendement_tvl_24h": float(s24.get("yieldOverTvl") or 0),
        "variation_24h": float(s24.get("priceDelta") or 0),
        "frais_30j": float(s30.get("fees") or 0),
        "fee_rate": int(brut["feeRate"]) / 1_000_000,
        "part_protocole": int(brut.get("protocolFeeRate", 0)) / 10_000,
        "tick_spacing": int(brut["tickSpacing"]),
    }


def parse_iso(txt: str) -> datetime:
    return datetime.fromisoformat(txt.replace("Z", "+00:00"))


def _coingecko(jours: int) -> list[tuple[datetime, float]]:
    d = _get("https://api.coingecko.com/api/v3/coins/solana/market_chart", vs_currency="usd", days=jours)
    return [(datetime.fromtimestamp(ms / 1000, timezone.utc), float(p)) for ms, p in d["prices"]]


def _binance(jours: float, intervalle: str = "1h", symbole: str = "SOLUSDC",
             debut_ms: int | None = None) -> list[tuple[datetime, float, float, float]]:
    """Bougies Binance terminées : (fin de bougie, clôture, plus haut, plus bas)."""
    fin = int(datetime.now(timezone.utc).timestamp() * 1000)
    debut = debut_ms if debut_ms is not None else fin - int(jours * 86_400_000)
    sortie = []
    while debut < fin:
        lot = _get("https://data-api.binance.vision/api/v3/klines",
                   symbol=symbole, interval=intervalle, startTime=debut, limit=1000)
        if not lot:
            break
        for k in lot:
            if k[6] < fin:
                sortie.append((datetime.fromtimestamp((k[6] + 1) / 1000, timezone.utc),
                               float(k[4]), float(k[2]), float(k[3])))
        debut = lot[-1][6] + 1
    return sortie


def historique_cache(chemin: Path, jours: float, symbole: str = "SOLUSDT",
                     intervalle: str = "15m") -> list[tuple[datetime, float, float, float]]:
    """Historique Binance (clôture, plus haut, plus bas) conservé dans un CSV ;
    seules les bougies manquantes sont téléchargées."""
    serie = []
    if chemin.exists():
        with open(chemin, encoding="utf-8") as f:
            lignes = list(csv.DictReader(f))
        if lignes and "haut" in lignes[0]:
            serie = [(datetime.fromisoformat(r["horodatage"]), float(r["prix"]), float(r["haut"]), float(r["bas"]))
                     for r in lignes]
    maintenant = datetime.now(timezone.utc)
    limite = maintenant - timedelta(days=jours)
    if not serie or serie[0][0] > limite + timedelta(hours=1):
        serie = _binance(jours, intervalle, symbole)          # (re)téléchargement complet
    else:
        dernier_ms = int(serie[-1][0].timestamp() * 1000)
        serie += [b for b in _binance(0, intervalle, symbole, debut_ms=dernier_ms) if b[0] > serie[-1][0]]
    serie = [b for b in serie if b[0] >= limite]
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["horodatage", "prix", "haut", "bas"])
        w.writerows((t.isoformat(), f"{p:.4f}", f"{h:.4f}", f"{b:.4f}") for t, p, h, b in serie)
    return serie


def historique_prix(jours: int, source: str = "coingecko",
                    intervalle_binance: str = "1h") -> tuple[list[tuple[datetime, float]], str]:
    """Prix SOL/USD (CoinGecko : horaire ; Binance SOL/USDC : 1h, 15m ou 5m).
    Repli automatique sur l'autre source en cas d'échec."""
    sources = {"coingecko": _coingecko,
               "binance": lambda j: [(t, p) for t, p, _, _ in _binance(j, intervalle_binance)]}
    ordre = [source] + [s for s in sources if s != source]
    erreurs = []
    for nom in ordre:
        try:
            serie = sources[nom](jours)
            if len(serie) > 24:
                serie.sort()
                return serie, nom if nom == "coingecko" else f"binance {intervalle_binance}"
        except Exception as exc:  # noqa: BLE001
            erreurs.append(f"{nom}: {exc}")
    raise RuntimeError("Historique indisponible — " + " | ".join(erreurs))
