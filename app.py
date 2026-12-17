"""Terminal de suivi — Simulation DeFi LP SOL/USDC (paper trading, Streamlit)."""
from __future__ import annotations

import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from simulateur import donnees
from simulateur import strategie as stg
from simulateur.config import charger_config

DATA = Path(__file__).parent / "data"
CFG = charger_config()
REPERE_SOL = "Repère : 100 % SOL"
REPERE_STAKING = "Repère : staking"
NEON = ["#00E5FF", "#00FF9C", "#FFB000", "#FF4FD8", "#8C7CFF", "#C6FF00", "#FF7A45", "#5CA8FF"]
VERT, ROUGE, CYAN, AMBRE, GRIS, VIOLET = "#00FF9C", "#FF3B5C", "#00E5FF", "#FFB000", "#5D7280", "#B18CFF"
GRILLE = "#11222B"
PARIS = "Europe/Paris"
CONF = {"displayModeBar": False, "responsive": True}

st.set_page_config(page_title="LP SOL/USDC — Terminal", page_icon="◆", layout="wide")

# --- Style « terminal » --------------------------------------------------------------------------
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, select, label, p, div {font-family: 'JetBrains Mono', ui-monospace, monospace;}
[data-testid="stIconMaterial"], span[class*="material"] {font-family: 'Material Symbols Rounded' !important;}
.stApp {background: radial-gradient(ellipse at top, #0A141B 0%, #030507 60%) !important;}
.stApp::after {content:""; position:fixed; inset:0; pointer-events:none; z-index:999;
  background: repeating-linear-gradient(0deg, rgba(0,229,255,.025) 0 1px, transparent 1px 3px);}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding: 3.2rem .7rem 2rem .7rem !important; max-width: 1650px;}
div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stContainer"] {
  background: #070C11; border: 1px solid #12303A !important; border-radius: 3px !important;
  box-shadow: inset 0 0 18px rgba(0,229,255,.04);}
div[data-testid="stHorizontalBlock"] {gap: .5rem;}
.ph {display:flex; justify-content:space-between; align-items:center; font-size:.68rem; letter-spacing:.14em;
  color:#00E5FF; text-transform:uppercase; border-bottom:1px solid #12303A; padding-bottom:.3rem; margin-bottom:.4rem;}
.ph .tag {color:#5D7280; letter-spacing:.06em; text-transform:none;}
.bar {display:flex; flex-wrap:wrap; gap:.25rem 1.2rem; align-items:center; padding:.45rem .7rem; font-size:.72rem;
  background:#05090D; border:1px solid #12303A; border-radius:3px; margin-bottom:.5rem;}
.bar .brand {color:#00E5FF; font-weight:800; letter-spacing:.12em;}
.bar .chip {border:1px solid #FFB000; color:#FFB000; padding:0 .4rem; font-size:.62rem; letter-spacing:.1em;}
.bar .c {display:flex; flex-direction:column; line-height:1.15;}
.bar .l, .kv .l {color:#5D7280; font-size:.58rem; letter-spacing:.12em;}
.bar .v, .kv .v {color:#E6F1F5; font-weight:600;}
.kv {display:grid; grid-template-columns:repeat(auto-fill, minmax(5.6rem, 1fr)); gap:.35rem .6rem; font-size:.72rem; margin:.3rem 0 .4rem 0;}
.kv div {display:flex; flex-direction:column; line-height:1.2;}
.up {color:#00FF9C !important;} .dn {color:#FF3B5C !important;} .am {color:#FFB000 !important;} .mu {color:#5D7280 !important;}
.vi {color:#B18CFF !important;}
.dot {display:inline-block; width:.5rem; height:.5rem; border-radius:50%; margin-right:.35rem; animation:pulse 1.6s infinite;}
@keyframes pulse {0%{opacity:1} 50%{opacity:.25} 100%{opacity:1}}
.big {font-size:2.5rem; font-weight:800; line-height:1.05; text-shadow:0 0 18px rgba(0,255,156,.35);}
.sub {font-size:.72rem; color:#8FA3AD; margin:.15rem 0 .5rem 0;}
.reco {border:1px solid #00FF9C; background:rgba(0,255,156,.05); padding:.45rem .6rem; font-size:.74rem; margin:.3rem 0;}
table.t {width:100%; border-collapse:collapse; font-size:.7rem;}
table.t th {color:#5D7280; font-weight:400; text-align:right; padding:.2rem .3rem; border-bottom:1px solid #12303A; letter-spacing:.06em;}
table.t td {text-align:right; padding:.25rem .3rem; border-bottom:1px solid #0C1A21; color:#D5E3E9; white-space:nowrap;}
table.t th:first-child, table.t td:first-child {text-align:left;}
.scroll {overflow-x:auto;}
.badge {font-size:.6rem; padding:.05rem .35rem; border-radius:2px; font-weight:800; color:#030507;}
.ledger {max-height:360px; overflow:auto;}
.prob {display:flex; align-items:center; gap:.5rem; font-size:.7rem; margin:.2rem 0;}
.prob .track {flex:1; height:.45rem; background:#0C1A21; border:1px solid #12303A;}
.prob .fill {height:100%;}
div[data-testid="stRadio"] label p {font-size:.72rem; letter-spacing:.08em;}
</style>""", unsafe_allow_html=True)


# --- Données ----------------------------------------------------------------------------------------

def _depot() -> str | None:
    try:
        return st.secrets.get("DEPOT_GITHUB") or os.environ.get("DEPOT_GITHUB")
    except Exception:  # noqa: BLE001 — pas de secrets.toml en local
        return os.environ.get("DEPOT_GITHUB")


@st.cache_data(ttl=120, show_spinner=False)
def _lire_texte(chemin: str) -> str | None:
    depot = _depot()
    if depot:  # dernière version poussée par GitHub Actions
        branche = "main"
        if "@" in depot:
            depot, branche = depot.split("@", 1)
        try:
            r = requests.get(f"https://raw.githubusercontent.com/{depot}/{branche}/data/{chemin}", timeout=15)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
    f = DATA / chemin
    return f.read_text(encoding="utf-8") if f.exists() else None


def csv_(chemin: str) -> pd.DataFrame:
    txt = _lire_texte(chemin)
    if not txt or not txt.strip():
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(txt))
    if "horodatage" in df:
        df["horodatage"] = pd.to_datetime(df["horodatage"], utc=True, format="ISO8601")
    return df


def json_(chemin: str) -> dict:
    txt = _lire_texte(chemin)
    return json.loads(txt) if txt else {}


@st.cache_data(ttl=25, show_spinner=False)
def pool_live() -> dict | None:
    try:
        return donnees.lire_pool(CFG)
    except Exception:  # noqa: BLE001
        return None


def tri_strategies(noms) -> list[str]:
    def cle(n):
        s = str(n)
        try:
            if s.startswith("TVE"):
                return (1, float(s.split(" ")[1]))
            return (0, float(s.strip("±").split(" ")[0].replace(",", ".")))
        except (ValueError, IndexError):
            return (2, 0.0)
    return sorted([n for n in set(noms) if not str(n).startswith("Repère")], key=cle)


def couleurs(noms) -> dict:
    return {n: NEON[i % len(NEON)] for i, n in enumerate(noms)}


def _float(x) -> float | None:
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def vue_direct(pool: dict | None) -> dict | None:
    valeurs, journal, releves = csv_("valeurs.csv"), csv_("journal.csv"), csv_("releves.csv")
    etat = json_("etat.json")
    if valeurs.empty or not etat:
        return None
    noms = [n for n in tri_strategies(valeurs.strategie) if n in etat["strategies"]]
    prix = pool["prix"] if pool else float(valeurs.prix.iloc[-1])
    cap = etat["capital_sol"]
    debut = datetime.fromisoformat(etat["debut"])
    jours = (datetime.now(timezone.utc) - debut).total_seconds() / 86400
    dernier = valeurs[valeurs.horodatage == valeurs.horodatage.max()].set_index("strategie")
    lignes = []
    for nom in noms:
        e = stg.Etat.from_dict(etat["strategies"][nom])   # valorisation au prix en direct
        ps = _float(dernier.p_sortie.get(nom)) if "p_sortie" in dernier else None
        lignes.append(dict(nom=nom, pa=e.pa, pb=e.pb, valeur=e.valeur_nette(prix), frais=e.frais_cumules,
                           pi=e.pi_totale(prix), couts=e.couts_cumules, repos=e.nb_repositionnements,
                           dans=e.dans_plage(prix), v0=e.capital_initial_usd, dd=e.drawdown_max, p_sortie=ps,
                           suit=(etat.get("pilote") or {}).get("suit") if nom == CFG.get("pilote", {}).get("nom") else None))
    return dict(mode="DIRECT", valeurs=valeurs, journal=journal, noms=noms, lignes=lignes, prix=prix,
                v0=cap * etat["prix_initial"], hodl_sol=cap * prix,
                staking=stg.staking(cap, prix, jours, CFG["reperes"]["taux_staking"]),
                jours=jours, nb_releves=len(releves))


def _suit(fin: pd.DataFrame, n: str) -> str | None:
    v = fin.loc[n, "suit"] if "suit" in fin.columns else None
    return v if isinstance(v, str) and v else None


def vue_backtest() -> dict | None:
    series, rep, jr = csv_("backtest/series.csv"), csv_("backtest/reperes.csv"), csv_("backtest/journal.csv")
    resume = csv_("backtest/resume.csv")
    if series.empty or rep.empty or resume.empty:
        return None
    noms = tri_strategies(series.strategie)
    rep_long = pd.concat([rep.assign(strategie=REPERE_SOL, valeur_nette=rep.hodl_sol),
                          rep.assign(strategie=REPERE_STAKING, valeur_nette=rep.staking)])
    valeurs = pd.concat([series, rep_long[["horodatage", "strategie", "prix", "valeur_nette"]]])
    fin = series[series.horodatage == series.horodatage.max()].set_index("strategie")
    r = resume.set_index("strategie")
    lignes = [dict(nom=n, pa=fin.loc[n, "borne_basse"], pb=fin.loc[n, "borne_haute"], valeur=fin.loc[n, "valeur_nette"],
                   frais=fin.loc[n, "frais_cumules"], pi=fin.loc[n, "perte_impermanente"],
                   couts=fin.loc[n, "couts_cumules"], repos=int(fin.loc[n, "nb_repositionnements"]),
                   dans=bool(fin.loc[n, "dans_plage"]), v0=r.loc[n, "valeur_initiale"], dd=r.loc[n, "drawdown_max"],
                   p_sortie=None, suit=_suit(fin, n)) for n in noms if n in fin.index]
    debut = series.horodatage.min()
    return dict(mode="BACKTEST", valeurs=valeurs, journal=jr, noms=noms, lignes=lignes, prix=float(rep.prix.iloc[-1]),
                v0=float(r.valeur_initiale.iloc[0]), hodl_sol=float(rep.hodl_sol.iloc[-1]),
                staking=float(rep.staking.iloc[-1]), jours=(series.horodatage.max() - debut).total_seconds() / 86400,
                nb_releves=len(rep))


# --- Briques visuelles ---------------------------------------------------------------------------------

def entete(titre: str, tag: str = "") -> None:
    st.markdown(f'<div class="ph"><span>■ {titre}</span><span class="tag">{tag}</span></div>', unsafe_allow_html=True)


def html(txt: str) -> None:
    st.markdown(txt, unsafe_allow_html=True)


def cls(x) -> str:
    x = _float(x) or 0
    return "up" if x > 0 else ("dn" if x < 0 else "mu")


def pct(x, signe: bool = True) -> str:
    x = _float(x)
    if x is None:
        return "–"
    return f"{x * 100:+.2f}%" if signe else f"{x * 100:.1f}%"


def alpha(hexa: str, a: float) -> str:
    h = hexa.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def mise_en_page(fig: go.Figure, h: int = 300, legende: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=h, margin=dict(l=4, r=4, t=6, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", size=10, color="#8FA3AD"),
        hovermode="x unified", showlegend=legende, uirevision="fixe",
        legend=dict(orientation="h", y=-0.15, x=0, font=dict(size=9)),
        hoverlabel=dict(bgcolor="#05090D", bordercolor="#12303A", font=dict(family="JetBrains Mono")),
    )
    fig.update_xaxes(gridcolor=GRILLE, zeroline=False, showline=True, linecolor="#12303A")
    fig.update_yaxes(gridcolor=GRILLE, zeroline=False, showline=True, linecolor="#12303A", side="right")
    return fig


def tableau(entetes: list[str], lignes: list[str], classe: str = "") -> None:
    html(f'<div class="scroll {classe}"><table class="t"><tr>' + "".join(f"<th>{h}</th>" for h in entetes)
         + "</tr>" + "".join(lignes) + "</table></div>")


def bandeau(pool: dict | None, vue: dict | None, mode: str) -> None:
    now = datetime.now(timezone.utc)
    cells = []
    if pool:
        age = (now - donnees.parse_iso(pool["maj_api"])).total_seconds() / 60
        live = age <= CFG["direct"]["age_max_minutes"]
        statut = (f'<span class="dot" style="background:{VERT if live else ROUGE}"></span>'
                  f'<span class="{"up" if live else "dn"}">{"LIVE" if live else "PÉRIMÉ"}</span>')
        var = pool.get("variation_24h", 0)
        cells += [("SOL/USDC", f'{pool["prix"]:.3f}'), ("24H", f'<span class="{cls(var)}">{pct(var)}</span>'),
                  ("TVL", f'{pool["tvl"] / 1e6:.2f} M$'), ("VOL 24H", f'{pool["volume_24h"] / 1e6:.1f} M$'),
                  ("FRAIS 24H", f'{pool["frais_24h"]:,.0f} $'.replace(",", " ")),
                  ("APR POOL", f'{pool["rendement_tvl_24h"] * 365 * 100:.1f}%'),
                  ("LIQ ACTIVE", f'{pool["liquidite"] / 1e6:.2f} M'), ("MAJ ORCA", f'{age:.0f} min'), ("FLUX", statut)]
    else:
        cells += [("FLUX", f'<span class="dot" style="background:{ROUGE}"></span><span class="dn">API ORCA INDISPONIBLE</span>')]
    if vue:
        cells += [("RELEVÉS" if mode == "DIRECT" else "POINTS", str(vue["nb_releves"])), ("DURÉE", f'{vue["jours"]:.1f} j')]
    heure = pd.Timestamp(now).tz_convert(PARIS).strftime("%H:%M:%S")
    html('<div class="bar"><span class="brand">◆ LP TERMINAL · SOL/USDC 0,04%</span><span class="chip">PAPER TRADING</span>'
         + "".join(f'<span class="c"><span class="l">{l}</span><span class="v">{v}</span></span>' for l, v in cells)
         + f'<span class="c" style="margin-left:auto"><span class="l">PARIS</span><span class="v">{heure}</span></span></div>')


# --- Panneaux ------------------------------------------------------------------------------------------------

def panneau_wallet(vue: dict, coul: dict) -> None:
    # classement au rendement : une stratégie ouverte plus tard (le pilote) part d'un autre capital en $
    lignes = sorted(vue["lignes"], key=lambda l: l["valeur"] / l["v0"], reverse=True)
    best = lignes[0]
    pnl = best["valeur"] - best["v0"]
    entete("Portefeuille · classement", f'meilleure : {best["nom"]}')
    html(f'<div class="big {cls(pnl)}">${best["valeur"]:,.2f}</div>'
         f'<div class="sub">P&L <span class="{cls(pnl)}">{pnl:+.2f} $ ({pct(best["valeur"] / best["v0"] - 1)})</span>'
         f' · capital {best["v0"]:.2f} $ · prix {vue["prix"]:.2f}</div>')
    rows = []
    for l in lignes:
        r = l["valeur"] / l["v0"] - 1
        teinte = alpha(VERT if r >= 0 else ROUGE, min(0.35, 0.06 + abs(r) * 1.5))
        plage = '<span class="up">● IN</span>' if l["dans"] else '<span class="dn">● OUT</span>'
        suit = f'<br><span class="mu">→ suit {l["suit"]}</span>' if l.get("suit") else ""
        rows.append(f'<tr><td><span style="color:{coul[l["nom"]]}">▌</span>{l["nom"]}{suit}</td><td>{l["valeur"]:.2f}</td>'
                    f'<td style="background:{teinte}" class="{cls(r)}">{pct(r)}</td><td class="up">{l["frais"]:.2f}</td>'
                    f'<td class="dn">{l["pi"]:.2f}</td><td class="am">{l["couts"]:.2f}</td><td>{l["repos"]}</td>'
                    f'<td class="dn">{pct(l["dd"], False)}</td><td class="vi">{pct(l["p_sortie"], False)}</td><td>{plage}</td></tr>')
    for nom, v in (("100 % SOL", vue["hodl_sol"]), ("Staking 5,2 %", vue["staking"])):
        r = v / vue["v0"] - 1
        rows.append(f'<tr><td class="mu">{nom}</td><td class="mu">{v:.2f}</td><td class="{cls(r)}">{pct(r)}</td>'
                    + "<td></td>" * 6 + '<td class="mu">repère</td></tr>')
    tableau(["STRAT", "VALEUR", "P&L", "FRAIS", "PI", "COÛTS", "REPOS", "DD MAX", "P(SORTIE)", "PLAGE"], rows)


def panneau_radar(vue: dict, coul: dict) -> None:
    entete("Radar des plages", f'prix {vue["prix"]:.2f}')
    p, lignes = vue["prix"], vue["lignes"]
    echelle = max(max(l["pb"] / p - 1, 1 - l["pa"] / p) for l in lignes) * 1.25

    def ang(x: float) -> float:
        return float(np.clip((x / p - 1) / echelle, -1, 1) * 150)

    fig = go.Figure()
    for i, l in enumerate(lignes, start=1):
        a1, a2 = ang(l["pa"]), ang(l["pb"])
        c = coul[l["nom"]]
        fig.add_barpolar(r=[0.62], base=[i - 0.31], theta=[(a1 + a2) / 2], width=[max(a2 - a1, 1)],
                         marker=dict(color=alpha(c, 0.35 if l["dans"] else 0.12), line=dict(color=c, width=1.5)),
                         hovertemplate=f'{l["nom"]}<br>{l["pa"]:.2f} → {l["pb"]:.2f}<extra></extra>')
        fig.add_scatterpolar(r=[i], theta=[-163], mode="text", text=[l["nom"]], textfont=dict(color=c, size=9),
                             hoverinfo="skip")
    n = len(lignes) + 0.7
    a = ang(p)
    fig.add_barpolar(r=[n], theta=[a - 9], width=[18], marker=dict(color=alpha(VERT, 0.10), line=dict(width=0)),
                     hoverinfo="skip")
    fig.add_scatterpolar(r=[0, n], theta=[a, a], mode="lines+markers", line=dict(color=VERT, width=2.5),
                         marker=dict(size=[0, 8], color=VERT), hovertemplate=f"prix {p:.2f}<extra></extra>")
    ticks = [-1, -0.5, 0, 0.5, 1]
    fig.update_layout(polar=dict(
        bgcolor="rgba(0,0,0,0)", hole=0.08,
        radialaxis=dict(range=[0, n], showticklabels=False, gridcolor=GRILLE, linecolor=GRILLE, ticks=""),
        angularaxis=dict(rotation=90, direction="clockwise", gridcolor=GRILLE, linecolor="#12303A",
                         tickvals=[t * 150 for t in ticks], ticktext=[f"{p * (1 + t * echelle):.1f}" for t in ticks],
                         tickfont=dict(size=9, color=GRIS))))
    st.plotly_chart(mise_en_page(fig, 320), use_container_width=True, config=CONF)


def panneau_valeurs(vue: dict, coul: dict) -> None:
    entete("Courbes de valeur", "stratégies vs repères")
    df = vue["valeurs"]
    fig = go.Figure()
    for nom in vue["noms"]:
        d = df[df.strategie == nom]
        fig.add_scatter(x=d.horodatage, y=d.valeur_nette, name=nom, line=dict(color=coul[nom], width=1.5))
    for nom, c, dash in ((REPERE_SOL, "#9AA9B2", "dash"), (REPERE_STAKING, AMBRE, "dot")):
        d = df[df.strategie == nom]
        fig.add_scatter(x=d.horodatage, y=d.valeur_nette, name=nom.replace("Repère : ", ""),
                        line=dict(color=c, width=1.1, dash=dash))
    fig.add_hline(y=vue["v0"], line=dict(color=GRIS, width=1, dash="dot"))
    st.plotly_chart(mise_en_page(fig, 320, legende=True), use_container_width=True, config=CONF)


def panneau_prix(vue: dict, coul: dict, detail: str) -> None:
    entete("Prix & plages superposées", f"surlignée : {detail}")
    d0 = vue["valeurs"]
    fig = go.Figure()
    for nom in vue["noms"]:
        if nom == detail:
            continue
        d = d0[d0.strategie == nom]
        for col in ("borne_basse", "borne_haute"):
            fig.add_scatter(x=d.horodatage, y=d[col], mode="lines", line=dict(color=alpha(coul[nom], 0.45), width=0.8,
                            shape="hv"), name=nom, showlegend=col == "borne_basse", legendgroup=nom,
                            hovertemplate=f"{nom} %{{y:.2f}}<extra></extra>")
    d = d0[d0.strategie == detail]
    c = coul[detail]
    fig.add_scatter(x=d.horodatage, y=d.borne_haute, line=dict(width=0, shape="hv"), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=d.horodatage, y=d.borne_basse, fill="tonexty", line=dict(width=1, color=c, shape="hv"),
                    fillcolor=alpha(c, 0.15), name=detail, hovertemplate=f"{detail} %{{y:.2f}}<extra></extra>")
    fig.add_scatter(x=d.horodatage, y=d.prix, line=dict(color="#E6F1F5", width=1.3), name="prix SOL",
                    hovertemplate="prix %{y:.2f}<extra></extra>")
    j = vue["journal"]
    if not j.empty:
        j = j[(j.strategie == detail) & (j["type"] == "repositionnement")]
        fig.add_scatter(x=j.horodatage, y=j.prix, mode="markers", name="repos.",
                        marker=dict(symbol="x-thin", size=8, color=AMBRE, line=dict(width=2, color=AMBRE)))
    st.plotly_chart(mise_en_page(fig, 360, legende=True), use_container_width=True, config=CONF)


def panneau_tve(vue: dict | None, coul: dict) -> None:
    t = json_("tve.json")
    horizons = list(t.get("horizons", {}))
    entete("Module TVE · Pareto généralisée", (f"calculé le {t['horodatage'][:16].replace('T', ' ')} UTC"
                                                if t else "en attente du premier relevé"))
    if not horizons:
        html('<div class="sub">Le modèle TVE apparaîtra après le premier relevé en direct.</div>')
        return
    hz = st.radio("Horizon", horizons, horizontal=True, key="hz_tve", format_func=lambda x: f"h = {x} h",
                  label_visibility="collapsed")
    d = t["horizons"][hz]
    r = d["recommandation"]
    p = t["prix"]
    html('<div class="kv">' + "".join(f'<div><span class="l">{k}</span><span class="v">{v}</span></div>' for k, v in [
        ("SEUIL u", f'{r["u"] * 100:.2f}% (q{r["seuil_quantile"] * 100:g})'),
        ("ξ HAUSSE", f'{r["xi_haut"]:+.3f}'), ("β HAUSSE", f'{r["beta_haut"] * 100:.2f}%'),
        ("ξ BAISSE", f'{r["xi_bas"]:+.3f}'), ("β BAISSE", f'{r["beta_bas"] * 100:.2f}%'),
        ("p_u ↑ / ↓", f'{r["p_u_haut"] * 100:.1f} / {r["p_u_bas"] * 100:.1f}%'),
        ("σ / HEURE", f'{r["sigma_h"] * 100:.2f}%'),
        ("RÉGIME", f'{"filtré" if r["regime_filtre"] else "toute la fenêtre"} ({r["n_echantillons"]})')]) + "</div>")
    html(f'<div class="reco"><span class="up">▶ PLAGE RECOMMANDÉE MAINTENANT (h = {hz} h)</span><br>'
         f'<b>{r["borne_basse"]:.3f} → {r["borne_haute"]:.3f}</b> USDC '
         f'(<span class="dn">{(r["borne_basse"] / p - 1) * 100:+.1f}%</span> / '
         f'<span class="up">{(r["borne_haute"] / p - 1) * 100:+.1f}%</span>) · '
         f'P(sortie) <span class="vi">{r["p_sortie"] * 100:.1f}%</span> '
         f'(↑ {r["p_sortie_haut"] * 100:.1f}% · ↓ {r["p_sortie_bas"] * 100:.1f}%) · '
         f'espérance nette {r["esperance_nette"]:+.4f} $ sur {hz} h '
         f'(frais {r["frais_attendus"]:.4f} − coût {r["cout_attendu"]:.4f})</div>')
    q = d["queues"]
    x = np.array(q["x"]) * 100
    fig = go.Figure()
    for cote, c, signe in (("haut", VERT, "hausse"), ("bas", ROUGE, "baisse")):
        emp = np.array(q[f"emp_{cote}"])
        fig.add_scatter(x=x, y=np.where(emp > 0, emp, None), mode="markers", name=f"observé {signe}",
                        marker=dict(color=alpha(c, 0.55), size=4))
        fig.add_scatter(x=x, y=np.maximum(q[f"modele_{cote}"], 1e-5), mode="lines", name=f"modèle {signe}",
                        line=dict(color=c, width=2))
    fig.add_vline(x=r["u"] * 100, line=dict(color=AMBRE, width=1, dash="dot"))
    fig.add_vline(x=np.log(r["borne_haute"] / p) * 100, line=dict(color=VERT, width=1, dash="dash"))
    fig.add_vline(x=np.log(p / r["borne_basse"]) * 100, line=dict(color=ROUGE, width=1, dash="dash"))
    fig.update_yaxes(type="log", title=None, range=[-4, 0.05], exponentformat="power")
    fig.update_xaxes(ticksuffix="%", title=None)
    fig = mise_en_page(fig, 250, legende=True)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, use_container_width=True, config=CONF)
    html('<div class="sub">P(excursion maximale sur h &gt; x) · pointillé ambre = seuil u · tirets = bornes recommandées</div>')
    bars = []
    for nom, pl in sorted(d["plages_actuelles"].items(), key=lambda kv: kv[0]):
        ps = pl["p_sortie"]
        c = VERT if ps < 0.3 else (AMBRE if ps < 0.6 else ROUGE)
        bars.append(f'<div class="prob"><span style="width:5rem;color:{coul.get(nom, "#ccc")}">{nom}</span>'
                    f'<div class="track"><div class="fill" style="width:{ps * 100:.0f}%;background:{c}"></div></div>'
                    f'<span style="width:3rem;text-align:right;color:{c}">{ps * 100:.0f}%</span></div>')
    html(f'<div class="sub" style="margin-top:.3rem">P(SORTIE) DES PLAGES ACTUELLES SUR {hz} H</div>' + "".join(bars))


@st.cache_data(ttl=600, show_spinner=False)
def _rendements_recents() -> np.ndarray:
    h = csv_("historique_15m.csv")
    if h.empty:
        return np.array([])
    s = h.set_index("horodatage").prix.sort_index()
    s = s[s.index >= s.index.max() - pd.Timedelta(days=30)]
    return np.diff(np.log(s.values))


def panneau_trajectoires(vue: dict, coul: dict, detail: str) -> None:
    r = _rendements_recents()
    if len(r) < 200:
        r = np.random.default_rng(0).normal(0, 0.003, 2000)
    entete("Simulateur de trajectoires 24 h", f"400 chemins rééchantillonnés · 30 j de bougies 15 min")
    p0 = vue["prix"]
    rng = np.random.default_rng(int(datetime.now(timezone.utc).timestamp() // 900))
    blocs, taille = 24, 4                                     # rééchantillonnage par blocs d'1 h
    debuts = rng.integers(0, len(r) - taille, size=(400, blocs))
    chocs = r[debuts[..., None] + np.arange(taille)].reshape(400, blocs * taille)
    chemins = p0 * np.exp(np.cumsum(chocs, axis=1))
    chemins = np.hstack([np.full((400, 1), p0), chemins])
    x = np.arange(chemins.shape[1]) / 4
    xs, ys = [], []
    for c in chemins[:80]:
        xs += list(x) + [None]
        ys += list(c) + [None]
    l = next(l for l in vue["lignes"] if l["nom"] == detail)
    fig = go.Figure()
    fig.add_hrect(y0=l["pa"], y1=l["pb"], fillcolor=alpha(coul[detail], 0.10), line=dict(color=coul[detail], width=1))
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=alpha(CYAN, 0.15), width=1), hoverinfo="skip")
    for q, c in ((5, ROUGE), (50, "#E6F1F5"), (95, VERT)):
        fig.add_scatter(x=x, y=np.percentile(chemins, q, axis=0), mode="lines", line=dict(color=c, width=1.4),
                        hovertemplate=f"P{q} %{{y:.2f}}<extra></extra>")
    fig.update_xaxes(ticksuffix=" h")
    st.plotly_chart(mise_en_page(fig, 250), use_container_width=True, config=CONF)
    bars = []
    for ln in vue["lignes"]:
        prob = float(np.mean(np.all((chemins >= ln["pa"]) & (chemins <= ln["pb"]), axis=1)))
        c = VERT if prob >= 0.6 else (AMBRE if prob >= 0.3 else ROUGE)
        bars.append(f'<div class="prob"><span style="width:5rem;color:{coul[ln["nom"]]}">{ln["nom"]}</span>'
                    f'<div class="track"><div class="fill" style="width:{prob * 100:.0f}%;background:{c}"></div></div>'
                    f'<span style="width:3rem;text-align:right;color:{c}">{prob * 100:.0f}%</span></div>')
    html('<div class="sub" style="margin-top:.2rem">PART DES CHEMINS RESTÉS DANS LA PLAGE 24 H (rééchantillonnage, '
         'indépendant de la TVE)</div>' + "".join(bars))


def panneau_journal(vue: dict, coul: dict) -> None:
    j = vue["journal"]
    n = 0 if j.empty else int((j["type"] == "repositionnement").sum())
    entete("Journal des repositionnements", f"{n} repos.")
    if j.empty:
        html('<div class="sub">Aucun événement.</div>')
        return
    rows = []
    for _, r in j.sort_values("horodatage", ascending=False).head(80).iterrows():
        ouv = r["type"] == "ouverture"
        badge = (f'<span class="badge" style="background:{CYAN}">OUV</span>' if ouv
                 else f'<span class="badge" style="background:{AMBRE}">REPOS</span>')
        anc = "" if ouv or pd.isna(r.ancienne_borne_basse) else f"{r.ancienne_borne_basse:.2f}-{r.ancienne_borne_haute:.2f} → "
        ps = _float(r.get("proba_sortie"))
        rows.append(
            f'<tr><td class="mu">{r.horodatage.tz_convert(PARIS).strftime("%d/%m %H:%M")}</td><td>{badge}</td>'
            f'<td style="color:{coul.get(r.strategie, "#ccc")}">{r.strategie}</td><td>{r.prix:.2f}</td>'
            f'<td class="mu">{anc}{r.nouvelle_borne_basse:.2f}-{r.nouvelle_borne_haute:.2f}</td>'
            f'<td class="vi">{"–" if ps is None else f"{ps * 100:.0f}%"}</td>'
            f'<td class="up">{r.frais_cumules:.2f}</td><td class="dn">{r.perte_impermanente:.2f}</td>'
            f'<td class="am">{r.cout:.3f}</td><td>{r.valeur_nette:.2f}</td>'
            f'<td class="{cls(r.get("ecart_vs_hodl_sol"))}">{_float(r.get("ecart_vs_hodl_sol")) or 0:+.2f}</td>'
            f'<td class="mu">{r.get("raison", "") if isinstance(r.get("raison", ""), str) else ""}</td></tr>')
    tableau(["DATE", "", "STRAT", "PRIX", "BORNES", "P(SORTIE)", "FRAIS", "PI", "COÛT", "VALEUR", "VS SOL", "RAISON"],
            rows, "ledger")


def panneau_classement_backtest() -> None:
    resume, meta = csv_("backtest/resume.csv"), json_("backtest/meta.json")
    entete("Backtest · en échantillon", f'{meta.get("debut", "")[:10]} → {meta.get("fin", "")[:10]}')
    if resume.empty:
        html('<div class="sub">Pas encore de backtest.</div>')
        return
    r0 = resume.iloc[0]
    noms = list(resume.strategie) + ["100 % SOL", "Staking"]
    vals = list(resume.rendement_net * 100) + [r0.rendement_hodl_sol * 100, r0.rendement_staking * 100]
    fig = go.Figure(go.Bar(x=vals, y=noms, orientation="h", marker=dict(color=[VERT if v >= 0 else ROUGE for v in vals]),
                           text=[f"{v:+.1f}%" for v in vals], textposition="auto",
                           hovertemplate="%{y}: %{x:.2f} %<extra></extra>"))
    fig = mise_en_page(fig, 230)
    fig.update_yaxes(autorange="reversed", side="left")
    st.plotly_chart(fig, use_container_width=True, config=CONF)
    rows = [f'<tr><td>{r.strategie}</td><td class="{cls(r.rendement_net)}">{pct(r.rendement_net)}</td>'
            f'<td>{pct(r.rendement_annualise)}</td><td class="up">{r.frais_cumules:.2f}</td>'
            f'<td class="dn">{r.perte_impermanente:.2f}</td><td class="am">{r.couts_cumules:.2f}</td>'
            f'<td>{int(r.nb_repositionnements)}</td><td>{pct(r.temps_dans_plage, False)}</td>'
            f'<td class="dn">{pct(r.drawdown_max, False)}</td>'
            f'<td class="{cls(r.ecart_vs_hodl_sol)}">{pct(r.ecart_vs_hodl_sol)}</td>'
            f'<td class="{cls(r.ecart_vs_hodl_initial)}">{pct(r.ecart_vs_hodl_initial)}</td></tr>'
            for r in resume.itertuples()]
    tableau(["STRAT", "NET", "ANNUAL.", "FRAIS", "PI", "COÛTS", "REPOS", "PLAGE", "DD MAX", "VS SOL", "VS RÉPART."], rows)
    cal = meta.get("calage", {})
    html(f'<div class="sub" style="margin-top:.4rem">{meta.get("source_prix", "")} · frais LP '
         f'{cal.get("frais_jour_lp_usd", 0):,.0f} $/j ({cal.get("source_frais", "")}, modèle {cal.get("modele_frais", "")})'
         f' · liquidité active {cal.get("liquidite_active", 0) / 1e6:.2f} M ({cal.get("source_liquidite", "")})</div>')


def panneau_walk_forward() -> None:
    synth, wf = csv_("backtest/walk_forward_synthese.csv"), csv_("backtest/walk_forward.csv")
    meta = json_("backtest/meta.json").get("walk_forward", {})
    entete("Walk-forward · HORS échantillon",
           f'calibrage {meta.get("entrainement_jours", "?")} j → test {meta.get("test_jours", "?")} j')
    if synth.empty:
        html('<div class="sub">Pas encore de walk-forward (backtest complet quotidien).</div>')
        return
    fig = go.Figure()
    fig.add_bar(y=synth.strategie, x=synth.rendement_entrainement_moyen * 100, orientation="h",
                name="entraînement (moyenne par pli)", marker=dict(color=alpha(GRIS, 0.6)))
    fig.add_bar(y=synth.strategie, x=synth.rendement_hors_echantillon * 100, orientation="h",
                name="hors échantillon (chaîné)",
                marker=dict(color=[VERT if v >= 0 else ROUGE for v in synth.rendement_hors_echantillon]))
    fig.add_vline(x=float(synth.hodl_sol_meme_periode.iloc[0]) * 100, line=dict(color="#9AA9B2", dash="dash"),
                  annotation_text="100 % SOL", annotation_font=dict(size=9, color="#9AA9B2"))
    fig = mise_en_page(fig, 260, legende=True)
    fig.update_yaxes(autorange="reversed", side="left")
    fig.update_layout(barmode="group", hovermode="y unified")
    st.plotly_chart(fig, use_container_width=True, config=CONF)
    choix = wf[wf.famille != "référence"]
    rows = [f'<tr><td>{r.pli}</td><td class="mu">{r.test}</td><td>{r.famille}</td><td>{r.strategie}</td>'
            f'<td>{pct(r.rendement_entrainement)}</td><td class="{cls(r.rendement_net_test)}">{pct(r.rendement_net_test)}</td>'
            f'<td class="{cls(r.rendement_hodl_sol_test)}">{pct(r.rendement_hodl_sol_test)}</td></tr>'
            for r in choix.itertuples()]
    tableau(["PLI", "PÉRIODE TEST", "FAMILLE", "PARAMÈTRES CHOISIS", "ENTRAÎN.", "TEST", "SOL"], rows, "ledger")


def panneau_robustesse() -> None:
    rb = csv_("backtest/robustesse.csv")
    entete("Robustesse", "frais pool −30 % · glissement ×2")
    if rb.empty:
        html('<div class="sub">Pas encore de test de robustesse.</div>')
        return
    piv = rb.pivot_table(index="strategie", columns="scenario", values="rendement_net", sort=False)
    cols = list(dict.fromkeys(rb.scenario))
    rows = []
    for nom in tri_strategies(piv.index):
        cells = "".join(f'<td class="{cls(piv.loc[nom, c])}">{pct(piv.loc[nom, c])}</td>' for c in cols)
        rows.append(f"<tr><td>{nom}</td>{cells}</tr>")
    tableau(["STRAT"] + [c.upper() for c in cols], rows)


def panneau_surface() -> None:
    opt = csv_("backtest/optimisation.csv")
    entete("Optimisation 3D · plages fixes", "rendement net en échantillon")
    if opt.empty:
        html('<div class="sub">Pas encore de résultats d\'optimisation.</div>')
        return
    fixes = opt[opt.type == "fixe"]
    piv = fixes.pivot_table(index="n", columns="largeur", values="rendement_net") * 100
    fig = go.Figure(go.Surface(
        z=piv.values, x=[w * 100 for w in piv.columns], y=list(piv.index),
        colorscale=[[0, ROUGE], [0.5, "#0B2730"], [1, VERT]], cmid=0, showscale=False, opacity=0.95,
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1)),
        hovertemplate="±%{x:.0f} % · N=%{y}<br>%{z:.1f} %<extra></extra>"))
    axe = dict(gridcolor=GRILLE, backgroundcolor="rgba(0,0,0,0)", showbackground=True, color=GRIS)
    fig.update_layout(scene=dict(xaxis=dict(title="largeur ±%", **axe), yaxis=dict(title="N", **axe),
                                 zaxis=dict(title="net %", **axe), camera=dict(eye=dict(x=1.6, y=-1.5, z=0.9))))
    st.plotly_chart(mise_en_page(fig, 320), use_container_width=True, config=CONF)
    rows = [f'<tr><td>{int(r.rang)}. {r.strategie}</td><td class="{cls(r.rendement_net)}">{pct(r.rendement_net)}</td>'
            f'<td>{int(r.nb_repositionnements)}</td><td class="dn">{pct(r.drawdown_max, False)}</td></tr>'
            for r in opt.head(8).itertuples()]
    tableau(["TOP COMBINAISONS (fixes + TVE)", "NET", "REPOS", "DD"], rows)


# --- Page ---------------------------------------------------------------------------------------------------------

mode = st.radio("Mode", ["DIRECT", "BACKTEST"], horizontal=True, label_visibility="collapsed")


@st.fragment(run_every=30 if mode == "DIRECT" else None)
def terminal() -> None:
    pool = pool_live()
    vue = vue_direct(pool) if mode == "DIRECT" else vue_backtest()
    bandeau(pool, vue, mode)
    if vue is None:
        st.info("Pas encore de données en direct : le workflow GitHub Actions « Relevé du pool » les ajoute toutes "
                "les 15 minutes. Le mode BACKTEST est déjà disponible." if mode == "DIRECT"
                else "Pas encore de backtest : lance `python -m simulateur.backtest`.")
        return
    coul = couleurs(vue["noms"])
    detail = st.session_state.get("detail")
    if detail not in vue["noms"]:
        detail = vue["noms"][min(1, len(vue["noms"]) - 1)]

    c1, c2, c3 = st.columns([1.25, 0.85, 1.25])
    with c1, st.container(border=True):
        panneau_wallet(vue, coul)
    with c2, st.container(border=True):
        panneau_radar(vue, coul)
    with c3, st.container(border=True):
        panneau_valeurs(vue, coul)

    st.radio("Stratégie détaillée", vue["noms"], index=vue["noms"].index(detail), horizontal=True,
             key="detail", label_visibility="collapsed")
    c1, c2 = st.columns([1.3, 1])
    with c1, st.container(border=True):
        panneau_prix(vue, coul, detail)
    with c2, st.container(border=True):
        panneau_tve(vue, coul)

    c1, c2 = st.columns([1.3, 1])
    with c1, st.container(border=True):
        panneau_journal(vue, coul)
    with c2, st.container(border=True):
        panneau_trajectoires(vue, coul, detail)

    c1, c2, c3 = st.columns([1.15, 1.1, 0.95])
    with c1, st.container(border=True):
        panneau_classement_backtest()
    with c2, st.container(border=True):
        panneau_walk_forward()
    with c3:
        with st.container(border=True):
            panneau_robustesse()
        with st.container(border=True):
            panneau_surface()


terminal()

with st.expander("Comprendre les métriques et les hypothèses"):
    st.markdown("""
- **Valeur nette** : ce que vaudrait la position fermée maintenant (tokens + frais non réinvestis + réserve), coûts déduits.
- **P&L / Net** : variation de la valeur nette par rapport au capital de départ (0,466 SOL au prix du démarrage).
- **Frais** : part des frais du pool gagnée quand le prix est dans la plage :
  frais du pool × (1 − 13 % protocole) × L_position / (liquidité active + L_position). Réinvestis à chaque repositionnement.
- **PI (perte impermanente)** : écart entre la position et la simple détention des tokens déposés, cumulé.
- **Coûts** : swap 0,04 % + glissement 0,1 % sur le montant échangé + 0,00002 SOL par transaction.
- **DD max (drawdown)** : pire baisse de la valeur nette depuis un sommet.
- **P(sortie)** : probabilité estimée par la TVE que le prix touche une borne avant l'horizon h.
- **ξ (forme)** : épaisseur de la queue ; ξ > 0 = queue lourde (grands mouvements plus fréquents), ξ < 0 = mouvements bornés.
  **β (échelle)** : taille typique d'un dépassement au-delà du seuil u.
- **Hors échantillon** : rendement des paramètres choisis sur une période, mesuré sur la période suivante qu'ils n'ont pas vue.
- Paper trading uniquement. Les plages étroites sont avantagées par le modèle (concurrence, MEV et délais d'exécution non
  modélisés). Ceci n'est pas un conseil en investissement.
""")
