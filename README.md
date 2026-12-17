# Simulation DeFi — LP SOL/USDC

Simulateur de position de liquidité concentrée sur le pool Orca Whirlpool SOL/USDC 0,04 %
(`Czfq3xZZDmsdGdUyrNLtRhGc47cXcZtLG4crryfu44zE`).

> **Uniquement une simulation (paper trading).** Aucun code ne se connecte à un wallet, ne demande de clé
> privée ni de seed phrase, ne signe ni n'envoie de transaction. Le projet ne fait que lire des API publiques
> (Orca, Binance) et, si tu l'actives, envoyer un message Telegram.

Il compare, sur le même capital fictif de 0,466 SOL :

- des **plages fixes** symétriques ±3 %, ±5 %, ±10 % ;
- une **plage dynamique TVE** (théorie des valeurs extrêmes) pour trois horizons : 4 h, 12 h, 24 h ;
- trois **repères** : garder 100 % SOL, garder la répartition initiale SOL/USDC, staker le SOL à 5,2 %/an.

## Contenu

| Élément | Rôle |
|---|---|
| `config.yaml` | Tous les paramètres (capital, plages, N, coûts, TVE, backtest, walk-forward, notifications) |
| `simulateur/clmm.py` | Formules de liquidité concentrée (L, montants, valeur, perte impermanente, ticks) |
| `simulateur/strategie.py` | Moteur d'une stratégie : ouverture, frais, règle de repositionnement, coûts, drawdown |
| `simulateur/tve.py` | Module TVE : excursions, filtre de régime, loi de Pareto généralisée, choix des bornes |
| `simulateur/backtest.py` | Backtest 180 j, optimisation, walk-forward, robustesse |
| `simulateur/direct.py` | Relevé en direct toutes les 15 min, journal, notification Telegram |
| `app.py` | Tableau de bord Streamlit « terminal » (français, sombre, mobile) |
| `.github/workflows/` | `releve.yml` (toutes les 15 min) et `backtest.yml` (quotidien + tests) |
| `data/` | Données enregistrées dans le dépôt (CSV + JSON) |
| `tests/` | 56 tests unitaires |

## Le modèle, simplement

### Position LP (formules Uniswap v3 / Whirlpool)
- On dépose une valeur V sur une plage [Pa, Pb] ; la liquidité vaut `L = V / (2√P − P/√Pb − √Pa)`.
  Les bornes sont arrondies aux ticks du pool (tickSpacing 4).
- **Frais gagnés** sur un intervalle, seulement dans la plage :
  `frais du pool sur l'intervalle × (1 − 13 %) × L_position / (liquidité active + L_position)`,
  avec frais du pool sur l'intervalle = frais 24 h × durée / 24 h.
  Les 13 % correspondent à la part prélevée par le protocole Orca : les « fees » de l'API sont le total payé
  par les traders.
- Les plus hauts et plus bas de chaque bougie de 15 min servent à créditer les frais **au prorata du temps
  estimé dans la plage** : une sortie de plage au cours des 15 minutes n'est pas ignorée.
- Les frais sont **réinvestis** à chaque repositionnement.
- **Repositionnement** quand le prix est hors plage depuis plus de N pas (0 = immédiat) : fermeture,
  rééquilibrage, réouverture autour du prix. Coût = (0,04 % de swap + 0,1 % de glissement) × montant échangé
  + 0,00002 SOL × 3 transactions. Une réserve de 0,56 $ (loyer) reste immobilisée tant que la position est ouverte.

### Plage dynamique TVE
1. Sur une fenêtre glissante de 90 jours de bougies de 15 min, pour chaque instant de départ, on mesure sur
   l'horizon h la **plus forte hausse** et la **plus forte baisse** : r = ln(S_t / S_0), maximum sur le chemin.
   C'est le maximum qui compte, puisque la plage est quittée dès que le prix touche une borne.
2. **Filtre de régime** : on ne garde que les périodes dont la volatilité des dernières 24 h ressemble à
   l'actuelle (entre ÷1,5 et ×1,5). S'il en reste moins de 300, on prend toute la fenêtre.
3. **Peaks over threshold** : seuil u = 95e percentile des excursions ; une loi de Pareto généralisée
   (`scipy.stats.genpareto`) est ajustée séparément sur les hausses et sur les baisses :
   `P(M > x) ≈ p_u × [1 + ξ (x − u) / β]^(−1/ξ)` au-delà de u ; en dessous, la fréquence observée.
4. À chaque ouverture ou repositionnement, pour toutes les bornes basse et haute de 1 % à 20 % (pas de 0,5 %,
   **asymétriques**), on calcule :
   - P(sortie par le haut) et P(sortie par le bas) avant h ;
   - frais attendus = frais/heure × temps attendu dans la plage (h × (1 − P(sortie)/2)) ;
   - coût attendu = P(sortie haut) × (coût de repositionnement + PI à la borne haute) + idem en bas.
   On garde les bornes qui maximisent **frais attendus − coût attendu**.
   *Ajout par rapport à la règle de départ :* une plage très étroite peut être quittée plusieurs fois
   pendant l'horizon. Le coût est alors multiplié par le nombre de sorties attendu (temps moyen de sortie
   d'une marche aléatoire = x_bas · x_haut / σ²). Sans cet ajout, le modèle choisissait toujours ±1 %.
5. Le modèle est recalibré toutes les 6 h (`tve.recalibrage_h`).

### Pilote automatique (7e stratégie)
Le « Pilote auto » ne choisit pas sa plage lui-même : il **suit la stratégie qui marche le mieux en ce moment**.
- Une fois par jour (`pilote.revision_h`), il compare le rendement des 6 autres stratégies sur les
  14 derniers jours (`pilote.fenetre_jours`).
- Si une autre stratégie fait mieux que celle qu'il suit d'au moins 0,5 point (`pilote.marge`), il **bascule** :
  il ferme sa position et la rouvre avec la règle de la nouvelle meneuse, en payant les coûts d'un
  repositionnement. La marge évite les allers-retours coûteux quand deux stratégies sont au coude à coude.
- Entre deux révisions, il se comporte exactement comme la stratégie suivie (même règle de sortie de plage).
- Au départ, sans historique, il suit `pilote.strategie_initiale` (TVE 12 h).
- Il ne regarde que le passé : son résultat en backtest est **hors échantillon** par construction. Il apparaît
  aussi dans le walk-forward (découpé sur les mêmes périodes de test).
- Chaque bascule est notée dans le journal (type « bascule », avec la raison) et envoyée sur Telegram si actif.

### Backtest
- 180 jours de bougies Binance SOLUSDT 15 min (plus la fenêtre de calibrage de la TVE, chargée avant).
- Frais du pool : pas d'historique gratuit, donc calage sur la **moyenne 30 jours de l'API Orca**.
  Rendement/TVL constant : la liquidité active est supposée constante, la TVL suit √prix, les frais aussi.
  Variante `modele_frais: volatilite` (par défaut) : les frais sont aussi proportionnels à la volatilité 24 h
  (plus de volume quand ça bouge), normalisés pour garder la même moyenne.
- **Optimisation walk-forward** : pour chaque pli, toutes les combinaisons (largeurs fixes × N,
  horizons TVE × seuil u × fenêtre × N) sont calibrées sur 60 jours, puis la meilleure est testée sur les
  30 jours suivants qu'elle n'a pas vus. Le résultat **hors échantillon** est chaîné sur tous les plis.
- **Robustesse** : le même backtest avec les frais du pool −30 %, le glissement ×2, puis les deux.

> **À lire avant d'interpréter les résultats.** Le modèle accorde aux plages étroites une part de frais
> proportionnelle à leur concentration (une plage de ±3 % touche environ 4 fois le rendement moyen du pool).
> Les plages étroites ressortent donc en tête, mais leur avantage est probablement surestimé :
> la concurrence des autres LP, le MEV, les délais d'exécution et l'évolution réelle de la liquidité ne
> sont pas modélisés, et les frais historiques sont reconstitués. Les résultats dépendent aussi beaucoup de
> la liquidité active de référence. Elle est relevée en direct, et la médiane des relevés remplace
> l'instantané dès 24 h de données. Le test de robustesse (frais −30 %) montre à quel point la marge est
> fragile. Compare toujours au direct avant de conclure. Ceci n'est pas un conseil en investissement.

## Les métriques

| Métrique | Signification |
|---|---|
| Valeur nette | Ce que vaudrait la position fermée maintenant : tokens + frais non réinvestis + réserve, coûts déjà déduits |
| Rendement net | Valeur nette / capital de départ − 1 |
| Rendement annualisé | Rendement net ramené à un an, avec capitalisation (très volatil sur des périodes courtes) |
| Frais gagnés | Part des frais du pool touchée par la position |
| Perte impermanente (PI) | Écart entre la position et la simple détention des tokens déposés, cumulé sur les repositionnements |
| Coûts | Swaps, glissement et frais réseau payés |
| Repositionnements | Nombre de fermetures/réouvertures |
| Temps dans la plage | Part du temps où le prix était dans la plage, donc où la position touchait des frais |
| Drawdown max | Pire baisse de la valeur nette depuis un sommet |
| Écart vs repère | Rendement de la stratégie moins celui du repère (100 % SOL, répartition initiale, staking) |
| P(sortie) | Probabilité estimée par la TVE que le prix touche une borne avant l'horizon h |
| ξ (xi) | Épaisseur de la queue : ξ > 0 = grands mouvements plus fréquents que prévu ; ξ < 0 = mouvements bornés |
| β (bêta) | Taille typique d'un dépassement au-delà du seuil u |
| u, p_u | Seuil des valeurs extrêmes et proportion des excursions qui le dépassent |
| En / hors échantillon | Résultat sur la période utilisée pour choisir les paramètres / sur la période suivante, jamais vue |

## Utilisation en local (Windows / PowerShell)

Sur un PC Windows ARM, utilise un Python **x64** : certaines dépendances de Streamlit n'existent pas en ARM.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m simulateur.backtest
.\.venv\Scripts\python.exe -m simulateur.direct
.\.venv\Scripts\python.exe -m streamlit run app.py
```

`python -m simulateur.backtest --rapide` saute l'optimisation et le walk-forward (environ 1 min au lieu de 2-3).

## Déploiement

### 1. Dépôt GitHub (public)

1. Crée un dépôt **public** sur GitHub. Les minutes Actions y sont illimitées ; en privé, un relevé toutes
   les 15 min dépasserait le quota gratuit (passer alors le cron à `*/30`).
2. Dans ce dossier :
   ```powershell
   git init -b main
   git add .
   git commit -m "Simulation LP SOL/USDC"
   git remote add origin https://github.com/<ton-compte>/<ton-depot>.git
   git push -u origin main
   ```
3. **Settings → Actions → General → Workflow permissions** : coche **Read and write permissions**.
   Les workflows enregistrent les données avec le `GITHUB_TOKEN` fourni automatiquement.
4. Onglet **Actions** : active les workflows si GitHub le demande, puis lance une fois à la main
   « Relevé du pool » et « Backtest quotidien » (**Run workflow**).

Notes : GitHub n'exécute pas le cron à la minute près (retards de quelques minutes, parfois un passage
sauté) ; le calcul tient compte de la durée réelle entre deux relevés. GitHub désactive les workflows
planifiés après 60 jours sans activité ; les commits de données suffisent normalement à l'éviter.

### 2. Notifications Telegram (facultatif)

1. Dans Telegram, écris à **@BotFather** → `/newbot` → note le **jeton** du bot.
2. Envoie un message à ton bot, puis ouvre `https://api.telegram.org/bot<JETON>/getUpdates` dans un navigateur :
   le nombre après `"chat":{"id":` est ton **chat id**.
3. Sur GitHub : **Settings → Secrets and variables → Actions → New repository secret** :
   `TELEGRAM_TOKEN` (le jeton) et `TELEGRAM_CHAT_ID` (le chat id).
4. Dans `config.yaml`, passe `notifications: telegram: true` et pousse le changement.

À chaque ouverture ou repositionnement, tu recevras : la stratégie, la raison, le prix, la nouvelle plage
(prix, % et ticks Orca, pour la reproduire à la main si tu le souhaites), la P(sortie) TVE, la valeur nette et
le coût.

### 3. Tableau de bord sur Streamlit Community Cloud

1. Va sur <https://share.streamlit.io> et connecte-toi avec GitHub.
2. **Create app → Deploy a public app from GitHub** : choisis le dépôt, la branche `main`, le fichier `app.py`.
   Dans **Advanced settings**, choisis Python 3.12.
3. Dans **Advanced settings → Secrets**, ajoute :
   ```toml
   DEPOT_GITHUB = "<ton-compte>/<ton-depot>"
   ```
   Le tableau de bord lit alors les données les plus récentes directement sur GitHub (toutes les 2 min),
   sans attendre un redéploiement. Le prix et la valeur des positions se rafraîchissent toutes les 30 s
   depuis l'API Orca.
4. **Deploy** : Streamlit te donne un lien `https://<nom>.streamlit.app`, lisible sur mobile.

## Repartir de zéro en direct

Supprime `data/etat.json`, `data/releves.csv`, `data/valeurs.csv`, `data/journal.csv` et `data/tve.json`,
puis pousse le changement. Le prochain relevé rouvre toutes les stratégies au prix du moment.
