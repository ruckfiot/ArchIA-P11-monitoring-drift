# P11 · Monitoring et détection de drift

**Module :** Architectures de l'IA, ESEO Paris-Vélizy, 5e année, parcours Data & IA, 2026–2027
**Sujet :** P11, monitoring et détection de dérive (drift)
**Binôme :** Hugo BEN OLIEL, Téano LETEURTRE
**Version de remise :** le SHA du commit remis est indiqué avec le lien déposé sur Moodle.

> Question directrice : un service d'IA peut continuer à répondre vite et sans erreur alors que ses prédictions sont devenues fausses. Quelle architecture de monitoring détecte cette dégradation silencieuse, à quel coût, et avec quel modèle ?

Le cas d'usage est un **détecteur d'intrusion réseau (IDS)** entraîné sur NSL-KDD. Un IDS qui ne reconnaît pas une nouvelle attaque continue à fonctionner normalement tout en la laissant passer : c'est exactement la dérive silencieuse que le monitoring doit voir.

---

## Sommaire

1. [Démarrage rapide](#1-démarrage-rapide)
2. [Gates de validation G0 à G6](#2-gates-de-validation-g0-à-g6)
3. [Tableau KPI final](#3-tableau-kpi-final)
4. [G0 · Cadrage et cahier des charges](#4-g0--cadrage-et-cahier-des-charges)
5. [Architecture](#5-architecture)
6. [G1 · Données et modèle baseline](#6-g1--données-et-modèle-baseline)
7. [G2 · Protocole, profiling et goulot](#7-g2--protocole-profiling-et-goulot)
8. [G3 · Optimisation : baseline vs variante](#8-g3--optimisation--baseline-vs-variante)
9. [G4 · Déploiement](#9-g4--déploiement)
10. [G5 · Monitoring et détection de dérive](#10-g5--monitoring-et-détection-de-dérive)
11. [G6 · Décision, limites et travaux futurs](#11-g6--décision-limites-et-travaux-futurs)
12. [Organisation du dépôt](#12-organisation-du-dépôt)
13. [Contributions, sources et intégrité](#13-contributions-sources-et-intégrité)

---

## 1. Démarrage rapide

Prérequis : Python 3.13 (version testée ; NumPy 2.4 demande au moins Python 3.11), environ 1 Go de RAM, aucun GPU. Instructions testées depuis un clone neuf, dans un environnement virtuel vierge (Linux).

```bash
git clone https://github.com/ruckfiot/ArchIA-P11-monitoring-drift.git
cd ArchIA-P11-monitoring-drift
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# 1. Données : télécharge NSL-KDD (KDDTrain+, KDDTest+) dans data/
python scripts/prepare_data.py

# 2. Modèles : baseline (100 arbres) et variante retenue (20 arbres), avec leur fiche
python scripts/train.py --config configs/baseline.json
python scripts/train.py --config configs/variante.json

# 3. Inférence : une entrée d'exemple -> une sortie JSON (+ une ligne de log dans logs/)
python -m app.cli predict --input examples/requete_attaque.json
python -m app.cli predict --input examples/requetes_lot.json
python -m app.cli predict --input examples/requete_invalide.json    # test d'erreur : code de retour 1

# 4. Tests (nominal + erreurs + dérive + alertes + CLI), environ 1 s
pytest -q

# 5. Benchmark réduit (environ 30 s) puis complet (environ 2 min)
python scripts/benchmark.py --quick
python scripts/benchmark.py
python scripts/bench_parallelism.py

# 6. Monitoring : rejoue des flux avec dérive, écrit logs, indicateurs et journal d'alertes
python scripts/monitor.py --quick                               # S0 et S3, 1 graine, environ 1 min
python scripts/monitor.py --scenarios S0 S1 S2 S3               # 5 graines, environ 15 min
```

Exemple de sortie de l'étape 3 :

```json
{ "status": "ok", "prediction": 1, "confidence": 1.0, "error": null, "label": "attaque", "latency_ms": 5.4 }
```

Les sorties sont écrites dans `models/`, `logs/` et `results/local/`. Les **mesures de référence du rapport** viennent de l'exécution sur Google Colab (dossier [`results/colab/`](results/colab/), notebooks dans [`notebooks/`](notebooks/)). Une reproduction complète faite avec les scripts sur une autre machine est rangée dans [`results/local/`](results/local/).

---

## 2. Gates de validation G0 à G6

| Gate | Question | Statut | Preuves |
|---|---|---|---|
| **G0** Cadrage | À quoi répond le système ? | **PASS** | [§4](#4-g0--cadrage-et-cahier-des-charges) cahier des charges et cibles chiffrées ; [`notebooks/P11_notebook1_cadrage_baseline.ipynb`](notebooks/P11_notebook1_cadrage_baseline.ipynb) |
| **G1** Baseline | Que vaut la référence ? | **PASS** | [`scripts/train.py`](scripts/train.py), [`configs/baseline.json`](configs/baseline.json), [`results/colab/results_nb1.json`](results/colab/results_nb1.json), [`results/colab/model_card.json`](results/colab/model_card.json), [§6](#6-g1--données-et-modèle-baseline) |
| **G2** Profiling | Où est le goulot ? | **PASS** | [`scripts/benchmark.py`](scripts/benchmark.py), [`scripts/bench_parallelism.py`](scripts/bench_parallelism.py), [`results/colab/results_nb2.json`](results/colab/results_nb2.json) (décomposition de la latence), mesures brutes [`results/local/`](results/local/), [§7](#7-g2--protocole-profiling-et-goulot) |
| **G3** Optimisation | Qu'améliore-t-on ? | **PASS** | 12 variantes + CPU vs GPU : [`results/colab/nb5_variantes.csv`](results/colab/nb5_variantes.csv), [`results/colab/results_nb5.json`](results/colab/results_nb5.json), [`results/colab/results_nb6.json`](results/colab/results_nb6.json), [§8](#8-g3--optimisation--baseline-vs-variante) |
| **G4** Déploiement | Comment l'utiliser ? | **PASS** | [`app/cli.py`](app/cli.py), [`examples/`](examples/), tests nominal et erreur [`tests/`](tests/), [§9](#9-g4--déploiement) |
| **G5** Monitoring | Comment détecter un problème ? | **PASS** | [`src/p11/drift.py`](src/p11/drift.py), [`src/p11/alerts.py`](src/p11/alerts.py), [`configs/monitoring.json`](configs/monitoring.json), [`scripts/monitor.py`](scripts/monitor.py), [`results/colab/nb4_tableau_detection.csv`](results/colab/nb4_tableau_detection.csv), [`results/local/`](results/local/), [§10](#10-g5--monitoring-et-détection-de-dérive) |
| **G6** Décision | Quel compromis retenir ? | **PASS** | [§3](#3-tableau-kpi-final) tableau KPI, [§11](#11-g6--décision-limites-et-travaux-futurs), schéma [`docs/architecture.png`](docs/architecture.png), instructions testées ([§1](#1-démarrage-rapide)) |

---

## 3. Tableau KPI final

Mesures de référence : Google Colab Pro, CPU AMD EPYC 7B12 (notebooks 2 et 5). Reproduction : scripts du dépôt sur une autre machine (Intel Xeon 2,3 GHz, 4 cœurs), voir [§7](#7-g2--protocole-profiling-et-goulot).

| KPI | Unité / définition | Cible (G0) | Baseline (100 arbres) | Variante retenue (20 arbres) | Statut variante | Type | Preuve |
|---|---|---|---|---|---|---|---|
| Qualité | accuracy, validation (trafic connu) | ≥ 95 % | 99,90 % | 99,89 % | atteint | mesuré | [`results_nb5.json`](results/colab/results_nb5.json) |
| Latence p95 | ms par requête, modèle seul, 1 thread | < 10 ms | 9,71 ms | 6,26 ms | atteint | mesuré | [`results_nb5.json`](results/colab/results_nb5.json) |
| Latence p95 service | ms, validation + inférence + log | < 10 ms | 8,97 ms (Colab) · 5,97 ms (repro) | 3,94 ms (repro) | atteint | mesuré | [`results_nb2.json`](results/colab/results_nb2.json), [`results/local/`](results/local/) |
| Débit unitaire | requêtes/s, 1 requête à la fois, 1 thread | ≥ 100 req/s * | 121 req/s (Colab) | 288 req/s (repro) | atteint | mesuré | idem |
| Débit par lots | requêtes/s, lots de 1 000 | information | 59 500 req/s | 157 500 req/s | — | mesuré | [`results_nb5.json`](results/colab/results_nb5.json) |
| Taille artefact | Mo, modèle sérialisé (pickle/joblib) | ≤ 5 Mo * | 8,5 Mo | 1,75 Mo | atteint (baseline : non) | mesuré | [`nb5_variantes.csv`](results/colab/nb5_variantes.csv) |
| Mémoire pic | Mio, RSS du processus Python complet | ≤ 512 Mio * | 326 à 372 Mo (Colab, flux) | 337 Mio (repro, 2 modèles chargés) | atteint | mesuré | [`results_nb2.json`](results/colab/results_nb2.json), [`results/local/`](results/local/) |
| Erreurs service | % de requêtes en échec | ≤ 1 % | 0,56 % | 0,5 % | atteint | mesuré (0,5 % de requêtes malformées injectées volontairement) | [`results_nb2.json`](results/colab/results_nb2.json) |
| Surcoût du monitoring | % de latence en plus | < 20 % | −1,2 % (log, dans le bruit) + 1,2 % (calcul de dérive amorti) | idem | atteint | mesuré | [`results_nb2.json`](results/colab/results_nb2.json), [`results_nb4.json`](results/colab/results_nb4.json) |
| Temps de détection | alerte modèle avant que l'accuracy (fenêtre 500) passe sous 95 %, scénario S3 | 5 graines sur 5 ** | 5/5 | 5/5 (alerte 800 à 1 400 requêtes après le début de la dérive, accuracy < 95 % à 1 500) | atteint | simulé (flux rejoué) | [`results_nb5.json`](results/colab/results_nb5.json), [`results/local/`](results/local/) |
| Fausses alertes | flux avec alerte avant la dérive (5 S0 + 15 débuts de S1 à S3) | 0 | 0/20 | 0/20 | atteint | simulé | [`nb4_tableau_detection.csv`](results/colab/nb4_tableau_detection.csv), [`monitoring_variante_resume.csv`](results/local/monitoring_variante_resume.csv) |

\* Cibles **ajoutées après les premières mesures**, lors de l'adaptation au guide du projet final (qui demande une cible mémoire et une cible de débit). Elles sont dérivées du cahier des charges initial : 100 req/s est l'inverse de la limite de 10 ms ; 5 Mo et 512 Mio correspondent à un boîtier de sonde réseau modeste (voir [§9](#9-g4--déploiement)). La baseline ne respecte pas la cible de taille, ce qui est dit tel quel.
\** Cible **reformulée** en cours de projet : la première version (« alerter en moins de 3 fenêtres de 500 ») était mal adaptée à une dérive progressive. Le seuil d'accuracy à 95 % est celui du cahier des charges ; il tombe à 1 500 requêtes sur S3, soit exactement 3 fenêtres de 500, donc l'exigence n'a pas été assouplie.

---

## 4. G0 · Cadrage et cahier des charges

**Utilisateur :** l'équipe d'un SOC (centre opérationnel de sécurité) qui exploite un IDS.
**Entrée :** une connexion réseau décrite par 41 features (durée, protocole, service, octets, compteurs, taux d'erreurs…), au format JSON.
**Sortie :** `normal` ou `attaque`, avec une confiance, en temps réel ; et, côté monitoring, des alertes graduées (avertissement / critique) à destination du SOC.
**Usage :** chaque connexion est classée à la volée ; les indicateurs de dérive sont calculés par fenêtres de requêtes, hors du chemin critique.

| Contrainte | Seuil | Justification |
|---|---|---|
| Latence par requête (p95) | < 10 ms | ordre de grandeur d'un service interactif ; le monitoring ne doit pas devenir le goulot |
| Accuracy de la baseline sur trafic connu | ≥ 95 % | un IDS doit être fiable sur le trafic qu'il connaît |
| Taux d'erreurs du service | ≤ 1 % | au-delà, le problème est technique et passe avant toute analyse de dérive |
| Surcoût du monitoring | < 20 % | sinon la surveillance dégrade le service qu'elle protège |
| Temps de détection d'une dérive | alerte avant que l'accuracy passe sous 95 % | moment où le service ne respecte plus son propre cahier des charges |
| Fausses alertes sur flux sans dérive | aucune | une alerte qui sonne pour rien finit par être ignorée |
| Débit unitaire, taille, mémoire | ≥ 100 req/s, ≤ 5 Mo, ≤ 512 Mio | ajoutées à l'adaptation au guide final (voir note du §3) |

Ce cahier des charges a été fixé le 15 décembre 2026, avant les comparaisons, dans le notebook 1. Les deux évolutions (cible de détection reformulée, cibles débit/taille/mémoire ajoutées) sont signalées au §3.

---

## 5. Architecture

### Schéma logique

![Architecture : chemin temps réel et chemin de monitoring](docs/architecture.png)

Deux chemins séparés : le **chemin temps réel** traite chaque requête (validation, inférence, réponse, une ligne de log) ; le **chemin de monitoring** lit les logs par fenêtres, calcule les indicateurs des trois niveaux et alimente l'`AlertManager`. Ce découplage garantit que la surveillance ne ralentit pas les réponses.

| Niveau | Question | Indicateurs | Ce qu'il voit / ne voit pas |
|---|---|---|---|
| Système | Le service fonctionne-t-il ? | latence p50/p95, taux d'erreurs par type, débit, CPU, RAM | voit pannes et clients bogués ; reste vert pendant une dérive |
| Données | Le trafic ressemble-t-il à l'entraînement ? | part des features en dérive (test KS, correction de Bonferroni), part des features avec PSI > 0,25 | voit tout changement d'entrée, même sans impact sur les prédictions |
| Modèle | Les prédictions sont-elles toujours bonnes ? | PSI des probabilités prédites, % d'attaques prédites, confiance, accuracy différée | voit l'impact sur les décisions ; l'accuracy demande des étiquettes |

### Schéma matériel et déploiement visé

```mermaid
flowchart LR
    subgraph Site["Site surveillé (on-premise)"]
        TAP["Sonde / miroir de port<br/>flux réseau"] --> FE["Extraction des 41 features<br/>(hors périmètre du projet)"]
        subgraph Box["Serveur CPU x86, 1 cœur dédié à l'inférence"]
            SVC["PredictionService<br/>validation + RF 20 arbres<br/>1,75 Mo, p95 &lt; 10 ms"] --> LOG[("Logs CSV<br/>~1 Ko / requête")]
            LOG --> MON["Processus de monitoring<br/>KS / PSI par fenêtre<br/>~50 ms / fenêtre"]
        end
        FE --> SVC
    end
    MON -->|alertes| SIEM["SIEM / SOC"]
    SIEM -.->|échantillon étiqueté,<br/>ré-entraînement validé| Box
```

Mesures faites sur : Google Colab Pro, runtime CPU, **AMD EPYC 7B12** (Zen 2, x86_64, virtualisé), 4 cœurs physiques / 8 logiques, L3 16 Mio, 54,75 Go de RAM, Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3 ([`results/colab/env.json`](results/colab/env.json)). Comparaison GPU : runtime T4 de Colab, Tesla T4 16 Go, CPU hôte Intel Xeon 2,0 GHz 2 cœurs, cuML 26.06 ([`results/colab/env_nb6.json`](results/colab/env_nb6.json)).

---

## 6. G1 · Données et modèle baseline

**Données : NSL-KDD** ([source](https://www.unb.ca/cic/datasets/nsl.html), copie utilisée : [defcom17/NSL_KDD](https://github.com/defcom17/NSL_KDD), téléchargée par `scripts/prepare_data.py`). 125 973 connexions d'entraînement, 22 544 de test, 41 features (3 catégorielles). Cible binaire normal / attaque.

- Découpage : 80 % entraînement / 20 % validation stratifiée (graine 42) dans KDDTrain+. La validation sert de trafic « normal » et de référence du monitoring.
- KDDTest+ sert de **dérive naturelle** : il contient 17 types d'attaques absents de l'entraînement (16,6 % des lignes). Le modèle n'en détecte que 26 %.
- Pourquoi NSL-KDD : référence en détection d'intrusion, tabulaire, taille raisonnable, et une dérive réelle déjà présente. Écartés : KDD Cup 99 (doublons massifs), CIC-IDS2017 (plusieurs Go, loin du cœur du sujet), données synthétiques (pas de réalisme).

**Modèle : Random Forest (scikit-learn)**, encodage one-hot des 3 catégorielles avec `handle_unknown='ignore'` (une valeur inconnue ne fait pas planter le service). Robuste, rapide sur CPU, peu de réglages. Écartés : régression logistique (trop simple), XGBoost (gain marginal, une dépendance de plus), réseau de neurones (sans apport pour le monitoring).

| Fiche du modèle | Baseline | Variante retenue |
|---|---|---|
| Arbres / profondeur | 100 / illimitée (max observée 43) | 20 / illimitée (max observée 42) |
| Nœuds (équivalent des paramètres) | 105 622 | 21 746 |
| Comparaisons par prédiction (moyenne) | ≈ 1 044 | ≈ 216 |
| Features après encodage | 121 | 121 |
| Format | pickle/joblib scikit-learn ; seuils float64, entrées float32 | idem |
| Taille sérialisée | 8,5 Mo | 1,75 Mo |
| Accuracy validation / KDDTest+ | 99,90 % / 77,1 % | 99,89 % / 76,3 % |
| Entraînement (tous les cœurs) | 2,6 s | 0,80 s |

Fiches générées par `scripts/train.py` (`models/*_fiche.json`) ; valeurs identiques entre Colab et la reproduction locale (mêmes versions, même graine).

---

## 7. G2 · Protocole, profiling et goulot

**Protocole** ([`scripts/benchmark.py`](scripts/benchmark.py)) : mêmes 500 requêtes de validation pour toutes les configurations, envoyées une par une ; 20 appels d'échauffement ; 3 répétitions en ordre alterné ; on rapporte la médiane (p50) et le p95 avec leur écart-type entre répétitions, le débit, la taille et la mémoire pic (RSS du processus, `ru_maxrss`). Inférence sur 1 thread (`n_jobs=1`). Mesures brutes conservées en CSV.

**Où part le temps d'une requête** (service, baseline, Colab, [`results_nb2.json`](results/colab/results_nb2.json)) :

| Étape | Temps | Part |
|---|---|---|
| Validation + mise en DataFrame | 0,72 ms | 8,6 % |
| Inférence Random Forest | 7,66 ms | **91,3 %** |
| Log | 0,01 ms | 0,1 % |

**Goulot : l'inférence du Random Forest.** Le monitoring ne coûte presque rien (log dans le bruit, calcul de dérive amorti à 0,10 ms par requête). Pour gagner en latence, il faut agir sur la taille de la forêt. Une fois la forêt réduite, le goulot se déplace vers le prétraitement (conversion pandas, one-hot, contrôles de scikit-learn) : sur des matrices déjà encodées, 10 arbres répondent en 1,5 ms (notebook 6).

**Parallélisme et batching** (séance 3, [`scripts/bench_parallelism.py`](scripts/bench_parallelism.py)) : un arbre de décision est une suite de comparaisons dépendantes (peu de calcul, accès mémoire irréguliers), mais les arbres sont indépendants entre eux et les requêtes aussi. Pour une requête isolée, répartir 20 arbres sur plusieurs threads coûte plus en synchronisation qu'il ne rapporte, d'où `n_jobs=1` ; le parallélisme sert à l'entraînement (tous les cœurs) et au traitement par lots. Le batching vectorise l'inférence : un lot de 1 000 requêtes atteint 157 500 req/s avec la variante, contre quelques centaines de req/s une par une, mais ferait attendre chaque connexion, ce qui est incompatible avec un IDS temps réel. Mesuré avec la variante ([`results/local/`](results/local/), `parallelisme_*.json`, machine de reproduction) :

| Taille du lot | 1 thread : temps / débit | Tous les cœurs (4) : temps / débit |
|---|---|---|
| 1 | 2,44 ms / 410 req/s | 15,5 ms / 65 req/s |
| 100 | 2,77 ms / 36 000 req/s | 16,0 ms / 6 300 req/s |
| 1 000 | 4,45 ms / 225 000 req/s | 15,5 ms / 65 000 req/s |
| 10 000 | 20,9 ms / 477 000 req/s | 24,5 ms / 408 000 req/s |

Pour une requête, le multithreading rend l'inférence **6 fois plus lente** (création et synchronisation des threads pour 20 petits arbres) : le choix `n_jobs=1` est confirmé. Le temps d'un lot reste presque constant jusqu'à 1 000 requêtes : le coût est dominé par des frais fixes par appel, que le batching amortit.

**Reproduction** sur une autre machine (Intel Xeon 2,3 GHz, 4 cœurs, scripts du dépôt) :

| Configuration | p50 | p95 | Débit unitaire |
|---|---|---|---|
| baseline, modèle seul | 4,47 ms | 5,81 ms | 211 req/s |
| baseline, service avec monitoring | 5,01 ms | 5,97 ms | 195 req/s |
| variante, modèle seul | 2,47 ms | 3,11 ms | 393 req/s |
| variante, service avec monitoring | 3,40 ms | 3,94 ms | 288 req/s |

Les valeurs absolues diffèrent de Colab (machine plus rapide et moins partagée), mais les conclusions sont les mêmes : la variante divise la latence par environ 1,5 à 1,6 et la taille par 4,8, sans perte de qualité. Sur Colab, la p95 de la baseline varie de 8,2 à 10,4 ms selon la charge de la machine partagée : on ne compare donc des variantes qu'au sein d'une même exécution.

---

## 8. G3 · Optimisation : baseline vs variante

**Variantes testées** (notebook 5, mêmes données, même jeu de test, mêmes 500 requêtes de mesure, 3 répétitions) : 100, 50, 20 ou 10 arbres × profondeur illimitée, 20 ou 12. Tableau complet : [`results/colab/nb5_variantes.csv`](results/colab/nb5_variantes.csv), figure : [`results/figures/nb5_compromis_variantes.png`](results/figures/nb5_compromis_variantes.png).

**Règle de choix**, fixée avant de regarder le classement : (1) respecter le cahier des charges ; (2) perdre au plus 0,1 point d'accuracy ; (3) le monitoring doit rester efficace : sur S3, 5 graines, l'alerte modèle doit tomber avant le passage de l'accuracy sous 95 % ; (4) prendre la plus rapide, ou la plus légère si deux variantes sont à moins de 0,1 ms.

| Mesure | Baseline (100 arbres) | Variante (20 arbres) | Évolution |
|---|---|---|---|
| Accuracy validation | 99,90 % | 99,89 % | −0,02 pt |
| Accuracy KDDTest+ (dérive) | 77,1 % | 76,3 % | −0,9 pt |
| Latence p50 | 8,17 ms | 4,21 ms | −48 % |
| Latence p95 | 9,71 ms | 6,26 ms | **−36 % (speedup ×1,55)** |
| Débit, lots de 1 000 | 59 500 req/s | 157 500 req/s | ×2,6 |
| Nœuds | 105 622 | 21 746 | −79 % |
| Taille | 8,5 Mo | 1,75 Mo | **compression ×4,8** |
| Entraînement | 2,6 s | 0,80 s | −69 % |

**Lecture.**
- Les arbres sont redondants : sur NSL-KDD, la plupart votent la même chose. En garder 20 fait passer la marge sous la limite de 10 ms de 0,3 ms à 3,7 ms.
- **Pourquoi pas 10 arbres**, à peine plus rapides (p95 6,15 ms) : ils alertent trop tard sur 2 graines sur 5 (à 1 600 requêtes, après le passage sous 95 % à 1 500). Avec moins d'arbres, les probabilités prédites sont plus grossières et le PSI des prédictions réagit moins vite. Optimiser le modèle ne doit pas casser le monitoring.
- Optimiser ne corrige pas la dérive : toutes les variantes restent vers 77 % sur KDDTest+. Seul un ré-entraînement, déclenché par le monitoring, peut corriger cela.

**CPU vs GPU** (notebook 6, runtime T4, mêmes matrices encodées en float32, [`results_nb6.json`](results/colab/results_nb6.json)) :

| Mesure | CPU (scikit-learn) | GPU T4 (cuML) |
|---|---|---|
| 1 requête, 10 arbres | 1,55 ms | 0,74 ms |
| 1 requête, 100 arbres | 8,57 ms | 0,68 ms |
| Entraînement, 100 arbres | 6,29 s | 1,05 s |
| Accuracy val / KDDTest+, 10 arbres | 99,87 % / 77,3 % | 99,81 % / 75,7 % |

Notre hypothèse de départ (« une requête est trop petite pour amortir un GPU ») est **réfutée** : cuML exécute toute la forêt en un lancement. On garde pourtant le CPU : le gain est inférieur à 1 ms sur une latence de service de 4 à 6 ms, la limite de 10 ms est déjà tenue, le prétraitement reste sur CPU, et un GPU coûte bien plus cher et se déploie mal sur site. Le GPU serait utile pour ré-entraîner vite après une alerte (×6) ou analyser de gros volumes de journaux.

---

## 9. G4 · Déploiement

**Pipeline séparé en étapes** : chargement (`p11.model.load`), prétraitement et validation (`PredictionService._validate` : features présentes, types, NaN), inférence (`predict_proba`, one-hot inclus), post-traitement (classe, confiance, libellé) et journalisation.

**Interface** : CLI [`app/cli.py`](app/cli.py), une requête (objet JSON) ou un lot (liste JSON) ; sortie JSON ; code de retour 0 si tout est valide, 1 si une requête est en erreur, 2 si le modèle est absent. Chaque appel ajoute des lignes à `logs/requetes_cli.csv`.

**Tests** ([`tests/`](tests/), `pytest -q`, 15 tests, environ 1 s, sans téléchargement) : cas nominal ; feature manquante, texte à la place d'un nombre, NaN (le service renvoie une erreur typée et la journalise, sans planter) ; catégorie inconnue acceptée ; lot mixte ; indicateurs de dérive ; persistance et hystérésis des alertes ; CLI nominale, en lot et en erreur.

| Choix | Décision | Justification |
|---|---|---|
| CPU ou GPU | CPU | mesuré au §8 : gain GPU < 1 ms, inutile au regard de la cible, coût et déploiement sur site défavorables |
| Temps réel ou batch | inférence temps réel, monitoring en batch par fenêtre | un IDS répond à chaque connexion ; une dérive n'a de sens que sur une fenêtre |
| Edge ou Cloud | Edge / on-premise | modèle de 1,75 Mo, pas de GPU, et des données réseau sensibles qu'on préfère garder sur site |
| Interface | CLI dans le projet, API (FastAPI) en production | la CLI évite de mêler la latence réseau à la mesure ; d'autres outils du SOC devront appeler le service |
| Calcul de dérive | processus séparé, asynchrone | environ 50 ms par fenêtre : négligeable, mais inutile de le faire payer à la requête qui clôt la fenêtre |

**Budgets Edge (séance 5).** Mémoire : modèle 1,75 Mo, processus complet environ 340 Mio (dont l'essentiel pour Python, pandas et scikit-learn) ; un runtime allégé (ONNX) le réduirait fortement. Calcul : environ 216 comparaisons par prédiction ; à 300 req/s, cela fait environ 65 000 comparaisons/s, très loin de la capacité d'un seul cœur. Latence : p95 de 3,9 à 6,3 ms selon la machine, pour un budget de 10 ms. **FPGA** : un Random Forest se prête bien au FPGA (comparaisons à seuil fixe, arbres en parallèle), mais ce n'est pas pertinent ici : un cœur CPU tient déjà la cible avec de la marge, et le goulot restant est le prétraitement. Ces budgets sont des **estimations** déduites des mesures, pas des mesures physiques.

---

## 10. G5 · Monitoring et détection de dérive

**Scénarios** (flux de 15 000 requêtes, dérive à partir de la requête 5 000, montée linéaire jusqu'à 10 000, 0,5 % de requêtes malformées injectées, 5 graines) :

| Scénario | Ce qui change | Type de dérive |
|---|---|---|
| S0 | rien | aucune (mesure des fausses alertes) |
| S1 | volumes ×3, durées ×3, compteurs ×2 | data drift (covariate shift) |
| S2 | part d'attaques de 47 % à 90 % | prior shift (campagne d'attaque) |
| S3 | le trafic KDDTest+ (attaques inconnues) remplace peu à peu le trafic connu | dérive réelle : concept + data drift |

S1 et S2 sont **simulées** ; S3 utilise des **données réelles** rejouées.

**Le piège silencieux.** Quand le trafic passe de la référence à KDDTest+, l'accuracy chute de 99,9 % à 78 %, alors que la latence p95 (9,20 → 9,12 ms), le taux d'erreurs (0,56 → 0,50 %) et le débit (environ 120 req/s) ne bougent pas. Un monitoring limité au système aurait tout affiché en vert. Figure : [`results/figures/dashboard_apercu_derive.png`](results/figures/dashboard_apercu_derive.png).

**Choix des indicateurs** (notebook 3, [`nb3_choix_indicateurs.csv`](results/colab/nb3_choix_indicateurs.csv)) :

| Indicateur | Max sans dérive (S0) | S1 | S2 | S3 | Verdict |
|---|---|---|---|---|---|
| Part des features en dérive (KS) | 0 | 0,105 | 0,487 | 0,408 | retenu (données) : jamais de faux positif |
| Part des features avec PSI > 0,25 | 0,024 | 0,073 | 0,317 | 0,054 | variante : signal faible sur S3 |
| PSI maximal sur les features | 0,256 | 1,85 | 0,84 | 0,67 | écarté : dépasse 0,25 sans dérive |
| PSI des prédictions | 0,036 | 0,135 | 1,081 | 0,823 | retenu (modèle) : rapport signal/bruit de 23 sur S3 |

**Temps de détection** (persistance 2, médiane sur 5 graines, requêtes après le début de la dérive, [`nb4_tableau_detection.csv`](results/colab/nb4_tableau_detection.csv)) :

| Indicateur | Fenêtre | S1 | S2 | S3 | Flux détectés | Fausses alertes /20 |
|---|---|---|---|---|---|---|
| KS (données) | 500 | 2 000 | 2 000 | 3 000 | 100 % | 0 |
| PSI (données) | 500 | 5 000 | 4 500 | non détecté | 67 % | 0 |
| PSI des prédictions | 200 | 2 600 | 2 200 | **1 200** | 100 % | 0 |

Sans persistance (1 fenêtre), les fenêtres de 200 donnent des fausses alertes (3 flux sur 20 pour KS, 1 pour le PSI des prédictions) ; la persistance de 2 les élimine. Figure : [`results/figures/nb4_compromis_detection.png`](results/figures/nb4_compromis_detection.png) (la ligne rouge à 1 500 requêtes y est notée « 3 fenêtres de 500 », ancienne formulation de la même cible).

**Règle d'alerte retenue** ([`configs/monitoring.json`](configs/monitoring.json)) :

| Niveau | Condition | Fenêtre | Gravité | Action proposée |
|---|---|---|---|---|
| Système | latence p95 > 10 ms ou erreurs > 1 %, 2 fenêtres de suite | 500 | critique | intervention technique |
| Données | ≥ 2 features en dérive KS, 2 fenêtres de suite | 500 | avertissement | analyser les features qui bougent |
| Modèle | PSI des prédictions ≥ 0,1, 2 fenêtres de suite | 200 | critique | étiqueter un échantillon, préparer un ré-entraînement |
| Modèle (différé) | accuracy < 95 % sur échantillon étiqueté | 500 | critique | ré-entraîner |

Une alerte ne repasse « normale » qu'après 5 fenêtres consécutives sous le seuil (hystérésis) : sans cela, le PSI des prédictions, qui oscille autour du seuil dans S1, provoquait 6 allers-retours en 9 000 requêtes.

**Résultat du scénario avec le modèle retenu** (S3, 5 graines) : alerte modèle à 1 400 / 1 000 / 1 200 / 800 / 1 200 requêtes après le début de la dérive, avant le passage de l'accuracy sous 95 % (1 500) dans les 5 cas ; aucune alerte sur S0. Reproduit **à l'identique** par `scripts/monitor.py` (mêmes alertes, à la requête près), avec en plus S1 et S2 et aucune fausse alerte sur les 20 flux : voir [`results/local/`](results/local/) (`monitoring_variante_resume.csv`, `monitoring_variante_journal_alertes.csv`, exemple de logs et d'indicateurs par fenêtre).

---

## 11. G6 · Décision, limites et travaux futurs

**Décision.** On déploie un Random Forest de **20 arbres** (profondeur illimitée) **sur CPU**, en **temps réel**, sur site, derrière une API, avec un monitoring à trois niveaux calculé hors du chemin critique : KS sur les features (fenêtres de 500) pour les données, PSI des prédictions (fenêtres de 200) pour le modèle, persistance de 2 fenêtres et hystérésis de 5. Tous les KPI du §3 sont atteints par cette architecture.

**Pourquoi cette architecture plutôt que les alternatives testées.**
- Le monitoring système seul ne voit pas la dérive (accuracy à 78 % avec latence et erreurs stables).
- Côté données, KS bat PSI : plus rapide, sans faux positif, aucun flux raté, alors que PSI rate un flux sur trois sur S3.
- Le PSI des prédictions détecte la dérive dangereuse 2,5 fois plus vite que les indicateurs sur les données, sans attendre d'étiquettes.
- 20 arbres plutôt que 100 : −36 % de latence, ×4,8 en taille, sans perte de qualité ; plutôt que 10 : l'alerte arriverait trop tard.
- CPU plutôt que GPU : le gain mesuré est réel mais inutile ici.

**Limites.**
- 5 répétitions seulement : zéro fausse alerte sur 20 flux ne garantit pas un taux nul en production.
- S1 et S2 sont simulées ; seule S3 vient de données réelles. Toutes supposent une dérive subie : un attaquant qui connaît le monitoring pourrait faire dériver son trafic plus lentement que nos fenêtres ne le voient, ou injecter des requêtes pour fausser un ré-entraînement automatique ; l'échantillon de ré-entraînement doit donc être validé par le SOC.
- La marge de détection sur S3 est faible (100 à 700 requêtes) ; une dérive plus brutale laisserait moins de temps.
- Les flux sont rejoués en micro-lots : dans `scripts/monitor.py`, la latence par fenêtre est la latence amortie, et les alertes système s'appuient sur le benchmark unitaire.
- Les journaux contiennent des données réseau : en production, accès restreint et durée de conservation limitée.
- NSL-KDD date de 1999 ; la machine Colab est partagée (écarts-types de latence jusqu'à 0,7 ms).

**Travaux futurs.** Automatiser la boucle complète (alerte → étiquetage d'un échantillon → ré-entraînement → validation → redéploiement) ; accélérer le prétraitement (encodage NumPy, export ONNX) ; exposer le service en FastAPI pour mesurer la latence de bout en bout ; tester une détection adaptative (ADWIN, Page-Hinkley) ; rejouer une dérive provoquée volontairement par un attaquant.

---

## 12. Organisation du dépôt

```
ArchIA-P11-monitoring-drift/
├── README.md              # ce rapport, point d'entrée
├── requirements.txt       # versions de l'exécution de référence
├── configs/               # baseline.json, variante.json, monitoring.json (seuils et règles)
├── src/p11/               # data, model, service (PredictionService), drift (KS/PSI, scénarios), alerts, env
├── app/cli.py             # interface d'inférence
├── scripts/               # prepare_data, train, benchmark, bench_parallelism, monitor
├── tests/                 # tests nominal, erreurs, dérive, alertes, CLI
├── examples/              # entrées de démonstration (normale, attaque, lot, invalide)
├── results/
│   ├── colab/             # résultats bruts de référence (JSON/CSV des notebooks, environnements)
│   ├── local/             # reproduction avec les scripts (mesures brutes, logs, journal d'alertes)
│   └── figures/           # tableaux de bord et graphiques
├── notebooks/             # les 6 notebooks exécutés sur Colab (démarche détaillée)
├── docs/                  # schéma d'architecture, rapport PDF de la première version
├── data/ models/ logs/    # générés par les scripts (non versionnés)
```

**Notebooks** (complémentaires, exécutés sur Google Colab Pro ; données attendues dans `MyDrive/P11_drift/data`) : 1 cadrage et baseline · 2 service et logs · 3 dérive KS/PSI · 4 alertes et détection · 5 optimisation et déploiement · 6 CPU vs GPU (runtime T4). Les scripts du dépôt reprennent le même code (`src/p11/`) pour une reproduction hors Colab.

---

## 13. Contributions, sources et intégrité

| Partie | Responsable |
|---|---|
| Cadrage, choix techniques, baseline (notebook 1) | Hugo BEN OLIEL |
| Service et logs, flux simulé (notebook 2) | Téano LETEURTRE |
| Dérive et indicateurs KS / PSI (notebook 3) | Hugo BEN OLIEL |
| Règles d'alerte et temps de détection (notebook 4) | Téano LETEURTRE |
| Optimisation, déploiement, CPU vs GPU (notebooks 5 et 6) | Hugo BEN OLIEL |
| Dépôt, scripts reproductibles, README, schéma | Hugo BEN OLIEL et Téano LETEURTRE |

**Sources.** NSL-KDD : Tavallaee, Bagheri, Lu, Ghorbani, *A Detailed Analysis of the KDD CUP 99 Data Set*, IEEE CISDA 2009 ; données du Canadian Institute for Cybersecurity (UNB), usage académique. Bibliothèques : scikit-learn, SciPy (test KS), pandas, NumPy, cuML (RAPIDS) pour la comparaison GPU. Cours : *Architectures de l'IA*, ESEO 2026–2027, séances 1 à 7.

**Aide IA.** Un assistant IA (Claude, Anthropic) a été utilisé pour aider à écrire le code, exécuter les expériences et rédiger la documentation. Les choix, les mesures et leur analyse ont été vérifiés par le binôme ; toutes les mesures proviennent des exécutions conservées dans `results/`.
