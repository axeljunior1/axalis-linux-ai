# AXALIS Linux AI

**[V3.4.8 · Décomposition des phrases complexes](docs/V348.md)**

**[V3.4.7 · Détecteur de modification indépendant](docs/V347.md)**

**[V3.4.6 · Négations et demandes de modification](docs/V346.md)**

**[Bilan du projet des premiers TP à la V3.4.5](docs/BILAN_AXALIS.md)**

**[V3.4.5 · Équilibre des données et vitesse](docs/V345.md)**

**[Comparaison AXALIS, TF-IDF et fastText](docs/BENCHMARK_INTENTIONS.md)**

**[V3.4.4 · Variantes et régressions](docs/V344.md)**

**[V3.4.3 · Consolidation des commandes](docs/V343.md)**

**[V3.4.2 · Intentions et options](docs/V342.md)**

**[V3.4.1 · Apprentissage des bornes et copie de segments](docs/V341.md)**

**[V3.4 · Expérience de copie par attention et limites](docs/V34_RESULTATS.md)**

**[Copie V3.3 · Incertitude et clarifications](docs/V33.md)** · [Contexte et nombres](docs/V32.md) · [Version précédente](docs/V31.md)

**[V2.5 · Corpus et vérifications](docs/V25.md)**

**[Hybride V2.1 · Résultats et limites](docs/V21.md)** · **[Feuille de route validée](docs/FEUILLE_DE_ROUTE.md)**

20 intentions de consultation dans le mode hybride. Le [modèle neuronal expérimental V3](docs/V3.md) peut inventer des chemins. Il se charge si ses poids sont disponibles. Les données de test sont synthétiques.

**[Interface de test Windows · Guide TP 09](docs/TP09.md)**. Avec les poids locaux V2 disponibles, ouvrir Demarrer.cmd puis choisir Guide. Pour fermer le serveur, utiliser Arreter.cmd.

**V2 évaluée sous Windows.** La variante hybride réussit 114/120 demandes claires. Deux critères de dialogue restent sous les seuils. Les Transformers seuls obtiennent 0/72 en validation. [Bilan V2](docs/V2_RESULTATS.md) · [Voir un exemple d’apprentissage](docs/V2_EXEMPLE.md).

[Plan d’évolution avant les essais graphiques sous Windows](docs/PLAN_EVOLUTION.md)

**Ancien pilote V1 sous Windows.** Zéro réponse correcte sur les trois questions réservées. Ne pas utiliser les sorties brutes pour administrer une machine. [Résultats et limites](docs/TP08.md).

Pour repartir d’un clone, suivre les TP 01 et 03 avant les tests complets. Le tokenizer est versionné. Pour recréer les poids locaux absents de Git, suivre les TP 06 et 07. Si les poids existent, lancer directement le dialogue depuis la racine avec `.venv/Scripts/python.exe -m src.axalis_ai.inference.chat`. Quitter avec /fin. Par défaut, la CLI refuse les réponses qu’elle ne peut pas vérifier.

À partir d’une question en français, proposer une commande Bash pour Debian ou Kali et expliquer son effet. En V1, l’utilisateur garde la main sur toute exécution.

> « Combien me reste-t-il de RAM ? » → `free -h`. Lire la colonne `available` de la ligne mémoire. Exemple cible, sans génération par un modèle.

## Reprendre le travail

Commencer par [l’état du projet](docs/ETAT.md). Les [règles de contribution](AGENTS.md) précisent comment maintenir la documentation. Consulter le [cahier des charges original](docs/AXALIS_LINUX_AI.md) pour les spécifications détaillées.

## Organisation

| Chemin | Contenu prévu |
| --- | --- |
| `configs/` | Paramètres des variantes micro et V1 |
| `data/sources.jsonl` | Une entrée par source, avec licence, URL, révision, date et fichiers |
| `data/raw/`, `data/processed/` | Corpus locaux, exclus de Git |
| `data/fixtures/` | Petits exemples reproductibles pour les tests |
| `src/axalis_ai/` | Données, tokenizer, modèle, entraînement, inférence, évaluation et validation |
| `scripts/`, `tests/` | Commandes reproductibles et tests |
| `checkpoints/`, `reports/` | Poids locaux et comptes rendus de mesures |
| `docs/` | Suivi, inventaire et référence initiale |

## Parcours

1. Vérifier la machine et PyTorch sur CPU.
2. Définir les intentions Linux et tracer les sources.
3. Dédupliquer et séparer les données par groupes.
4. Apprendre un tokenizer BPE sur le seul ensemble d’entraînement.
5. Construire un Transformer causal à poids aléatoires.
6. Mesurer la variante micro avant tout entraînement long.
7. Affiner sur les dialogues puis tester en ligne de commande.
8. Mesurer la qualité du modèle seul avant tout ajout d’un vérificateur.

## Reproduire le TP 01 sur Windows

Depuis la racine du dépôt, avec Python 3.12 et PowerShell, dans un dossier sans environnement existant, exécuter les commandes suivantes. Attendre la fin de chaque étape. Seule l’installation des paquets nécessite le réseau.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --no-compile -r requirements.txt
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m unittest discover -s tests -v -p test_cpu.py
```

Cette commande isole les deux tests CPU du TP 01. Pour relancer les tests, seule la dernière ligne est nécessaire. Le [compte rendu du TP 01](docs/TP01.md) détaille les mesures et les limites.

## Catalogue Linux

Le [bilan du TP 02](docs/TP02.md) décrit les statuts, la provenance et les tests Debian. Consulter le [catalogue](data/catalog.jsonl) et les [exemples français/Bash](data/fixtures/linux.jsonl).

## Préparer le corpus sous Windows

Lancer `.venv/Scripts/python.exe src/axalis_ai/data/prepare.py` depuis la racine. Le [TP 03](docs/TP03.md) détaille les 25 exemples d’entraînement, 3 de validation et 3 de test. Le [rapport](reports/dataset-v1.json) permet de vérifier la reproduction hors ligne.

### [TP 04 · Tokenizer BPE par octets](docs/TP04.md)

507 tokens dans le vocabulaire après 246 fusions. Les 31 dialogues passent le test de décodage exact.

### [TP 05 · Transformer causal](docs/TP05.md)

Le micro compte 396 672 paramètres et la V1 en compte 3 354 880. Les quatre tests du Transformer passent.

### [TP 06 · Préentraînement pilote sur CPU](docs/TP06.md)

Pilote V1 de 50 étapes sur CPU en 7,02 s. La perte sur les exemples vus passe de 6,19 à 3,25. Reprise exacte validée sur micro.

### [TP 07 · Dialogue expérimental](docs/TP07.md)

150 étapes de dialogue. La perte de validation augmente de 4,40 à 4,84. La CLI fonctionne, les réponses restent peu fiables.

### [TP 08 · Évaluation et décision](docs/TP08.md)

Pilote V1 terminé sous Windows. 26 tests logiciels réussis, 0/3 commandes correctes sur les archives. Le filtre refuse les trois réponses.

### [V2 · Protocole des essais](docs/V2_PROTOCOLE.md)

Douze intentions et 300 demandes réservées. Les contrôles portent sur les données et les références. Les résultats V2 sont disponibles en tête de page.
