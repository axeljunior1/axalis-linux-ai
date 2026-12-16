# V2 · Protocole avant entraînement

Le 17 décembre 2026, le plan est validé. Ce jalon prépare la mesure. Aucun score V2 disponible. Le [catalogue](../data/v2/catalog.json) contient 12 fiches avec deux formes de commande, un résultat attendu et un critère de clarification. Les paramètres p, q et n désignent respectivement chemin, texte littéral et nombre de lignes.

| Lot | Reformulations | Contexte ou arguments | Clarification | Hors périmètre |
| --- | ---: | ---: | ---: | ---: |
| Validation | 18 | 54 | 24 | 24 |
| Test final | 60 | 60 | 30 | 30 |

Les questions directes comptent six cas de validation et dix cas de test par intention. Les contextes variables concernent les neuf intentions avec arguments. Les trois intentions fixes utilisent exclusivement des reformulations. Dans les questions, les guillemets français délimitent les valeurs. Les scénarios sont fictifs et indépendants de la machine réelle.

## Utilisation

Le lot validation sert aux réglages. Le test est réservé au bilan final après sélection. Les deux fichiers sont versionnés pour la reproductibilité, donc visibles publiquement. Ne jamais les importer pour apprendre le BPE, entraîner le modèle, écrire un filtre de réponses ou générer les variantes du train. Le contrôle automatisé des données ne lance pas le modèle. Les [empreintes](../reports/protocol-v2.json) portent sur les fichiers UTF-8 après normalisation des fins de ligne.

L’[audit](../src/axalis_ai/evaluation/protocol.py) vérifie répartition, références, identifiants, questions normalisées et groupes. Il signale les paires entre lots dont la similarité SequenceMatcher atteint 0,80. Aucun signal sur ces deux lots. Ce seuil lexical ne détecte pas toute paraphrase. Les groupes sont des annotations initiales par famille de formulation ou combinaison intention et chemin. Revoir les scénarios avec le futur train, en particulier les questions à réponse fixe. Réutiliser les identifiants de groupe pour les variantes d’un scénario plutôt que les renommer par lot. Bloquer toute fuite inexpliquée.

## Reproduction sous Windows

Depuis la racine du dépôt, après préparation V1, lancer les commandes suivantes.

```powershell
.venv/Scripts/python.exe -m src.axalis_ai.evaluation.protocol
.venv/Scripts/python.exe -m unittest discover -s tests
.venv/Scripts/python.exe scripts/check_debian.py --v2
.venv/Scripts/python.exe scripts/check_debian.py
```

30 tests Python réussis. Les deux dernières commandes utilisent l’image Debian locale du TP 02, sans réseau ni dossier hôte monté. Le [script fixe](../scripts/references_v2.sh) vérifie les 24 formes sur 12 exemples de référence. Les variantes d’architecture et de volume sont comparées à la sortie locale. Les 31 contrôles V1 passent aussi. Aucune exécution des lignes JSONL ni des réponses d’un modèle.

## Décision suivante

Construire le jeu d’apprentissage séparé selon le [plan](PLAN_EVOLUTION.md), avec 480 exemples directs et 120 demandes à clarifier ou refuser comme cibles. Ajouter le train à l’audit et vérifier les variantes proches avant le premier apprentissage. Au moment du bilan, noter la fonction et les arguments selon les critères du catalogue. Les deux gabarits par tâche ne recensent pas toutes les réponses équivalentes.
