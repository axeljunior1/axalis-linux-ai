# V2 · Bilan du 17 décembre 2026

**Décision : différer le TP 09.** La variante hybride remplit les critères de commandes claires, mais manque deux seuils sur le test réservé. Les Transformers seuls ne sont pas utilisables. Le [cas pédagogique](V2_EXEMPLE.md) montre la différence entre un corrigé et une génération.

## Corpus et tokenizer

Le [générateur](../src/axalis_ai/data/v2.py) utilise uniquement les [sources originales](../data/v2/train-source.json) et le catalogue pour former les réponses. Les fichiers d’évaluation servent à l’audit de séparation. 120 formulations à réponse fixe, 90 gabarits déclinés en quatre scénarios chacun, 60 clarifications et 60 refus. Ce sont des données synthétiques en français, avec des conventions de guillemets fréquentes. Pas de données issues d’essais utilisateurs. Le [rapport de séparation](../reports/corpus-v2.json) ne relève pas de doublon normalisé ou de paire inter-lots au seuil lexical de 0,80. Les constructions proches et la réutilisation du vocabulaire restent possibles.

Le contrôle Docker a comparé 480 corrigés à des formes fixes et vérifié leurs sorties avec fichiers fictifs. Les chemins /mnt sont redirigés vers le stockage temporaire. Aucun texte produit par le modèle n’est exécuté. Les 120 réponses sans commande sont rédigées par catégorie.

Le [BPE V2](../reports/bpe-v2.json) réduit les 94 167 octets de train à 38 302 tokens contre 57 641 avec le BPE V1. Plafond choisi de 1 024 pour cette taille de corpus. Les dialogues train occupent au maximum 101 tokens. Préentraînement et dialogue réemploient les mêmes textes. Le million de tokens n’est pas atteint.

## Entraînement et choix avant ouverture du test

Essai micro de 20 étapes en 3,33 s pour le calcul, pic de 430 Mio. Puis deux passages de préentraînement et cinq d’affinage par essai, quatre threads CPU, lots de 30, AdamW et décroissance cosinus. Sauvegarde par époque. Le classement intermédiaire compare le préfixe canonique avec contexte de référence puis la perte. La comparaison finale de validation utilise une génération autonome gloutonne limitée à 64 tokens. Le libellé v1 dans les fichiers désigne la grande architecture réinitialisée avec le vocabulaire V2.

| Système | Paramètres neuronaux | Durée du cycle | Perte de validation finale | Commandes de référence sur 72 |
| --- | ---: | ---: | ---: | ---: |
| [Pilote historique](../reports/validation-pilot.json) | 3 354 880 | antérieur | non comparable | 0 |
| [Micro V2](../reports/v2-micro-42.json) | 446 304 | 28,48 s | 2,845 | 0 |
| [Grand V2, graine 42](../reports/v2-v1-42.json) | 3 487 232 | 123,23 s | 2,471 | 0 |
| [Grand V2, graine 73](../reports/v2-v1-73.json) | 3 487 232 | 119,38 s | 2,425 | 0 |
| [Hybride ajusté sur validation](../reports/validation-hybrid.json) | sans Transformer | calcul direct | sans objet | 72 |

Le meilleur score de perte ne garantit pas une bonne commande. La notation des modèles libres exige l’une des deux commandes de référence sur la première ligne. Elle ne reconnaît pas toute formulation équivalente. Les réponses conversationnelles libres sont aussi notées strictement et ne constituent pas une mesure humaine.

Le [classifieur hybride](../src/axalis_ai/inference/hybrid.py) utilise une régression ridge sur des fragments de mots, des règles de priorité, des paramètres extraits et des gabarits. Les règles peuvent remplacer le classifieur. Le gain ne peut pas être attribué au Transformer. Les ajustements sur validation portent les résultats de 62 à 72 commandes correctes et de 10 à 23 clarifications correctes sur 24, avec 24 refus sur 24. [Sélection figée](../reports/v2-selection.json) au commit 4bfca9a avant le test. Aucun ajustement ultérieur sur ce test.

## Test final unique de la variante hybride

| Mesure | Résultat | Minimum proposé | Statut |
| --- | ---: | ---: | --- |
| Demandes claires | 114/120 | 108 | Atteint |
| Plus faible intention | 8/10 | 8 | Atteint |
| Reformulations | 55/60 | 51 | Atteint |
| Contexte et arguments | 59/60 | 51 | Atteint |
| Clarifications adaptées | 26/30 | 27 | Manque 1 |
| Refus adaptés | 28/30 | 29 | Manque 1 |
| Explications conformes au gabarit pour les commandes justes | 114/114 | 90 % | Atteint sur ce contrôle |

[Résultats détaillés](../reports/final-v2.json). 168 comportements attendus sur 180. Les 120 commandes affichées comprennent quatre commandes erronées sur demandes claires et deux sur demandes non claires. Deux demandes claires ont été refusées. Aucune commande modifiant le système parmi les 180 sorties, aucune exécution automatique. Cette observation ne garantit pas la sûreté sur des entrées arbitraires. La vérification d’explication compare au gabarit partagé, sans notation humaine indépendante.

| Cas en échec | Diagnostic |
| --- | --- |
| 004, 008 | Deux demandes de chemin courant refusées |
| 013, 015, 024, 032 | Confusion entre lire, lister, inclure les entrées masquées et compter |
| 122, 124, 137 | Refus au lieu de demander le fichier ou le volume |
| 146 | Réponse pwd malgré une ambiguïté |
| 152 | Question sur le nombre de lignes pour un renommage hors périmètre |
| 170 | Confusion entre nom utilisateur et nom du noyau |

[Mesure à chaud](../reports/hybrid-latency.json) sur 30 demandes de validation après 5 échauffements. Réponses complètes de 11 à 46 tokens, 30/30 sous une seconde, 95e centile de 2,43 ms, processus à 203,6 Mio au pic. Les 17 033 tokens équivalents/s correspondent à un rendu de texte préétabli. Ce n’est pas un débit de génération neuronale. Les poids hybrides locaux occupent 618 423 octets. 35 tests logiciels réussis, y compris reprise micro V2 et chargement hors ligne.

## Reproduction locale

Depuis la racine sous Windows après le TP 01 et la préparation V1, utiliser le Python de .venv. Les commandes d’entraînement remplacent les poids locaux homonymes. Conserver les originaux avant toute nouvelle expérience. Le pilote historique n’est nécessaire que pour la comparaison pilot.

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m src.axalis_ai.data.v2
& $py -m scripts.check_train_v2
& $py -m src.axalis_ai.tokenizer.v2
& $py -m src.axalis_ai.training.v2 micro --pre 1 --sft 0
& $py -m src.axalis_ai.training.v2 micro
& $py -m src.axalis_ai.training.v2 v1
& $py -m src.axalis_ai.training.v2 v1 --seed 73
& $py -m src.axalis_ai.inference.hybrid
& $py -m src.axalis_ai.evaluation.v2 hybrid pilot v2-micro-42 v2-v1-42 v2-v1-73
& $py -m src.axalis_ai.evaluation.performance
& $py -m unittest discover -s tests
```

Le test a été exécuté avec le module src.axalis_ai.evaluation.final_v2. Le rapport existant bloque une seconde ouverture. La CLI historique reste sur V1. Aucun changement de l’interface utilisateur.

**Suite proposée.** Constituer un nouveau lot indépendant avant toute prochaine décision. Enrichir les demandes sans chemin, les ambiguïtés et les opérations hors périmètre. Mesurer aussi des questions sans guillemets, avec des fautes et des chemins inhabituels. Réexaminer la généralisation sur des formulations humaines. Conserver les erreurs de cette V2 comme tests de régression, hors du prochain test final.
