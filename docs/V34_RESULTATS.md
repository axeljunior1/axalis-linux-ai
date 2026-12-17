# V3.4 · Expérience de copie par attention

## Corpus et séparation

Le [générateur](../src/axalis_ai/data/v34.py) reprend les 5 098 dialogues AXALIS du [corpus V2.5](V25.md), les [28 formulations V3.2](../data/extra-v32.txt) et des combinaisons supplémentaires de chemins, motifs, nombres et guillemets. Aucune conversation privée ni documentation externe intégrée. Les 14 136 nouvelles demandes paramétrées sont complétées par 766 variantes contextualisées de questions sans paramètres. Ces variantes ont une diversité limitée. Les nouveaux chemins comportent tous un suffixe numérique dans le nom, ce qui diffère des réserves.

| Palier cumulé | Tokens de dialogue BPE V2 |
|---|---:|
| 5 098 | 454 564 |
| 10 000 | 926 400 |
| 20 000 | 1 890 509 |

Le comptage somme question, saut de ligne et réponse, sans séparateurs entre fiches. Le corpus comprend 566 groupes de formulations. Le nombre de lignes ne mesure pas à lui seul la diversité. Les textes sources, BPE et lots sont identifiés par [empreintes SHA-256](../reports/corpus-v34.json).

Les [phrases réservées](../data/reserve-v34.txt) se divisent en deux lots de 420 cas chacun. Chaque lot comprend dix demandes par intention, soit 190 avec chemins et 110 sans argument, puis 60 clarifications et 60 refus. Chaque groupe décline cinq situations, pour 84 groupes par lot. Les doublons normalisés, les chemins partagés entre lots et les formulations masquées proches selon SequenceMatcher sont contrôlés. Cette mesure ne garantit pas la séparation sémantique. Les références du test sont accessibles au contrôle des données, jamais à l’entraînement ou à la sélection.

[Contrôle Docker](../src/axalis_ai/data/check_v34.py) des [19 315 commandes distinctes](../reports/check-v34.json) reconstruites sur liste fermée dans Debian isolé sans réseau ni montage du PC. Les fichiers témoins incluent assez de lignes pour les demandes jusqu’à 99. Aucune prédiction du modèle exécutée.

## Entraînement supervisé

Le [pilote](../src/axalis_ai/training/v34.py) utilise deux variantes micro initialisées de zéro, 256 tokens de contexte, vocabulaire local de 1 024, même ordre pour les graines 73, 42 et 19, quatre threads CPU, AdamW et lots de 24 regroupés par longueur. Les dix premiers lots de chaque entraînement servent de mesure initiale. Un premier essai interrompu pour une perte non finie a été écarté. Le masquage des symboles réservés a été corrigé et les six entraînements ont démarré depuis zéro.

Chaque tranche apporte les nouveaux exemples jusqu’au palier suivant et deux répétitions des exemples sans arguments déjà disponibles. Les taux successifs valent 0,0015, 0,001 et 0,0006. Le budget de tokens est apparié entre architectures à chaque palier. Le volume de données, le nombre de mises à jour et le taux évoluent ensemble. On ne peut donc pas attribuer la progression entre paliers au seul volume. Ce protocole diffère aussi des quatre passages de V3. Les commandes sont apprises avec explication. Les clarifications et refus visent chacun une phrase standard courte.

Le [décodeur](../src/axalis_ai/model/copy34.py) classique prédit le prochain token. La variante copie combine cette distribution avec une attention sur les tokens de la question. Un poids appris règle le mélange à chaque étape. Deux coefficients entraînables favorisent les positions dont les tokens précédents correspondent aux derniers tokens produits. Les positions de la réponse sont interdites à la copie. Le [cache de décodage](../src/axalis_ai/inference/cached34.py) réutilise clés et valeurs. Aucun gabarit Bash ni correction externe appliqués aux deux modèles.

## Notation et décision

[Validation](../src/axalis_ai/evaluation/v34.py) par génération gloutonne, au maximum 128 tokens. Comparaison exacte de la première ligne et, séparément, de toute la réponse. L’utilitaire correspond au premier mot. Chaque argument attendu doit apparaître parmi les mots lus par shlex. Cela ne garantit pas sa position. Une ligne non vide distincte des deux phrases de dialogue est comptée comme proposition, même si sa syntaxe est invalide. Les deux catégories de dialogue exigent la phrase complète. Les mesures de perte pendant l’entraînement utilisent le préfixe correct, à distinguer du décodage libre.

Choix du profil et du palier par moyenne des commandes exactes sur les trois graines, puis chemins exacts et moins de propositions erronées en cas d’égalité. La graine médiane sur les commandes est retenue pour le [test final](../src/axalis_ai/evaluation/final_v34.py). La référence structurée Copie 3.3 est mesurée séparément avec ses catégories de dialogue ramenées aux phrases standard. Sa comparaison textuelle complète est donc à interpréter avec précaution.

## Reproduction sous Windows

Depuis la racine du projet, avec l’environnement existant, les données V2.5 générées, le BPE V2, les poids Copie 3.3 et l’image Docker locale axalis-v21-check. Les poids et lots générés restent hors Git. Les nouvelles exécutions remplacent les résultats V3.4 locaux.

```powershell
.venv/Scripts/python.exe -m src.axalis_ai.data.v34
.venv/Scripts/python.exe -m src.axalis_ai.data.check_v34
.venv/Scripts/python.exe -m src.axalis_ai.training.v34
.venv/Scripts/python.exe -m src.axalis_ai.evaluation.v34
.venv/Scripts/python.exe -m src.axalis_ai.evaluation.errors_v34
.venv/Scripts/python.exe -m src.axalis_ai.evaluation.final_v34
.venv/Scripts/python.exe -m unittest discover -s tests
```

[Entraînements](../reports/train-v34.json) · [Validation](../reports/validation-v34.json) · [Diagnostic](../reports/errors-v34.json) · [Test](../reports/test-v34.json)

## Résultats du 17 décembre 2026

Chaque entraînement a traité 2 146 221 tokens avec les répétitions, marqueurs et réponses standardisées. Les temps moyens cumulés hors préparation et validation sont de 135 secondes pour le classique à 458 592 paramètres et de 161 secondes avec copie à 464 899 paramètres. Le pic mémoire cumulé du processus atteint 505,3 Mio. Les validations libres ont parfois tourné en parallèle sur le PC. Les temps sont donc indicatifs.

| Validation, commandes /300 | Classique, moyenne ± écart type | Avec copie, moyenne ± écart type |
|---|---:|---:|
| 5 098 exemples | 0 ± 0 | 1 ± 1,7 |
| 10 000 exemples | 10,3 ± 6,0 | 10 ± 1,0 |
| 20 000 exemples | 35 ± 9,5 | 41,7 ± 16,1 |

Au dernier palier les paires classique et copie obtiennent 41 et 60, 24 et 30, puis 40 et 35. L’avantage moyen observé reste incertain. Aucun des six modèles à ce palier ne récupère de chemin complet. Le candidat retenu avec copie, graine 19, réussit 35 commandes fixes et aucune des 190 commandes paramétrées. Parmi ces dernières, 70 commencent par le mauvais utilitaire, 36 ont le bon utilitaire avec erreur de syntaxe shlex et 84 échouent sur le chemin après analyse. Le résultat ne permet pas de conclure que la taille du réseau est le facteur limitant.

| Test de 420 demandes | Génératif V3.4 | Copie structurée V3.3 |
|---|---:|---:|
| Commandes exactes /300 | 43 | 237 |
| Bon utilitaire /300 | 147 | 244 |
| Chemins /190 | 0 | 175 |
| Nombres /20 | 5 | 15 |
| Motifs /10 | 0 | 10 |
| Commande et explication exactes /300 | 26 | 237 |
| Clarifications /60 | 0 | 59 |
| Refus /60 | 3 | 51 |
| Propositions erronées / propositions | 369/412 | 23/260 |

Sur 60 demandes de validation chronométrées individuellement avec deux threads, médiane 84 ms et 95e centile 182 ms. Parmi les huit sorties du rapport de test examinées, pwd est exact mais son explication répète un mot. La demande sur la taille disque produit un début d’explication correct puis incohérent. La demande de début de fichier reçoit tail. Les 78 erreurs de guillemets sur 300 demandes de commande rendent le résultat impropre à un usage pratique.

**Décision.** Aucun remplacement dans l’interface. Les seuils de 50 % de commandes et 90 % de chemins ne sont pas atteints. Les commandes progressent encore entre les paliers, sans plateau établi. Différer les essais à 3,49 et 10 millions. Prochain essai proposé sur un nouveau lot, apprendre explicitement les positions de début et de fin d’un argument, comparer la copie de segments entiers à celle de tokens et retirer la corrélation entre suffixe numérique et nouveaux chemins. Conserver un témoin sans correction. Les 70 tests logiciels passent, ce qui ne valide pas les prédictions.
