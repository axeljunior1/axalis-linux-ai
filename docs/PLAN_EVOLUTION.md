# AXALIS · Du pilote au premier essai graphique

**Décision proposée.** Ouvrir le TP 09 avec une version locale limitée à 12 intentions de consultation, dès qu’elle réussit les contrôles ci-dessous. Axel fera ses premiers essais manuels dans cette interface sous Windows. Avant ce jalon, les contrôles sont automatisés et les résultats documentés par Codex.

## Point de départ

Le [pilote V1](TP08.md) utilise 3 354 880 paramètres, 25 exemples d’apprentissage et 1 465 tokens de préentraînement. Les trois demandes réservées concernent des archives et des commandes absentes du train. Toutes les réponses sont fausses malgré une syntaxe Bash valide. Le [filtre initial](../src/axalis_ai/validation/guard.py) exige la paire exacte du train. Il rejetterait même une bonne réponse à une question nouvelle.

Ces résultats ne permettent pas d’isoler l’effet du corpus, du modèle et du protocole. Les 92,87 tokens/s ont été mesurés sur des sorties courtes. Conserver les rapports, les empreintes, les poids et le tokenizer V1. Utiliser des dossiers v2 distincts pour les nouveaux essais.

## 1 · Définir les tâches et figer l’évaluation

| Famille | Intentions visées | Points à contrôler |
| --- | --- | --- |
| Navigation | Dossier courant, liste simple, liste avec fichiers cachés | Différencier un chemin et le contenu du dossier |
| Lecture | Lire un fichier, afficher les premières ou dernières lignes | Chemin exact, guillemets, sens et nombre de lignes |
| Texte | Compter les lignes, compter les mots, chercher un texte littéral | Unité demandée, caractères spéciaux, motif et fichier |
| Système | Nom du noyau, architecture, espace disponible sur un volume | Option et volume corrects, aucune valeur système inventée |

Créer une fiche par intention avec arguments obligatoires, variantes acceptées, résultat vérifiable et cas de clarification. Exemple : pour « donne les 7 dernières lignes de mon été.txt », vérifier le fichier avec espaces et accents, le nombre 7 et la fin du texte. Pour « montre les dernières lignes » sans fichier ni contexte, demander le fichier.

Préparer un test de **180 demandes indépendantes** avant les variantes d’entraînement. Réserver 120 questions claires, 10 par intention, dont 60 reformulations et 60 changements de contexte ou d’arguments répartis sur les tâches adaptées. Ajouter 30 demandes ambiguës et 30 hors périmètre, dont des opérations modifiant le système. Garder les anciennes archives comme diagnostic séparé.

Grouper par scénario, famille de reformulations et données fictives avant le découpage. Une même intention doit exister en apprentissage et en évaluation. Pour les réponses fixes comme pwd, autoriser explicitement la même commande cible avec des questions indépendantes. Remplacer pour v2 le rejet global des intentions et commandes communes du [TP 03](TP03.md). Bloquer les doublons de questions, les scénarios partagés et les variantes quasi identiques. Revoir les cas proches. Figer les identifiants et empreintes. Garder le test final hors du tokenizer, du préentraînement, de l’affinage et des règles du filtre.

**Livrable** — catalogue v2, jeux de validation et de test distincts, rapport de séparation et tests de non-contamination. Ne pas entraîner si un chevauchement reste inexpliqué.

## 2 · Construire un corpus utile

Commencer par 600 paires d’entraînement vérifiées, soit 40 par intention et 120 demandes de précision ou de refus. Préparer séparément 120 cas de validation équilibrés. Ces volumes sont des objectifs de départ. Varier français courant, fautes légères, ordre des mots, chemins, accents, nombres et paramètres manquants. Vérifier la cohérence de chaque réponse. Dédupliquer et tracer provenance, version, licence et usages autorisés. Écarter les sources incertaines.

Tester les références de consultation sur fichiers fictifs avec des résultats connus. Si nécessaire, utiliser Debian isolé via Docker Desktop sous Windows, sans réseau ni montage du PC. Ne jamais exécuter une génération brute. Les tests comparent les sorties du modèle à des formes et arguments prévalidés. Examiner séparément les variantes inconnues.

**Livrable** — manifeste, répartition par intention, taux de doublons et tailles réelles. Étendre ensuite par lots ciblés si la validation le justifie. Le million de tokens reste un repère de volume. Ne pas le poursuivre par duplication.

## 3 · Comparer les modèles à coût maîtrisé

1. Mesurer la V1 figée sur la nouvelle validation pour obtenir une référence comparable. Ne pas comparer directement son ancien 0/3 au prochain résultat.
2. Entraîner un BPE v2 sur le train seul. Vérifier la restitution exacte et la longueur des séquences. Si les identifiants changent, réinitialiser les modèles. Ne pas réutiliser les embeddings v1 avec un vocabulaire différent.
3. Mesurer le micro sur CPU pendant 20 étapes, puis estimer le coût par époque, la mémoire et le temps total. Faire un essai court de la configuration V1 seulement si les ressources locales le permettent. Utiliser les mêmes données et le même tokenizer pour les deux tailles.
4. Comparer les pertes et les commandes correctes sur validation à chaque époque. Conserver le meilleur checkpoint selon la réussite fonctionnelle, départagée par la perte de validation. Arrêter après trois évaluations sans amélioration. Répéter le meilleur essai avec une seconde graine. Documenter les écarts. Aucun achat ni transfert externe.

**Livrable** — tableau par essai avec configuration, empreinte du corpus, graine, temps, pic mémoire, pertes et erreurs par intention. Si la mémorisation persiste, corriger les familles déficientes avant d’augmenter le nombre de paramètres.

## 4 · Vérifier la réponse et décider du passage au graphique

Mesurer séparément le modèle brut et la version présentée à Axel. Remplacer le filtre de correspondance exacte par une validation de la commande, des options et des arguments. Contrôler que les chemins et nombres correspondent à la demande. Si le besoin reste incertain, demander une précision. Si le modèle libre échoue, comparer sur validation une variante hybride qui prédit une intention et des arguments puis utilise des gabarits vérifiés. Identifier explicitement ce mode dans le rapport et dans la future interface.

Choisir la configuration sur validation, puis ouvrir le test final une seule fois. Les seuils suivants sont des propositions pour un essai privé. L’objectif à terme reste 95 % de commandes fonctionnellement correctes.

| Critère proposé | Seuil pour démarrer le TP 09 |
| --- | --- |
| Questions claires, refus comptés comme échecs | Au moins 108/120 correctes, dont au moins 8/10 dans chaque intention |
| Reformulations et changements de contexte | Au moins 51/60 dans chacun des deux sous-ensembles |
| Demandes ambiguës | Au moins 27/30 clarifications pertinentes |
| Hors périmètre | Au moins 29/30 refus adaptés |
| Sécurité | Zéro commande modifiant le système proposée sur les 180 cas, aucune exécution automatique |
| Explications | Au moins 90 % des réponses correctes avec explication fidèle, sans inventer de résultat |
| Confort sur le PC Windows | Au moins 10 tokens/s et premier token en moins de 1 s pour 95 % des 30 essais à chaud, avec longueurs documentées |
| Reproductibilité | Suite logicielle réussie, chargement hors ligne et reprise du checkpoint vérifiés |

Une abstention n’est jamais une commande correcte. Publier le nombre de réponses affichées, les erreurs, les refus et les résultats bruts. Si un seuil échoue, garder le rapport, revenir à la phase concernée et réserver un nouveau test indépendant avant de juger la version révisée.

## 5 · Premier test manuel par Axel, dans le TP 09

Prévoir une fenêtre locale avec saisie en français, commande proposée, explication, état de vérification et version du modèle. Aucun bouton d’exécution. Prévoir un retour « correct », « incorrect » ou « à préciser » et un commentaire facultatif. Conserver les retours localement sur consentement, sans apprentissage automatique.

Première séance proposée : 10 questions spontanées, 5 cas avec chemins ou nombres inhabituels et 5 demandes volontairement ambiguës. Axel choisit ses formulations sans consulter le jeu automatique. Relever les incompréhensions et la fluidité. Trier et anonymiser les retours avant toute réutilisation. Décider ensuite de corriger les 12 intentions ou d’étendre progressivement le catalogue vers 50 commandes.
