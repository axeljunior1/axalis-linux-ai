# AXALIS Linux AI — Bilan des premiers TP à la V3.4.5

20 décembre 2026 · Projet local sous Windows · Point d’étape avant la V3.4.6

**Ce que nous avons construit.** AXALIS est un assistant spécialisé qui transforme une demande en français en proposition de commande Linux. Il peut aussi demander une précision ou refuser une demande hors périmètre. L’utilisateur garde la main sur l’exécution.

**Ce que les essais montrent.** Un petit modèle local peut reconnaître des formulations nouvelles et réutiliser les arguments fournis. Sur 903 demandes de commande synthétiques, la V3.4.3 réussit 792 commandes seule (87,7 %) et 816 avec des règles (90,4 %). Les erreurs les plus instructives apparaissent quand quelques mots inversent le sens de la demande.

**Décision.** Nous gardons la V3.4.3 comme référence expérimentale. La V3.4.5 améliore le dialogue sur les anciens tests, mais échoue sur les deux nouvelles formulations à refuser. Les moteurs de l’interface locale restent inchangés.

## 1. Du premier prototype à l’assistant spécialisé

| Étape | Travail réalisé | Ce que nous en avons appris |
|---|---|---|
| TP 1 à 8 | Préparation de Windows et de PyTorch sur CPU, définition des intentions, création des données, découpage du texte, entraînement d’un petit Transformer et tests en ligne de commande. | Le premier pilote obtient 0/3 sur les questions réservées. Ce premier essai valide la chaîne technique, mais trois questions ne suffisent pas pour estimer la qualité. |
| V2, V2.1 et TP 9 | Ajout de règles, de contrôles et d’une interface locale avec guide de prise en main. | L’hybride V2 réussit 114/120 demandes claires. Le dialogue ambigu reste difficile. Ce lot plus restreint ne se compare pas directement aux tests V3. |
| V2.5 à V3.4 | Constitution d’un corpus français, contrôle de commandes de référence dans Docker, puis passage de 5 098 à 20 000 dialogues d’entraînement. Étude des chemins, nombres et motifs. | Un modèle peut choisir le bon outil et recopier un mauvais chemin. Il faut mesurer les deux capacités séparément. |
| V3.4.1 à V3.4.3 | Séparation de l’extraction des arguments et de la reconnaissance de l’intention. Comparaison du réseau seul et du réseau assisté. | Cette séparation permet de localiser les erreurs et de remplacer un composant pour le comparer aux autres. |
| V3.4.4 à V3.4.5 | Ajout de 312 exemples, comparaison de trois méthodes de classification, variation de la fréquence des exemples et accélération sur CPU. | Améliorer une famille de demandes peut dégrader une autre. Le choix du modèle dépend de ce que l’on mesure. |

## 2. Comment AXALIS apprend et répond

Prenons deux demandes illustratives portant sur le même fichier.

| Demande | Commande attendue |
|---|---|
| « Trie les lignes de ventes.csv et garde les doublons. » | `sort -- ventes.csv` |
| « Trie les lignes de ventes.csv et ne garde pas les doublons. » | `sort -u -- ventes.csv` |

Pendant l’apprentissage, chaque exemple associe une formulation à une réponse attendue. Le réseau ajuste ses paramètres pour réduire ses erreurs. Il exploite des mots, des groupes de mots, des fragments de mots et des indices de négation. Il ne dispose pas d’un dictionnaire français complet.

À la réception d’une question, un composant repère le chemin. Un autre choisit l’intention, ici trier en conservant ou en retirant les doublons. Le système complète ensuite une structure de commande connue. Il peut donc traiter un nom de fichier inédit. Une commande entièrement nouvelle demande d’étendre ce qu’on lui enseigne.

Le **mode neuronal** utilise les décisions apprises et un rendu déterministe. Le **mode hybride** ajoute des règles pour contrôler ou corriger certaines décisions. Une règle peut récupérer une erreur ou bloquer une demande légitime. Les deux modes sont évalués séparément.

## 3. Pourquoi les acquis changent

L’image d’une courbe ajustée à un nuage de points est utile. Chaque exemple influence l’ajustement. Si l’on répète davantage certains exemples, leurs erreurs pèsent plus dans l’apprentissage. La courbe peut mieux suivre ces points tout en s’éloignant d’autres. Pour AXALIS, ce sont les paramètres qui bougent sous l’effet de l’erreur à réduire. Aucune médiane des exemples n’est calculée.

En V3.4.5, nous avons présenté chaque nouvel exemple une, trois ou huit fois par passage sur les données. Sur 902 questions de validation, ces choix donnent respectivement 739, **745** et 734 bonnes réponses. Trois répétitions remportent le meilleur total. Une seule répétition réussit toutefois huit commandes de plus, avec moins de clarifications et de refus corrects.

### Résultats sur les mêmes quatre lots de test

| Réseau seul | Commandes /903 | Clarifications /120 | Refus /120 | Total /1 143 |
|---|---:|---:|---:|---:|
| V3.4.3 | **792** | 108 | 77 | 977 |
| V3.4.4 | 774 | 108 | 82 | 964 |
| V3.4.5 | 789 | **114** | **84** | **987** |

La V3.4.5 regagne 15 bonnes commandes en nombre par rapport à la V3.4.4. Face à la V3.4.3, elle perd trois commandes, gagne six clarifications et sept refus, soit dix bonnes réponses supplémentaires au total. Sur le plus ancien lot, elle reste à 240/300 contre 257/300 pour la référence.

Ces variations sont compatibles avec un changement d’équilibre entre les exemples. Une seule initialisation a été utilisée pour cette comparaison, et le nombre de mises à jour varie avec les répétitions. Nous ne pouvons donc pas attribuer toute la différence à une cause unique.

## 4. Ce que révèle le nouveau test

Nous avons réservé 18 formulations, chacune déclinée avec cinq chemins. Sur les 35 paires de demandes opposées, une paire compte uniquement si les deux commandes sont exactes.

| Variante | Commandes /70 | Paires /35 | Clarifications /10 | Refus /10 |
|---|---:|---:|---:|---:|
| V3.4.3 neuronale | 53 | 24 | 10 | 5 |
| V3.4.5 neuronale | 53 | 19 | 10 | 0 |
| V3.4.5 assistée | 50 | 20 | 10 | 10 |

**Deux modèles peuvent réussir autant de commandes et comprendre différemment les oppositions.** La V3.4.5 manque notamment les demandes de suppression après un tri et d’ajout de ligne. L’assistance récupère les dix refus, au prix de trois commandes correctes. Dix cas représentent ici seulement deux formulations. Il serait prématuré de généraliser ce taux à toutes les demandes de modification.

## 5. Fallait-il utiliser un composant existant ?

Nous avons remplacé uniquement le classificateur d’intentions. Les trois méthodes utilisent les mêmes exemples pondérés, le même extracteur et le même rendu, sans assistance supplémentaire.

| Méthode | Commandes exactes /903 | Fichiers avec extracteur | Classement médian |
|---|---:|---:|---:|
| AXALIS V3.4.3 | **792** | 2,83 Mo | 0,546 ms |
| TF-IDF et régression logistique | 769 | **2,43 Mo** | 1,271 ms |
| fastText | 762 | 2,58 Mo | **0,056 ms** |

AXALIS donne le plus de commandes exactes dans cet essai. TF-IDF est le plus compact et fastText le plus rapide. Les tailles excluent les bibliothèques et ne correspondent pas à la RAM consommée. Les temps concernent uniquement la classification.

Dans un essai distinct sur la V3.4.5, une variante NumPy a réduit le temps médian de classement de 0,452 à 0,276 ms, soit 39 % de moins. Les 1 233 décisions observées sont identiques. L’effet sur le temps de réponse complet de l’application reste à mesurer.

## 6. Ce que nous pouvons conclure avant la suite

- **Acquis.** Nous savons entraîner, tester et comparer localement des modèles spécialisés. Les 98 tests logiciels passent. Ils contrôlent le code et ne garantissent pas la justesse de chaque réponse.
- **Limites.** Les questions sont synthétiques. Des noms de fichiers différents peuvent masquer une même formulation. Les résultats ne mesurent ni la compréhension générale du français ni la fiabilité en usage réel. Les prédictions restent du texte. Docker sert à vérifier des références contrôlées.
- **Priorité proposée.** Recueillir des demandes humaines inédites, avec des paires qui changent de sens par une négation et des phrases qui combinent consultation et modification. Garder ces questions hors entraînement. Comparer plusieurs initialisations en suivant séparément les commandes, les paires et les refus.
- **Décisions différées.** La mémoire conversationnelle et le passage à 3,5 millions de paramètres restent en attente. Les essais actuels ne permettent pas de conclure qu’un modèle plus grand résoudrait ces erreurs.

## Pour vérifier les résultats

[Premiers essais](https://github.com/axeljunior1/axalis-linux-ai/blob/main/docs/TP08.md) · [Bilan V2](https://github.com/axeljunior1/axalis-linux-ai/blob/main/docs/V2_RESULTATS.md) · [Guide de l’interface](https://github.com/axeljunior1/axalis-linux-ai/blob/main/docs/TP09.md) · [Corpus et copie](https://github.com/axeljunior1/axalis-linux-ai/blob/main/docs/V34_RESULTATS.md) · [Comparaison des composants](https://github.com/axeljunior1/axalis-linux-ai/blob/main/docs/BENCHMARK_INTENTIONS.md) · [Protocole V3.4.5](https://github.com/axeljunior1/axalis-linux-ai/blob/main/docs/V345.md) · [Mesures détaillées](https://github.com/axeljunior1/axalis-linux-ai/blob/main/reports/test-v345.json)
