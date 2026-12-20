# Journal des décisions

## 2026-12-20 · [Décomposition V3.4.8](V348.md)

La variante hybride réussit 60/60 nouvelles paires, mais perd cinq commandes historiques en solde. Maintien en terminal expérimental.

## 2026-12-20 · [Détecteur V3.4.7](V347.md)

Les poids historiques restent figés. Les refus historiques passent de 77 à 102 sur 120. Le moteur reste expérimental car seulement 30 des 60 lectures du nouveau test sont exactes.

## 2026-12-20 · [Négations V3.4.6](V346.md)

Les paires mixtes progressent de 5 à 35 sur 60. Les trois graines régressent sur les commandes antérieures. Maintien de V3.4.3 et préparation du test humain local.

## 2026-12-20 · [Bilan avant la V3.4.6](BILAN_AXALIS.md)

Synthèse des TP et comparaison des scores recalculés depuis les rapports V3.4.5. La référence reste V3.4.3.

## 2026-12-20 · [Équilibre V3.4.5](V345.md)

Trois répétitions récupèrent 15 commandes sur les lots antérieurs. Conserver V3.4.3 vu les refus manqués. Accélération CPU expérimentale vérifiée sur 1 233 questions.

## 2026-12-20 · [Benchmark](BENCHMARK_INTENTIONS.md)

Sur 1 143 demandes synthétiques, garder la référence neuronale V3.4.3. Les alternatives réduisent la taille mais proposent davantage de commandes erronées.

## 2026-12-20 · [Variantes V3.4.4](V344.md)

Égalité sur les nouvelles commandes, recul sur deux anciens lots. V3.4.3 reste la référence expérimentale.

## 2026-12-20 · [Consolidation V3.4.3](V343.md)

Le réseau gagne 11 commandes sur 201. La variante assistée atteint 85,1 %. Maintien des moteurs locaux et report du modèle plus grand.

## 2026-12-17 · Intentions V3.4.2

175 commandes exactes sur 201. Les refus restent instables et le filtre bloque des réponses correctes. Garder les moteurs actuels. [Mesures et protocole](V342.md).

## 2026-12-17 · Copie de segments V3.4.1

181/190 chemins mais 102/190 commandes au test. Garder les moteurs actuels et travailler la reconnaissance des tâches. [Protocole et résultats](V341.md).

## 2026-12-17 · Bilan V3.4

Six entraînements à budget apparié. Aucun chemin exact au test pour le Transformer avec copie. Moteurs existants conservés, priorité aux segments entiers. [Résultats et protocole](V34_RESULTATS.md).

## 2026-12-17 · Priorité au Transformer

Mémoire différée. Le profil de 3,49 millions prend 505 s contre 113 s pour le micro sans gain sur les commandes exactes. [Cadre V3.4](V34.md) pour isoler les effets des données, de la copie et de la taille.

## 2026-12-17 · Copie V3.3

Filtre de domaine et marge entre intentions sur les poids V3.2. Confirmation de 24 cas avec deux précisions inutiles et aucune commande erronée proposée. [Résultats et limites](V33.md).

## 2026-12-17 · Contexte V3.2

Quatre profils comparés à volume constant. Contexte et données enrichies retenus en mode Copie expérimental. Deux régressions de dialogue à traiter. [Résultats et protocole](V32.md).

## 2026-12-17 · Copie V3.1

Ajout séparé du moteur structuré pour préserver le Transformer brut. 17/19 substitutions de dossier réussies, 71/125 commandes sur le lot précédent. [Protocole, résultats et limites](V31.md).

## 2026-12-17 · Comparaison V3

Le micro minimise la perte de validation. Il reste expérimental car aucun chemin du test élargi ne figure dans les commandes générées. Hybride par défaut, poids locaux et rapports séparés. [Mesures et protocole](V3.md).

## 2026-12-17 · Données V2.5

Séparation par scénarios pour préparer une comparaison des modèles sur les mêmes exemples. Références externes hors entraînement. 5 098 exemples train et 5 027 commandes distinctes vérifiées sur les trois lots. 49 tests réussis. [Méthode et preuves](V25.md).

## 2026-12-17 · Hybride V2.1

[Plan validé](FEUILLE_DE_ROUTE.md) et [bilan des deux lots](V21.md). 20 intentions et guide mis à jour. Transformer V2 conservé. Les essais manuels restent séparés des cas synthétiques.

## 2026-12-17 · TP 09

Axel souhaite essayer les moteurs graphiquement avant V2.1. [Interface locale](TP09.md) et guide intégrés. Comparaison et évaluation manuelles, sans exécution ou apprentissage automatique.

## 2026-12-17 · V2 évaluée

[Corpus et résultats](V2_RESULTATS.md) avec 600 exemples, BPE V2, essais micro et grand modèle puis sélection hybride figée avant le test. Deux seuils manqués. Différer le TP 09.

## 2026-12-17 · V2, phase 1

Plan validé. [Protocole](V2_PROTOCOLE.md) figé avant entraînement. Accepter une même commande avec des formulations indépendantes pour mesurer la généralisation sur des tâches connues.

## Après le TP 08 · Plan proposé

[Préparer le test graphique](PLAN_EVOLUTION.md) sur 12 intentions. Mesurer séparément reformulation, arguments et abstention. Le pilote reste inchangé.

## TP 08 · Évaluation et décision

Pilote V1 terminé sous Windows. 26 tests logiciels réussis, 0/3 commandes correctes sur les archives. Le filtre refuse les trois réponses. [Bilan](TP08.md).

## TP 07 · Dialogue expérimental

150 étapes de dialogue. La perte de validation augmente de 4,40 à 4,84. La CLI fonctionne, les réponses restent peu fiables. [Bilan](TP07.md).

## TP 06 · Préentraînement pilote sur CPU

Pilote V1 de 50 étapes sur CPU en 7,02 s. La perte sur les exemples vus passe de 6,19 à 3,25. Reprise exacte validée sur micro. [Bilan](TP06.md).

## TP 05 · Transformer causal

Le micro compte 396 672 paramètres et la V1 en compte 3 354 880. Les quatre tests du Transformer passent. [Bilan](TP05.md).

## TP 04 · Tokenizer BPE par octets

507 tokens dans le vocabulaire après 246 fusions. Les 31 dialogues passent le test de décodage exact. [Bilan](TP04.md).

## 2026-12-16 · TP 03

Développement sous Windows. Répartition fixe par scénario pour éviter les fuites, avec empreintes des quatre fichiers générés. Les 13 tests passent. Voir le [bilan](TP03.md).

## 2026-12-16 · Gestion des branches

Une branche locale par évolution et publication de main après vérification. Les branches historiques restent locales pour préserver la confidentialité. Voir les [consignes Git](../AGENTS.md).

## 2026-12-16 · GitHub

Historique public avec adresse GitHub de confidentialité. Publier uniquement main, conserver les branches de travail antérieures en local.

## 2026-12-16 · TP 02

Privilégier des exemples originaux de consultation et un script fixe pour éviter toute exécution de données arbitraires. Les 31 cas passent sous Debian. Voir le [bilan](TP02.md).

## 2026-12-16 · TP 01 validé

Python 3.12 dans un environnement dédié pour éviter de modifier Python 3.8. Installation CPU reproductible et deux tests réussis dans deux environnements. Voir le [bilan](TP01.md).

## 2026-12-16 · Initialisation locale

Création du dépôt avec `git init -b main` dans le dossier du projet. Le suivi courant est séparé du cahier des charges pour limiter les lectures à chaque reprise. Le [relevé du TP 01](TP01.md) distingue les versions de Python disponibles et celle effectivement interrogée.
