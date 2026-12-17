# AXALIS · Feuille de route validée le 17 décembre 2026

Deux objectifs restent indépendants. **AXALIS Assistant** vise un usage fiable sur un périmètre explicite. **AXALIS LLM** vise un Transformer autonome entraîné de zéro. Publier leurs résultats séparément, en précisant la part des règles, des données et des poids. Conserver les versions précédentes et leurs mesures.

## 1 · Essais sur PC et téléphone

Depuis le [guide local](TP09.md), comparer les deux moteurs, noter Correct, Incorrect ou À préciser, puis exporter avant de quitter. Couvrir les formulations spontanées, fautes, chemins difficiles et ambiguïtés. Les notes ne modifient pas les poids. Garder les exports privés, supprimer les données personnelles et vérifier chaque correction avant tout réemploi.

## 2 · V2.1, fiabiliser le dialogue hybride

Traiter les erreurs du [bilan V2](V2_RESULTATS.md) et celles des essais disponibles. Améliorer la reconnaissance des arguments, les clarifications, les refus et les fautes. Étendre progressivement le catalogue vers 50 commandes en commençant par la consultation du système, du réseau local, des processus, des permissions et des paquets. Séparer les changements d’état.

Viser au moins 95 % sur chaque mesure distincte : commandes, reformulations, clarifications et refus. Mesurer les fautes séparément et la réponse à chaud sous une seconde. Geler de nouvelles questions avant développement, réserver les anciens échecs aux régressions et publier les effectifs avec les taux. Aucune exécution automatique.

## 3 · V2.5, données

Collecter des documentations Linux autorisées, consigner licence et provenance, extraire commandes et options. Produire des variations contrôlées, vérifier les réponses, dédupliquer, détecter les contradictions et séparer les scénarios. Depuis 600 exemples, 38 302 tokens et 12 intentions, viser 5 000 exemples, 250 000 tokens et 30 intentions puis, selon la qualité, 20 000 exemples ou plus, 1 à 5 millions de tokens et 100 intentions ou plus. Ne pas dupliquer pour atteindre les volumes.

## 4 · V3, modèle neuronal

Comparer sur les mêmes données les profils micro (environ 450 000 paramètres) et petit (3,5 millions). Explorer 10 puis 25 millions seulement si les résultats justifient le coût. Étudier BPE, contexte, attention, régularisation et génération. Mesurer perte, généralisation, RAM, temps et débit CPU, puis éventuellement GPU. N’utiliser aucun poids préentraîné externe. Si le vocabulaire change, versionner les nouveaux poids séparément.

## 4 bis · V3.4, priorité actuelle

Suivre le [protocole de croissance du Transformer](V34.md). Mesurer la généralisation sur une question, diversifier les données et tester la copie apprise avant de changer de taille.

## 5 · V3.5, mémoire conversationnelle en attente

Conserver le contexte d’une discussion, résoudre les références, oublier au changement de session. Vérifier la séquence « Comment lire un fichier ? », « serveur.log », « Seulement les dix dernières lignes ». Attendre une précision, puis une lecture, puis la fin du même fichier.

## 6 · V4, apprentissage progressif

Évaluation humaine, collecte des erreurs, validation des corrections, enrichissement, réentraînement et tests de régression. Garder poids, configuration, métriques et possibilité de retour en arrière. Ne jamais apprendre directement d’un retour non vérifié.

## 7 · Interface avancée

Prévoir discussions multiples, historique supprimable, comparaison côte à côte, tableau des performances, suivi de l’entraînement, gestion des exemples et versions, import et export contrôlés, centre de correction, thèmes clair et sombre.

## 8 · V5, assistant Linux avancé

Étudier journaux, erreurs Bash, diagnostic des ressources, scripts, configurations, documentation locale et plusieurs distributions. Toute fonction d’exécution restera séparée et soumise à une autorisation explicite.

## Principes permanents

Développement Windows, fonctionnement local hors ligne après préparation, maîtrise des données et poids, aucune API LLM obligatoire. Documenter, tester et versionner sous GitHub chaque étape significative. Ne publier ni secrets, ni conversations privées, ni checkpoints. Aucune dépense sans accord.
