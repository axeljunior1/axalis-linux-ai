# Consignes de travail

Lire [l’état](docs/ETAT.md) puis exécuter `git status -sb`. Ouvrir seulement les documents utiles au TP actif. Consulter la section pertinente du cahier des charges en cas de doute. Préserver les modifications de l’utilisateur.

## À chaque changement significatif

- Corriger la documentation concernée dans le même commit que le changement. Mettre à jour le README si les chemins ou les commandes changent.
- Réécrire les éléments périmés de ETAT.md. Garder moins de 250 mots avec le TP, les acquis, les limites et la prochaine action vérifiable.
- Ajouter en tête du [journal](docs/JOURNAL.md) une entrée datée de quelques lignes avec décision, raison et preuve. Conserver les détails de test dans la fiche du TP ou dans reports/. Éviter les doublons.
- Vérifier les liens, les tests concernés et `git diff --cached --check`. Distinguer les résultats mesurés, les hypothèses et les tests non réalisés.
- Utiliser une branche par évolution après le premier commit. Ne jamais publier de secrets, de corpus privés ou de poids par défaut.

## Principes techniques

Expliquer en français l’objectif du TP, le choix technique, les commandes réellement utilisées, les résultats et la suite. Procéder un TP à la fois. Conserver la référence initiale intacte et consigner les décisions qui la font évoluer.

Poids aléatoires, tokenizer propre au projet, fonctionnement hors ligne après préparation. Aucune exécution automatique des réponses. Aucun entraînement long avant le benchmark micro. Demander l’accord avant une dépense, un accès à une autre machine ou un transfert externe non autorisé.

## Gestion Git déléguée

- Vérifier le dépôt distant et synchroniser main par avance rapide avant de créer une branche locale depuis main. Exemples : tp03/dataset, fix/validation, docs/guide.
- Avant intégration, relire les changements, exécuter les tests pertinents et actualiser la documentation. Si main a évolué, réconcilier les changements et refaire les vérifications.
- Intégrer le travail validé sur main, publier avec `git push origin main` puis vérifier que les identifiants local et distant correspondent.
- Conserver les branches historiques antérieures à la publication en local. Elles contiennent une adresse privée. Ne pas utiliser push --all, --mirror ou --force. Vérifier les adresses des nouveaux commits avant publication.
