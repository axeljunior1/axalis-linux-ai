# AXALIS Linux AI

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
