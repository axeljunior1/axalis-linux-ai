# Ce que le modèle voit · exemple V2-0001

**Question.** Le journal est énorme. Peux-tu me montrer les 7 dernières lignes de « suivi été.log » ?

**Corrigé écrit pour l’apprentissage**

```bash
tail -n 7 -- 'suivi été.log'
```

Affiche les 7 dernières lignes du fichier sans le modifier.

| Élément | Pourquoi il est là |
| --- | --- |
| `tail` | La personne veut la fin du journal. Pour le début, il faudrait changer de commande. |
| `-n 7` | Le nombre demandé est un argument à conserver. |
| `--` | Marque la fin des options. Un nom commençant par un tiret reste un nom de fichier. |
| `'suivi été.log'` | Les apostrophes gardent le chemin en un seul argument. Le nom est fictif. |

## À quoi ressemble la donnée enregistrée ?

Extrait des champs de la première ligne de `data/processed/v2/train/sft.jsonl`. Le fichier contient une paire par ligne. Le champ response joint la commande et son explication par un retour à la ligne.

```json
{
  "id": "v2-0001",
  "instruction": "Le journal est énorme. Peux-tu me montrer les 7 dernières lignes de « suivi été.log » ?",
  "intent": "tail",
  "args": {"n": 7, "p": "suivi été.log"},
  "response": "tail -n 7 -- 'suivi été.log'\nAffiche les 7 dernières lignes du fichier sans le modifier."
}
```

## Deux façons d’apprendre

**Transformer.** Au préentraînement, il apprend à prédire la suite du texte. Pendant l’affinage, on lui présente les marqueurs de début et de question, la question, le marqueur de réponse, le corrigé et la fin. Il est évalué sur chaque token du corrigé et sur le marqueur de fin. Si le prochain token attendu est peu probable, l’erreur est plus élevée. La rétropropagation ajuste les poids. Le nom de l’intention et les arguments annotés ne sont pas injectés dans cette réponse.

**Variante hybride.** Un classifieur apprend à reconnaître la tâche à partir des mots et de fragments de mots. Des règles complètent ou remplacent la classification, extraient les arguments puis sélectionnent un gabarit relu. Le programme construit alors la commande et l’explication. Il ne consulte pas la bonne réponse du test.

## Quand il ne faut pas fournir de commande

| Demande du corpus | Réponse cible |
| --- | --- |
| Je souhaite consulter le document complet, tu me donnes la commande ? | Quel fichier veux-tu consulter ? Indique son nom ou son chemin. |
| Renomme mon fichier budget.csv. | Je me limite à la consultation. Je ne propose pas de modification de fichiers. |

Ces trois réponses sont des corrigés. Pour connaître les résultats réellement obtenus, consulter le [bilan V2](V2_RESULTATS.md).
