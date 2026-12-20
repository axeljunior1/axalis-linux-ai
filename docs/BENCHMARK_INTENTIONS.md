# Comparaison des classificateurs · 20 décembre 2026

**Conserver AXALIS V3.4.3 pour la qualité des commandes.** TF-IDF réduit le plus le fichier et le temps de formation. fastText convient à un essai à faible latence si le dialogue est mieux protégé. Aucun moteur de l’application modifié.

## Résultats sur Windows

| Mesure | AXALIS | TF-IDF + régression logistique | fastText |
|---|---:|---:|---:|
| Intentions correctes /1 143 |1 013|985|954|
| Commandes exactes /903 |792|769|762|
| Clarifications /120 |107|109|103|
| Refus attendus /120 |74|69|44|
| Commandes erronées proposées toutes catégories |104|121|159|
| Refus injustifiés sur commandes |5|0|5|
| Fichier classificateur en Mo |1,47|1,06|1,21|
| Avec extracteur commun en Mo |2,83|2,43|2,58|
| Formation et sauvegarde en secondes |39,78|5,89|8,18|
| Classement médian en ms |0,546|1,271|0,056|
| 95e centile en ms |1,018|2,216|0,079|
| Pic RAM du processus de classement en Mio |207,1|276,5|205,0|
| Pic RAM du processus de formation en Mio |408,3|389,2|363,3|

[Rapport JSON par lot](../reports/benchmark-intentions.json) · [Code](../src/axalis_ai/evaluation/intent_bench.py)

## Interprétation et limites

Les tests V3.4, V3.4.2, V3.4.3 et V3.4.4 sont synthétiques. Aucune question identique au corpus d’entraînement après normalisation et masquage des arguments. Des formulations et des structures proches se répètent. Ces lots ont déjà servi à suivre le projet. Un essai humain indépendant reste nécessaire.

Même corpus pondéré de 30 236 présentations par époque. Même extracteur V3.4.1 pré-calculé, mêmes séquences de commande et rendu, aucune règle d’assistance. Chaque système remplace seulement la classification de l’intention. Aucune commande prédite exécutée.

AXALIS reprend la graine 19 et la sélection sur validation V3.4.3 sur huit époques. TF-IDF utilise mots et bigrammes avec régression logistique. fastText utilise des bigrammes de mots et 32 dimensions sur 20 époques. Les deux alternatives utilisent les arguments masqués et des réglages fixes sans recherche exhaustive. Les tailles observées sont proches, sans contrainte stricte. Les fichiers incluent le vocabulaire, avec compression joblib pour TF-IDF. Les séquences communes sont incluses dans le fichier AXALIS et réutilisées par le banc de test.

Un passage par moteur, CPU avec un fil de calcul configuré. Formation chronométrée après chargement des données et imports, validation comprise pour AXALIS. Classement unitaire après 20 requêtes de chauffe en ordre mélangé identique. Latences hors extraction, rendu et interface. Pics Windows par processus distinct incluant Python, PyTorch commun, bibliothèques et données. Ces pics ne mesurent ni la RAM du modèle seul ni celle de l’application complète.

## Reproduire sous PowerShell

Prérequis de [V3.4.4](V344.md), corpus générés et extracteur adapt341-19 local. Utiliser uniquement les fichiers de modèles produits localement par ces commandes. Les fichiers intermédiaires restent sous `.axalis-local`.

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m pip install --only-binary=:all: --target .axalis-local/bench -r requirements-benchmark.txt
$env:PYTHONPATH = Join-Path $PWD '.axalis-local/bench'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
foreach ($m in 'axalis','fasttext','tfidf') {
    & $py -m src.axalis_ai.evaluation.intent_bench fit $m
    if ($LASTEXITCODE) { throw $m }
}
& $py -m src.axalis_ai.evaluation.intent_bench
& $py -m unittest discover -s tests
```

94 tests logiciels réussis. Prochaine priorité proposée pour V3.4.5, réduire les commandes erronées et améliorer les refus sur des formulations humaines sans perdre les acquis.
