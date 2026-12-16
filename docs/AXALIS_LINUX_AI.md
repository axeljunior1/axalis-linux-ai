# AXALIS Linux AI — Cahier des charges et feuille de route Codex

> Document de passation pour démarrer le projet avec Codex, en local ou à distance.
> Statut : conception initiale. Aucun modèle n'a encore été entraîné ni benchmarké.

## 1. Vision et objectif

Créer un mini-modèle de langage spécialisé dans Linux, entraîné de zéro, capable de comprendre des demandes formulées en français courant et de proposer des commandes Bash correctes, accompagnées d'une courte explication si nécessaire.

Exemples :
- « Quels sont les ports TCP en écoute ? » → `ss -ltn`
- « Combien me reste-t-il de RAM ? » → `free -h`
- « Affiche les adresses IP de mes interfaces. » → `ip address show`
- « Quel espace reste-t-il sur mes disques ? » → `df -h`

Objectif pédagogique : comprendre toute la chaîne de création d'une IA, du corpus brut au modèle neuronal utilisable en conversation. La première version doit privilégier la fiabilité sur un périmètre étroit plutôt que la polyvalence.

### Principes non négociables

- Initialiser tous les poids du modèle aléatoirement : aucun checkpoint préentraîné, aucune API LLM distante requise.
- Créer et entraîner notre propre tokenizer.
- Conserver le contrôle des données, du code, des poids, de l'inférence et de la configuration du comportement.
- Utiliser des outils et bibliothèques libres ou compatibles avec le projet ; ne pas réimplémenter PyTorch.
- Utiliser Git pour versionner le code, la configuration, les scripts, les tests et la documentation.
- Fonctionner hors ligne après installation des dépendances et récupération des données.
- Ne pas présenter une commande incorrecte comme certaine. Demander une précision ou signaler une connaissance insuffisante lorsque nécessaire.
- Dans la V1, proposer les commandes sans les exécuter automatiquement sur une machine réelle.
- Ne pas confondre autonomie du modèle et absence de limites techniques : un petit modèle peut se tromper ou halluciner.

## 2. Matériel et environnements

Poste local connu :
- Intel Core i5-9300H : 4 cœurs physiques, 8 threads.
- Environ 24 Go de RAM.
- Kali Linux physique et Windows ; Debian également disponible dans le laboratoire.
- GPU non confirmé : établir la référence sur CPU, sans supposer de CUDA.

Le développement doit fonctionner sur Debian/Kali Linux avec Python et Git. Prévoir la possibilité d'utiliser une machine Linux distante ou un GPU loué plus tard, sans changer l'architecture logicielle.

Avant toute installation, réaliser un inventaire non destructif sur la machine effectivement ciblée :

```bash
uname -a
cat /etc/os-release
lscpu
free -h
df -h .
python3 --version
git --version
command -v nvidia-smi
```

Distinguer soigneusement le poste qui exécute Codex, la machine de développement et la machine qui entraîne le modèle. Ne jamais supposer que le terminal Codex est connecté au PC physique de l'utilisateur.

## 3. Spécifications initiales du modèle

| Paramètre | Choix initial |
|---|---|
| Architecture | Transformer decoder-only, de type GPT |
| Initialisation | Aléatoire |
| Dimension cachée | 256 |
| Blocs Transformer | 4 |
| Têtes d'attention | 4 |
| Dimension feed-forward | 1 024 |
| Taille maximale du vocabulaire | 4 096 |
| Contexte | 256 tokens |
| Embeddings entrée/sortie | Poids partagés (weight tying) |
| Nombre de paramètres attendu | Environ 4,3 millions ; mesurer le nombre exact |
| Format numérique CPU initial | FP32 |
| Framework | Python / PyTorch |
| Tokenizer | BPE, avec couverture des caractères et des octets |
| Corpus initial | Objectif : 1 million de tokens uniques environ au total, avant séparation train/validation/test |
| Optimiseur initial | AdamW |
| Perte de préentraînement | Cross-entropy de prédiction du prochain token |
| Apprentissage conversationnel | Supervised fine-tuning sur paires instruction/réponse, depuis notre propre checkpoint |

Le vocabulaire doit préserver la casse, les accents français, la ponctuation, les espaces significatifs, les chemins Unix, les options Bash, les tirets et les guillemets. Définir explicitement les tokens spéciaux nécessaires (par exemple BOS, EOS, PAD et délimiteurs instruction/réponse). Le tokenizer est appris uniquement à partir des données d'entraînement.

La configuration est une hypothèse expérimentale, pas une garantie de qualité. Un modèle de 4,3 M de paramètres entraîné sur 1 M de tokens est très petit et peu entraîné au regard des LLM généralistes : la qualité ne sera acceptable que sur un champ étroit, à confirmer par les tests.

### Variantes de benchmark, si nécessaire

| Variante | Objectif |
|---|---|
| Micro : ~700 000 paramètres, contexte 128 ou 256 | Vérifier le pipeline rapidement |
| V1 : ~4,3 millions | Premier modèle cible |
| V2 : ~10 millions | À envisager seulement si les résultats justifient davantage de données et de calcul |

Pour les modèles entraînés avec le même tokenizer, comparer sur un jeu de test figé. Modifier une variable à la fois lorsque possible.

## 4. Périmètre fonctionnel V1

Environ 50 commandes et leurs options courantes, Debian/Kali, shell Bash.

| Catégorie | Commandes candidates |
|---|---|
| Fichiers et répertoires | pwd, ls, cd, mkdir, cp, mv, rm, find, cat, head, tail, stat, grep, sort, uniq, wc |
| Système et ressources | uname, hostnamectl, uptime, free, df, du, lscpu, lsblk, top |
| Réseau local et diagnostic | ip, ss, ping, curl |
| Processus et services | ps, pgrep, kill, systemctl, journalctl |
| Utilisateurs et droits | whoami, id, groups, chmod, chown, sudo |
| Paquets et utilitaires | apt, dpkg, which, man, echo, date, tar, gzip, gunzip, file |

La couverture exacte devra être fixée dans un catalogue de tâches. Commencer par les commandes de consultation et les opérations sur des fichiers de test. Ajouter progressivement les opérations qui modifient l'état, avec signalement de leurs effets, exemples de chemins fictifs et validation en environnement jetable.

### Format de dialogue attendu

Une demande claire doit recevoir :
1. La commande Bash.
2. Une explication courte de son effet, si utile.
3. Les paramètres à remplacer ou prérequis, si nécessaires.

Exemple :
```text
Utilisateur : Affiche uniquement les interfaces réseau actives.
Assistant : ip address show up
Explication : Affiche les adresses des interfaces actives.
```

Les réponses ne doivent pas inventer l'existence d'un chemin, d'un service, d'une interface ou d'un équipement. Une demande ambiguë ou dépendante de la distribution peut nécessiter une question de clarification.

## 5. Données et collecte depuis Git

Volume cible initial : environ 1 million de tokens mesurés après tokenisation, avant division du corpus.

Répartition indicative :
- 500 000 tokens : instructions et réponses en français, reformulations naturelles.
- 250 000 tokens : documentation Linux correctement sélectionnée.
- 150 000 tokens : scénarios pratiques courts.
- 100 000 tokens : exemples Bash annotés.

Ne pas gonfler artificiellement le corpus par duplication. Si la quantité de données de qualité est inférieure à l'objectif, commencer par un corpus plus petit et consigner le résultat réel.

Sources candidates :
- GNU Coreutils et documentation Bash : https://www.gnu.org/software/coreutils/manual/ et https://www.gnu.org/software/bash/manual/
- Pages de manuel Debian : https://manpages.debian.org/
- Dépôts Git sélectionnés contenant des exemples Linux, à vérifier avant import.
- Exemples originaux préparés et vérifiés pour ce projet.
- nanoGPT comme référence d'architecture/entraînement (pas comme corpus) : https://github.com/karpathy/nanoGPT
- Tokenizers : https://github.com/huggingface/tokenizers
- PyTorch : https://github.com/pytorch/pytorch

Pour chaque source, enregistrer URL, licence, commit/tag si disponible, date de récupération, fichiers utilisés et provenance. Vérifier les licences et droits d'usage, respecter les conditions applicables, retirer les secrets et données personnelles et ne pas importer de code privé sans autorisation.

### Structure d'un exemple JSONL

```json
{"id":"linux-000001","intent":"list_listening_tcp","instruction":"Quels ports TCP sont en écoute sur ma machine ?","command":"ss -ltn","explanation":"Liste les sockets TCP en écoute, sans résolution de noms.","platform":"debian-kali","shell":"bash","modifies_state":false,"source":"original_verified_example","group":"list_listening_tcp-01"}
```

Prévoir des demandes :
- courtes, longues et formulées naturellement ;
- variantes lexicales et orthographiques modérées ;
- avec des chemins, noms de fichiers, ports, services ou arguments variables ;
- nécessitant parfois une précision ;
- avec réponses vérifiées plutôt que générées en masse sans contrôle.

### Séparation et qualité

- Train : 80 % ; validation : 10 % ; test : 10 %, cibles ajustables.
- Effectuer la séparation par groupes d'exemples, scénarios, fichiers ou familles de reformulations avant de créer les variantes, pour éviter les fuites.
- Conserver un jeu de test final gelé, notamment avec formulations inédites et quelques combinaisons d'arguments nouvelles.
- Dédupliquer, contrôler les licences, normaliser uniquement ce qui ne change pas la syntaxe shell.
- Mesurer et enregistrer tokens, exemples, couverture des commandes et proportions par source.
- Le corpus brut et les prompts de validation/test ne doivent pas être mélangés par accident.

## 6. Dépôt Git et architecture

Nom provisoire : `axalis-linux-ai`.

```text
axalis-linux-ai/
├── README.md
├── AGENTS.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── micro.yaml
│   └── v1.yaml
├── data/
│   ├── sources.jsonl
│   ├── raw/
│   ├── processed/
│   └── fixtures/
├── src/
│   └── axalis_ai/
│       ├── data/
│       ├── tokenizer/
│       ├── model/
│       ├── training/
│       ├── inference/
│       ├── evaluation/
│       └── validation/
├── scripts/
├── tests/
├── docs/
├── checkpoints/
├── reports/
└── api/                      # seulement après validation CLI
```

Git doit contenir le code, les petits exemples de test, les métadonnées des sources et les configurations reproductibles. Ne pas commiter les environnements virtuels, secrets, clés SSH, corpus volumineux, caches et checkpoints lourds. Documenter leur installation/récupération. Utiliser un stockage d'artefacts adapté pour les poids ; Git LFS uniquement si le besoin est confirmé.

## 7. Parcours de réalisation par TP

### TP 01 — Initialisation et inventaire
- Choisir la machine de travail (locale ou distante).
- Inventorier CPU, RAM, disque, versions Python/Git et GPU éventuel.
- Créer ou rejoindre le dépôt Git, créer un environnement virtuel et installer des dépendances compatibles.
- Prévoir `README.md`, `AGENTS.md`, `.gitignore` et configuration de départ.
- Vérifier un import PyTorch et une opération tensorielle CPU.
- Résultat : environnement reproductible et premier commit.

### TP 02 — Catalogue et sources
- Définir les intentions et commandes supportées.
- Récupérer uniquement des données utilisables et tracer leur provenance.
- Préparer quelques dizaines d'exemples originaux vérifiés.
- Résultat : catalogue et manifeste de sources reproductibles.

### TP 03 — Construction du dataset
- Implémenter collecte, nettoyage, déduplication, séparation par groupes.
- Produire le préentraînement textuel et les paires instruction/réponse.
- Ajouter des tests de format et de non-contamination.
- Résultat : données versionnées par manifeste, avec statistiques.

### TP 04 — Tokenizer
- Entraîner un BPE de zéro sur le corpus train.
- Tester l'encodage/décodage du français, des options Linux et de chemins comportant espaces/accents.
- Vérifier les tokens spéciaux et mesurer les volumes réels.
- Résultat : tokenizer sauvegardé, versionné et chargé sans réseau.

### TP 05 — Transformer
- Implémenter et expliquer embeddings, position, masque causal, attention multi-têtes, MLP, connexions résiduelles et normalisation.
- Partager les embeddings d'entrée et de sortie.
- Afficher le nombre exact de paramètres entraînables.
- Vérifier dimensions, absence d'accès aux tokens futurs, backward et génération.
- Résultat : modèle fonctionnel à poids aléatoires.

### TP 06 — Préentraînement
- Démarrer avec le modèle micro et un court entraînement de validation technique.
- Mesurer le débit, la RAM et le temps par itération avant un entraînement complet.
- Passer à la V1 si le benchmark est satisfaisant.
- Sauvegarder checkpoints, optimiseur, scheduler, configuration, vocabulaire, seed et métriques.
- Tester la reprise d'un checkpoint.
- Résultat : checkpoint préentraîné localement.

### TP 07 — Apprentissage conversationnel et CLI
- Poursuivre l'entraînement avec les paires instruction/réponse vérifiées.
- Calculer la perte SFT principalement sur les tokens de réponse.
- Comparer les générations avant/après SFT.
- Mettre en place une CLI interactive en français, chargée depuis nos poids locaux.
- Résultat : premières réponses générées par notre modèle.

### TP 08 — Évaluation, vérification et benchmark
- Évaluer d'abord le LLM seul, sans récupération documentaire ni correcteur.
- Produire une matrice des réussites/erreurs par intention et catégorie.
- Mesurer vitesse, mémoire, taille du checkpoint, taux de réponses valides/correctes.
- Ajouter ensuite un module indépendant de vérification des commandes et comparer les résultats.
- Résultat : rapport mesuré, erreurs documentées et décision de poursuite.

### TP 09 — Interface
- Ajouter une API légère ou une petite interface de chat si le CLI est satisfaisant.
- Possibilité future : serveur Python d'inférence, backend Spring Boot et interface React (au choix).
- Pour l'accès distant, authentifier le client, privilégier réseau privé/SSH et ne pas exposer directement le serveur expérimental à Internet.
- Résultat : chatbot utilisable sans API LLM externe.

### TP 10 — Apprentissage progressif
- Ajouter des données nouvelles, conserver un corpus de référence et rejouer des exemples anciens.
- Garder le tokenizer fixe pour reprendre les mêmes poids, sauf migration explicitement conçue.
- Comparer chaque nouveau checkpoint au précédent sur le test gelé et sur de nouvelles tâches.
- Gérer les régressions et permettre le retour arrière.
- Ne pas confondre historique conversationnel, RAG et modification des poids.
- Résultat : procédure contrôlée d'amélioration continue.

## 8. Critères d'évaluation

Objectif ambitieux V1 : au moins 95 % de commandes fonctionnellement correctes sur les tâches inédites du périmètre, pas une promesse.

Mesurer séparément :
- Exactitude de la commande et de ses arguments.
- Validité syntaxique Bash (un parseur ou `bash -n` ne vérifie pas la sémantique).
- Correspondance réelle de la commande avec la demande.
- Comportement face aux demandes ambiguës ou inconnues.
- Qualité de l'explication.
- Débit d'inférence en tokens/s, temps avant premier token, latence totale.
- Temps d'entraînement, RAM maximale et taille des checkpoints.

La cible de fluidité peut être fixée initialement à 10 tokens/s ou plus sur la machine cible, à mesurer et non à garantir. Benchmarker avec un nombre de threads adapté au CPU, un contexte de 256 tokens et une longueur de réponse représentative.

Pour les commandes qui nécessitent un test réel, utiliser une VM ou un conteneur isolé, sans secrets, avec un système de fichiers de test, sans réseau ni privilèges inutiles, et avec limites de temps et de ressources. Ne pas exécuter automatiquement la sortie brute du LLM. Préférer des tests déterministes et des résultats attendus. Pour les opérations modifiant l'état, garder un contrôle utilisateur explicite.

Si la qualité du LLM seul est insuffisante, comparer :
1. Plus de données vérifiées dans le même périmètre.
2. Périmètre encore plus ciblé et meilleur entraînement instruction/réponse.
3. Sortie structurée (intention + arguments) rendue par des gabarits de commandes vérifiés.
4. Catalogue documentaire local/RAG ou modèle plus grand, en option.

La solution hybride est une option pratique distincte : ne pas attribuer au LLM seul la réussite apportée par un moteur de règles ou un catalogue.

## 9. Travail local / remote

- Maintenir une branche Git par modification significative et des commits lisibles.
- Vérifier le dépôt distant réel avant de cloner ou pousser. Ne pas inventer une URL.
- Sur machine distante autorisée : utiliser SSH, une clé personnelle protégée, un utilisateur non-root et un environnement virtuel dédié.
- Reproduire la configuration et le corpus à partir du dépôt/manifestes ; transférer les artefacts lourds séparément de Git si nécessaire.
- Pour entraînement long : journaliser, sauvegarder régulièrement un checkpoint, et conserver un mécanisme de reprise (par exemple session tmux si disponible).
- Ne pas publier de secrets, données privées ou checkpoints non prévus pour publication.
- Aucun achat de GPU ni action payante sans accord explicite.

## 10. Consignes de collaboration pour Codex

Agir comme développeur et formateur. Je veux comprendre les concepts, les choix et les limites, pas seulement récupérer un résultat final.

- Travailler TP par TP, sans lancer un entraînement long avant le benchmark micro.
- Pour chaque TP : objectif, explication, code/commandes, tests, résultats, problèmes et prochain pas.
- Si un dépôt Git existe déjà, examiner son état et ses instructions AGENTS.md avant toute modification. Préserver les fichiers et modifications de l'utilisateur.
- Montrer les commandes réellement exécutées et les résultats effectivement observés. Distinguer estimation et mesure.
- Préférer les scripts reproductibles et paramétrables aux opérations manuelles répétitives.
- Documenter les décisions techniques et les hypothèses, notamment sur le matériel distant.
- Demander confirmation avant toute opération irréversible, transfert non autorisé, dépense ou accès à une machine supplémentaire.
- Ne pas construire prématurément un frontend complexe : priorité au modèle, au dataset et à l'évaluation.

### Instruction de démarrage à transmettre à Codex

> Lis intégralement ce document. Nous commençons au TP 01. Inspecte d'abord l'environnement et le dépôt accessible, indique si nous travaillons localement ou à distance, vérifie les ressources et propose l'installation minimale. Si aucun dépôt n'existe, demande où le créer si la destination est ambiguë. Prépare la structure/version initiale, vérifie Python/PyTorch et les tests, puis présente les résultats avant de passer au TP 02. Ne lance ni téléchargement massif ni entraînement complet sans mesure préalable. Le but est de construire notre propre LLM à partir de poids aléatoires et d'évaluer honnêtement sa capacité à comprendre le français et fournir des commandes Linux correctes.
