# Reprise rapide · 16 décembre 2026

**TP 03 terminé sous Windows.** [Bilan et commandes](TP03.md). 13 tests réussis, 31 exemples répartis en 25/3/3. Les artefacts locaux se régénèrent avec `.venv/Scripts/python.exe src/axalis_ai/data/prepare.py`. Le [rapport](../reports/dataset-v1.json) fixe les empreintes.

**Suite · TP 04.** Apprendre un BPE de zéro exclusivement sur `data/processed/v1/train/pretrain.txt`. Préserver accents, casse, options, espaces et octets. Vérifier le décodage exact et la recharge hors ligne. Mesurer les tokens par lot sans ajuster le vocabulaire sur les données réservées.

**Limites.** Lot pilote trop petit pour estimer la qualité. Test limité aux archives. Aucun entraînement de modèle. Rester sur Windows. Aucun besoin de Kali pour le développement.

[Journal](JOURNAL.md) · [Plan du dépôt](../README.md)
