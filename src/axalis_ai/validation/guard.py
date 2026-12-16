"""Vérification stricte contre les seules paires d'entraînement approuvées."""
from ..tokenizer.bpe import rows

REFUSAL = "Je ne peux pas confirmer cette réponse. Précise la tâche et les fichiers concernés."


def verified(question, raw):
    return any(question == item["instruction"] and raw == item["response"]
               for item in rows("train"))
