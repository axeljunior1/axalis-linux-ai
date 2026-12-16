"""Dialogue expérimental local. Aucune exécution Bash."""
import argparse
import torch
from ..training.train import CK, load
from ..tokenizer.bpe import BPE
from ..validation.guard import verified, REFUSAL


def respond(model, tok, question, raw=False):
    question = question.strip()
    if not question:
        return "Précise ta demande."
    if len(question) > 1024:
        return "Question trop longue."
    prompt = tok.prompt(question)
    if len(prompt) > model.cfg["context_length"]-80:
        return "Question trop longue. Peux-tu la raccourcir ?"
    text = tok.decode(model.generate(prompt), errors="replace")
    if not raw:
        return text if verified(question, text) else REFUSAL
    safe = "".join(c for c in text if c.isprintable() or c == "\n")
    return "Sortie expérimentale non vérifiée, ne pas exécuter.\n" + (safe or "Réponse vide.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument('--brut', action='store_true', help='Diagnostic sans filtre, ne rien exécuter')
    args = parser.parse_args()
    torch.set_num_threads(4)
    tok = BPE.load()
    model, _ = load(CK/"sft-v1.pt")
    model.eval()
    if args.question is not None:
        print(respond(model, tok, args.question, args.brut))
        return
    print("AXALIS local · /fin pour quitter · chaque question est indépendante.")
    while True:
        try:
            question = input("Vous > ")
        except (EOFError, KeyboardInterrupt):
            break
        if question.strip() == "/fin":
            break
        print(respond(model, tok, question, args.brut))


if __name__ == "__main__":
    main()
