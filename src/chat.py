from search import search_prompt

def main():
    print("Faça sua pergunta (digite 'sair' para encerrar):")
    while True:
        question = input("\nPERGUNTA: ").strip()
        if not question:
            continue
        if question.lower() in ("sair", "exit", "quit"):
            break

        answer = search_prompt(question)
        print(f"\nRESPOSTA: {answer}")

if __name__ == "__main__":
    main()
