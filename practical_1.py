from collections import Counter

import nltk
import spacy
import transformers
from nltk.tokenize import sent_tokenize


def main() -> None:
    if not nltk.download("punkt_tab"):
        raise RuntimeError("Failed to download the NLTK punkt_tab resource.")
    print("NLTK setup completed successfully.")

    nlp = spacy.load("en_core_web_sm")
    print("spaCy has been successfully configured.")
    print("Transformers Version:", transformers.__version__)
    print("Hugging Face Transformers installed successfully.")

    documents = [
        "Apple CEO Tim Cook visited India and met government officials.",
        "Tim Cook announced that Apple will expand its operations in India.",
        "The company plans to open new stores in New Delhi and Mumbai.",
        "Microsoft also announced new investments in artificial intelligence.",
    ]
    print("Dataset loaded successfully.")

    for i, document in enumerate(documents):
        print("Document", i + 1, ":", document)

    print("First Document:")
    print(documents[0])

    total_documents = len(documents)
    total_words = sum(len(doc.split()) for doc in documents)
    all_text = " ".join(documents)
    words = all_text.lower().split()
    unique_words = set(words)
    average_words = total_words / total_documents
    total_characters = sum(len(doc) for doc in documents)
    average_characters = total_characters / len(documents)

    all_words = " ".join(documents).lower().split()
    word_frequency = Counter(all_words)
    total_sentences = sum(len(sent_tokenize(doc)) for doc in documents)

    print("CORPUS STATISTICS")
    print("-------------------------")
    print("Total Documents:", total_documents)
    print("Total Sentences:", total_sentences)
    print("Total Words:", total_words)
    print("Unique Words:", len(unique_words))
    print("Average Words per Document:", round(average_words, 2))
    print("Total Characters:", total_characters)
    print("Average Characters per Document:", round(average_characters, 2))
    print("\nTop 10 Most Frequent Words:")
    print(word_frequency.most_common(10))


if __name__ == "__main__":
    main()
