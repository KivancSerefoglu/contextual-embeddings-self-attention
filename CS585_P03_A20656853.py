import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import random
import gensim.downloader as gsd




EMBEDDING_FILE = "embeddings/embeddings_D50.txt"


# ---------------------------------------------------------------------------
# Copied unchanged from PA2 (nearest_neighbors.py)
# ---------------------------------------------------------------------------

def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return np.dot(a, b) / denominator


def find_nearest_neighbors(word, embeddings, k):
    target_vector = embeddings[word]
    similarities = []

    for other_word, vector in embeddings.items():
        if other_word == word:
            continue

        similarity = cosine_similarity(target_vector, vector)
        similarities.append((other_word, similarity))

    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:k]


def plot_embeddings(word, neighbors, embeddings, embedding_file=EMBEDDING_FILE):
    # Target word + K nearest neighbors
    words = [word] + [neighbor for neighbor, _ in neighbors]

    vectors = np.array([
        embeddings[w] for w in words
    ])

    original_dimensions = vectors.shape[1]

    # Reduce dimensions to 3 using PCA
    if original_dimensions > 3:
        pca = PCA(n_components=3)
        coordinates = pca.fit_transform(vectors)
        method = "PCA"

    elif original_dimensions == 3:
        coordinates = vectors
        method = "None (already 3D)"

    else:
        # For D = 1 or D = 2, pad missing coordinates with zeros
        coordinates = np.zeros((len(words), 3))
        coordinates[:, :original_dimensions] = vectors
        method = "Zero padding"

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Plot target word
    ax.scatter(
        coordinates[0, 0],
        coordinates[0, 1],
        coordinates[0, 2],
        c="red",
        s=120,
        label="Target word"
    )

    # Plot nearest neighbors
    ax.scatter(
        coordinates[1:, 0],
        coordinates[1:, 1],
        coordinates[1:, 2],
        c="blue",
        s=60,
        label="Nearest neighbors"
    )

    # Add word labels
    for i, w in enumerate(words):
        ax.text(
            coordinates[i, 0],
            coordinates[i, 1],
            coordinates[i, 2],
            w,
            fontsize=10
        )

    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.set_zlabel("Dimension 3")

    ax.set_title(
        f"Word2Vec: '{word}' and {len(neighbors)} Nearest Neighbors\n"
        f"Embedding file: {embedding_file}"
    )

    ax.legend()

    plt.tight_layout()
    plt.show()

    return method


# ---------------------------------------------------------------------------
# PA3 — TODO
# ---------------------------------------------------------------------------

# TODO: load static embeddings (gensim, "word2vec-google-news-300")

def load_static_embeddings():

    model = gsd.load("word2vec-google-news-300")

    return model





def ask_sentence(model):

    # TODO: ask the user for a sentence and tokenize it on white space

    sentence = input("Input sentence: ")

    tokens = sentence.split()

    # TODO: check all tokens are in the embeddings; otherwise print
    #       "Embeddings for some tokens are not available. Run the program
    #       again and try a different sentence" and exit

    for token in tokens:
        if token not in model:
            print("Embeddings for some tokens are not available. Run the program " \
            "again and try a different sentence")
            raise SystemExit(1)


    

    return tokens


 # TODO: show the numbered word menu (with EXIT) and let the user pick WORD

def choose_word(tokens):

    print("\nWhich word do you want to analyze?")

    for i, token in enumerate(tokens, start=1):
        print(f"[{i}] {token}")

    exit_option = len(tokens) + 1
    print(f"[{exit_option}] EXIT")

    while True:
        choice = input("Your choice: ").strip()

        if choice.isdigit() and 1 <= int(choice) <= exit_option:
            choice = int(choice)

            if choice == exit_option:
                return None

            # Return the position, not the word (tokens can repeat)
            return choice - 1

        print(f"Please enter a number between 1 and {exit_option}.")




# TODO: simplified self-attention (sequential; Q and K via PCA/t-SNE at
#       ~10% of D; V = static embedding)

# TODO: 3 static neighbors of static WORD, 3 static neighbors of
#       contextualized WORD

# TODO: single 3D plot of static WORD, contextualized WORD, and both
#       neighbor sets


def main():

    model = load_static_embeddings()
    tokens = ask_sentence(model)

    # Keep showing the menu until the user picks EXIT
    while True:
        index = choose_word(tokens)

        if index is None:
            break

        word = tokens[index]
        print(f"WORD: {word}")
    


if __name__ == "__main__":
    main()
