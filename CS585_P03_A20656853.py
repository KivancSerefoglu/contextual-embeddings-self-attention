import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import random
import gensim.downloader as gsd
import argparse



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

    # For demonstration, pick two random words from the vocabulary.
    # For simplicity, look only at a subset of lowercase alphabetic words
    # to avoid phrases, numbers, and cases like "Wal_Mart".
    word_candidates = [w for w in model.index_to_key if w.isalpha() and w.islower()]
    random_word1, random_word2 = random.sample(word_candidates, 2)

    # Cosine similarity between the two word vectors.
    similarity = model.similarity(random_word1, random_word2)
    print(f"Words: '{random_word1}' and '{random_word2}'")
    print(f"Cosine similarity: {similarity:.4f}")


# TODO: ask the user for a sentence and tokenize it on white space

# TODO: check all tokens are in the embeddings; otherwise print
#       "Embeddings for some tokens are not available. Run the program
#       again and try a different sentence" and exit

# TODO: show the numbered word menu (with EXIT) and let the user pick WORD

# TODO: simplified self-attention (sequential; Q and K via PCA/t-SNE at
#       ~10% of D; V = static embedding)

# TODO: 3 static neighbors of static WORD, 3 static neighbors of
#       contextualized WORD

# TODO: single 3D plot of static WORD, contextualized WORD, and both
#       neighbor sets


def main():
    pass
    


if __name__ == "__main__":
    main()
