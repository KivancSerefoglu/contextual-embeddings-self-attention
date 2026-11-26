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
def build_projections(model):

    # No query / key weight matrices: use PCA projections instead.
    # Fit them on two different slices of the vocabulary so that the
    # query and key spaces differ (like W_Q != W_K).
    qk_dim = round(0.10 * model.vector_size)

    query_pca = PCA(n_components=qk_dim).fit(model.vectors[:10000])
    key_pca = PCA(n_components=qk_dim).fit(model.vectors[10000:20000])

    return query_pca, key_pca


def self_attention(tokens, model, query_pca, key_pca):

    static = np.array([model[token] for token in tokens])

    queries = query_pca.transform(static)
    keys = key_pca.transform(static)
    values = static  # identity value matrix

    n = len(tokens)
    d_k = keys.shape[1]

    contextualized = np.zeros_like(static)
    attention = np.zeros((n, n))

    # Sequential: one token at a time
    for i in range(n):
        scores = np.zeros(n)

        for j in range(n):
            scores[j] = np.dot(queries[i], keys[j]) / np.sqrt(d_k)

        # Softmax (subtract the max for numerical stability)
        weights = np.exp(scores - np.max(scores))
        weights = weights / np.sum(weights)

        attention[i] = weights

        for j in range(n):
            contextualized[i] += weights[j] * values[j]

    return contextualized, attention


# TODO: 3 static neighbors of static WORD, 3 static neighbors of
#       contextualized WORD
def find_vector_neighbors(vector, model, k, exclude=()):

    # Same idea as PA2's find_nearest_neighbors, but it takes a vector
    # (so it also works for the contextualized one) and computes all
    # cosine similarities at once instead of looping over 3M words
    similarities = model.cosine_similarities(vector, model.vectors)
    order = np.argsort(-similarities)

    neighbors = []
    for i in order:
        other_word = model.index_to_key[i]

        if other_word in exclude:
            continue

        neighbors.append((other_word, float(similarities[i])))

        if len(neighbors) == k:
            break

    return neighbors


# TODO: single 3D plot of static WORD, contextualized WORD, and both
#       neighbor sets
def plot_contextualized(word, static_vector, context_vector,
                        static_neighbors, context_neighbors, model):

    # Same structure as PA2's plot_embeddings, but with 4 groups
    labels = (
        [f"{word} (static)", f"{word} (contextualized)"]
        + [neighbor for neighbor, _ in static_neighbors]
        + [neighbor for neighbor, _ in context_neighbors]
    )

    vectors = np.array(
        [static_vector, context_vector]
        + [model[neighbor] for neighbor, _ in static_neighbors]
        + [model[neighbor] for neighbor, _ in context_neighbors]
    )

    # Reduce all points together to 3D using PCA
    pca = PCA(n_components=3)
    coordinates = pca.fit_transform(vectors)

    k = len(static_neighbors)
    groups = [
        (slice(0, 1), "red", 140, "Static WORD"),
        (slice(1, 2), "green", 140, "Contextualized WORD"),
        (slice(2, 2 + k), "blue", 60, "Static WORD neighbors"),
        (slice(2 + k, len(labels)), "orange", 60,
         "Contextualized WORD neighbors"),
    ]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    for rows, color, size, label in groups:
        ax.scatter(
            coordinates[rows, 0],
            coordinates[rows, 1],
            coordinates[rows, 2],
            c=color,
            s=size,
            label=label
        )

    # Add word labels
    for i, text in enumerate(labels):
        ax.text(
            coordinates[i, 0],
            coordinates[i, 1],
            coordinates[i, 2],
            text,
            fontsize=10
        )

    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.set_zlabel("Dimension 3")

    ax.set_title(
        f"Static vs. contextualized embedding of '{word}'\n"
        "Embeddings: word2vec-google-news-300"
    )

    ax.legend()

    plt.tight_layout()

    # Save a copy for the report
    plt.savefig(f"plot_{word}.png", dpi=150)

    plt.show()



def main():

    model = load_static_embeddings()
    query_pca, key_pca = build_projections(model)

    tokens = ask_sentence(model)

    contextualized, attention = self_attention(
        tokens, model, query_pca, key_pca
    )

    # Keep showing the menu until the user picks EXIT
    while True:
        index = choose_word(tokens)

        if index is None:
            break

        word = tokens[index]
        print(f"WORD: {word}")

        static_vector = model[word]
        context_vector = contextualized[index]

        print("\nAttention weights:")
        for token, weight in zip(tokens, attention[index]):
            print(f"  {token}: {weight:.4f}")

        print(
            "Cosine similarity (static vs. contextualized): "
            f"{cosine_similarity(static_vector, context_vector):.4f}"
        )

        static_neighbors = find_vector_neighbors(
            static_vector, model, 3, exclude={word}
        )
        context_neighbors = find_vector_neighbors(
            context_vector, model, 3, exclude={word}
        )

        print("\nStatic WORD embedding - static nearest neighbors:")
        for neighbor, similarity in static_neighbors:
            print(f"  {neighbor}: {similarity:.6f}")

        print("\nContextualized WORD embedding - static nearest neighbors:")
        for neighbor, similarity in context_neighbors:
            print(f"  {neighbor}: {similarity:.6f}")

        plot_contextualized(word, static_vector, context_vector,
                            static_neighbors, context_neighbors, model)
    


if __name__ == "__main__":
    main()
