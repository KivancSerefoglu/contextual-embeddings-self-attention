import random

import gensim.downloader as gsd

# You may need to install gensim first with: pip install gensim
# Download and load the Google News word2vec vectors.
model = gsd.load("word2vec-google-news-300")

# Alternative sets: "glove-wiki-gigaword-300" (GloVe) or
# "fasttext-wiki-news-subwords-300".

# For demonstration, pick two random words from the vocabulary.
# For simplicity, look only at a subset of lowercase alphabetic words
# to avoid phrases, numbers, and cases like "Wal_Mart".
word_candidates = [w for w in model.index_to_key if w.isalpha() and w.islower()]
random_word1, random_word2 = random.sample(word_candidates, 2)

# Cosine similarity between the two word vectors.
similarity = model.similarity(random_word1, random_word2)
print(f"Words: '{random_word1}' and '{random_word2}'")
print(f"Cosine similarity: {similarity:.4f}")
2