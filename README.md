# Contextual embeddings with self-attention

A simplified self-attention step over static word2vec vectors, written in NumPy. It shows how a word's embedding, and its nearest neighbors, change with the sentence around it.

Built for CS 585 (Natural Language Processing) at Illinois Institute of Technology, Fall 2026.

## How it works

- **Static embeddings:** the pretrained `word2vec-google-news-300` vectors, loaded with Gensim.
- **Queries and keys:** no weights are trained. Two PCA projections to 30 dimensions, fitted on different slices of the vocabulary, stand in for the query and key matrices.
- **Values:** the static embeddings themselves.
- **Attention:** scaled dot-product scores and a softmax, computed one token at a time.
- **Comparison:** the 3 nearest neighbors of the static and contextualized vectors by cosine similarity, plotted together in 3D with PCA.

## Setup

```bash
pip install numpy matplotlib scikit-learn gensim
```

The first run downloads the pretrained vectors, which are about 1.6 GB.

## Usage

```bash
python contextual_embeddings.py
```

Enter a sentence, then pick a word from the menu. The script prints the attention weights, the similarity between the static and contextualized vectors, and both neighbor lists. It also saves the plot as `plot_<word>.png`.

Every word in the sentence must be in the pretrained vocabulary, otherwise the script asks you to try another sentence.

## Example

![Static and contextualized embeddings of "bank"](plot_bank.png)

The static vector for "bank" sits next to "Bank", "banks" and "banking". The contextualized one moves toward "river" and "sat".
