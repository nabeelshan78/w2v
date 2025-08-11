# 🧠 Word2Vec from Scratch in PyTorch: CBOW & Skip-gram

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A hands-on implementation of the foundational Word2Vec models—**Continuous Bag of Words (CBOW)** and **Skip-gram**—built from scratch using PyTorch. This repository is designed to provide a clear, intuitive, and code-first understanding of how words can be transformed into meaningful numerical vectors (embeddings).

This project covers the full lifecycle: from text preprocessing and data loading to model training, and finally, to evaluating the embeddings through similarity search and **t-SNE visualization**.

---

## ✨ Features

* **Two Core Architectures:** Clean, well-documented implementations of both:
    * **CBOW:** Predicting a target word from its surrounding context words.
    * **Skip-gram:** Predicting surrounding context words from a single target word.
* **PyTorch Implementation:** Leverages PyTorch's `nn.Module`, `DataLoader`, and optimizers for an efficient and standard workflow.
* **Embedding Visualization:** Uses `scikit-learn`'s **t-SNE** to project the high-dimensional word embeddings into a 2D space, making it easy to visualize word relationships.
* **Quantitative Evaluation:** Includes a function to find the most similar words based on **cosine similarity**, providing a concrete way to test the quality of the learned embeddings.
* **Jupyter Notebooks:** The entire process is demonstrated in easy-to-follow notebooks (`cbow.ipynb` and `skip-gram.ipynb`).

---

## 🚀 Models Implemented

Word2Vec transforms words into vectors, positioning similar words close together in a high-dimensional space. This allows us to capture semantic relationships mathematically.

### 1. Continuous Bag of Words (CBOW)

The CBOW model learns to predict a target word by looking at its context (the words surrounding it). The "bag of words" approach means the model treats the context words as an unordered collection.

* **Objective:** Predict the center word `w(t)` given the context words `w(t-2), w(t-1), w(t+1), w(t+2)`.
* **Analogy:** Imagine a sentence with a blank: "The fluffy ___ played with yarn." CBOW tries to predict that the blank is "cat".
* **Loss Function:** The model is trained to maximize the conditional probability of the target word given the context, which translates to minimizing the cross-entropy loss.  

$$
\text{Objective} = \max P(w_t \mid w_{t-n}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+n})
$$

### 2. Skip-gram

The Skip-gram model does the reverse of CBOW. It learns to predict the surrounding context words given a single target word. It's known to perform better for infrequent words compared to CBOW. For rare words, you get more gradient updates because each rare word appears as a center word less often but still tries to predict multiple contexts. This gives stronger learning signals per rare word occurrence.



* **Objective:** Predict the context words `w(t-n), ..., w(t+n)` given the center word `w(t)`.
* **Analogy:** Given the word "cat", Skip-gram tries to predict words like "fluffy", "played", "yarn", and "meow".
* **Loss Function:** The model is trained to maximize the probabilities of the context words given the target word.  

$$
\text{Objective} = \max \prod_{\substack{i=-n \\ i \neq 0}}^{n} P(w_{t+i} \mid w_t)
$$






### Comparison at a Glance

| Feature        | Continuous Bag of Words (CBOW)      | Skip-gram                                 |
|----------------|-------------------------------------|-------------------------------------------|
| **Goal** | Predict target word from context    | Predict context words from target word    |
| **Speed** | Faster to train                     | Slower, as it makes more predictions      |
| **Performance**| Good for frequent words             | Excellent for infrequent words & datasets |
| **Input** | Multiple context words (e.g., `["the", "fluffy", "played"]`) | A single target word (e.g., `"cat"`) |
| **Output** | A single target word (e.g., `"cat"`) | Multiple context words (e.g., `["the", "fluffy", "played"]`) |

---

## 📊 Results & Visualizations

The quality of the learned embeddings is assessed both visually with t-SNE and quantitatively with cosine similarity.

### Loss Curves

The training loss steadily decreases for both models, indicating successful learning.

| CBOW Training Loss | Skip-gram Training Loss |
| :---: | :---: |
| <img src="images/cbow_loss_epoch.png" width="400"> | <img src="images/skipg_loss_epoch.png" width="400"> |

### t-SNE Embedding Visualization

The high-dimensional embeddings are projected into 2D space. We can observe semantically similar words clustering together.

| CBOW Embeddings (t-SNE) | Skip-gram Embeddings (t-SNE) |
| :---: | :---: |
| <img src="images/cbow_embd_tsne.png" width="400"> | <img src="images/skipg_embd_tsne.png" width="400"> |

### Word Similarity (Cosine Distance)

Here are some examples of finding the most similar words from the trained Skip-gram model:

* **`find_similar_words("warm", ...)`**
    * **Output:** `['welcome', 'wore', 'vigorously', 'remarkable', 'time']`
    * *Analysis: The model correctly associates "warm" with "welcome" (a common collocation).*

* **`find_similar_words("sky", ...)`**
    * **Output:** `['mountains', 'put', 'dog', 'against', 'puppy']`
    * *Analysis: A strong link is found between "sky" and "mountains", which frequently appear in similar contexts.*

---

## 📁 Project Structure

```bash
Word2Vec-Implementations-PyTorch/
│
├── cbow.ipynb                  # Notebook for CBOW model training and evaluation
├── skip-gram.ipynb             # Notebook for Skip-gram model training and evaluation
│
├── cbow_embeddings.npy         # Saved embeddings from the CBOW model
├── skipgram_embeddings.npy     # Saved embeddings from the Skip-gram model
│
├── data/
│   └── text_data.txt           # The toy text corpus for training
│
└── images/
├── cbow_embd_tsne.png      # t-SNE plot for CBOW
├── cbow_loss_epoch.png     # Loss curve for CBOW
├── skipg_embd_tsne.png     # t-SNE plot for Skip-gram
└── skipg_loss_epoch.png    # Loss curve for Skip-gram
```

---

## Technologies Used
* Python 3.8+
* PyTorch
* TorchText
* NumPy
* Scikit-learn
* Matplotlib
* Jupyter Notebook

---
