# Word2Vec from Scratch (Pure NumPy)

A high-performance implementation of **Skip-Gram with Negative Sampling (SGNS)**, built entirely in NumPy — no PyTorch, no TensorFlow, no autograd.

---

## 🚀 Key Features

- **Pure NumPy core** — manual forward pass, gradient derivations, and SGD updates
- **Subsampling of frequent words** — reduces stop-word noise, improves semantic quality
- **Unigram noise table** — precomputed $O(1)$ negative sampling
- **Vectorised gradients** — batch operations via `np.einsum`
- **Memory efficiency** — `float32` / `int32` throughout; halves footprint vs. default dtypes
- **Deduplicated scatter-add** — correct and fast weight updates when duplicate IDs appear in a batch

---

## 🧠 The Mathematics

### 1. Skip-Gram Objective

The skip-gram model learns two embedding matrices:

- $\mathbf{W}_{in} \in \mathbb{R}^{|V| \times d}$ — center word embeddings (rows are $\mathbf{u}_w$)
- $\mathbf{W}_{out} \in \mathbb{R}^{|V| \times d}$ — context word embeddings (rows are $\mathbf{v}_c$)

The raw compatibility score between center word $w$ and context word $c$ is:

$$s(w, c) = \mathbf{u}_w^\top \mathbf{v}_c$$

The full softmax objective would be:

$$P(c \mid w) = \frac{\exp(s(w,c))}{\sum_{c' \in V} \exp(s(w,c'))}$$

Computing this requires a sum over the entire vocabulary at every step — intractable for large $|V|$.

### 2. Negative Sampling Loss

Negative Sampling replaces the softmax with a binary classification problem: can the model distinguish a real $(w, c^+)$ pair from $K$ randomly drawn noise pairs $(w, c^-_k)$?

The per-pair loss is:

$$\mathcal{L} = -\log \sigma(\mathbf{u}_w^\top \mathbf{v}_{c^+}) - \sum_{k=1}^{K} \log \sigma(-\mathbf{u}_w^\top \mathbf{v}_{c^-_k})$$

where $\sigma(x) = \frac{1}{1 + e^{-x}}$.

The first term maximises the score for the true context. Each term in the sum penalises high scores for noise words. Together they push real pairs together and noise pairs apart.

### 3. Gradient Derivations

Let $s^+$ and $s^-_k$ denote the positive and negative dot products:

$$
s^{+} = \mathbf{u}_{w}^{\top} \mathbf{v}_{c^{+}}, \qquad s^{-}_{k} = \mathbf{u}_{w}^{\top} \mathbf{v}_{c^{-}_{k}}
$$

**Positive context vector** $\mathbf{v}_{c^+}$:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{v}_{c^{+}}} = (\sigma(s^{+}) - 1) \cdot \mathbf{u}_{w}
$$

The factor $(\sigma(s^{+}) - 1) \in [-1, 0)$ — when the model is wrong ($\sigma \approx 0$) the gradient is large; when confident and correct ($\sigma \approx 1$) the gradient vanishes.

**Negative context vectors** $\mathbf{v}_{c^-_k}$:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{v}_{c^{-}_{k}}} = \sigma(s^{-}_{k}) \cdot \mathbf{u}_{w}
$$

This factor lies in $(0, 1]$ — if the model wrongly scores a noise word highly, the gradient is large and pushes the negative context vector away from $\mathbf{u}_{w}$.

**Center word vector** $\mathbf{u}_w$:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{u}_{w}} = (\sigma(s^{+}) - 1) \cdot \mathbf{v}_{c^{+}} + \sum_{k=1}^{K} \sigma(s^{-}_{k}) \cdot \mathbf{v}_{c^{-}_{k}}
$$

The first term pulls $\mathbf{u}_w$ toward its true context; the sum pushes it away from all $K$ noise contexts.


### 4. Parameter Updates (SGD)

$$\theta \leftarrow \theta - \eta_t \cdot \nabla_\theta \mathcal{L}$$

Learning rate decays linearly from $\eta_0$ to $10^{-4} \eta_0$:

$$\eta_t = \max\left(\eta_0 \left(1 - \frac{t}{T}\right),\ 10^{-4} \cdot \eta_0\right)$$

where $t$ is the current step and $T$ is the total number of steps across all epochs.

### 5. Noise Distribution

Negative samples are drawn from a smoothed unigram distribution:

$$P_n(w) \propto f(w)^{0.75}$$

where $f(w)$ is the word's corpus frequency. The 0.75 exponent (from the original Word2Vec paper) compresses the frequency gap — rare words appear as negatives more often than under a raw unigram, improving embeddings for the long tail of the vocabulary.

---

## ⚙️ Implementation Details

### Subsampling Frequent Words

Before training, tokens are randomly discarded with probability:

$$P(\text{discard} \mid w) = 1 - \sqrt{\frac{t}{f(w)}}, \qquad t = 10^{-5}$$

High-frequency words like *"the"* and *"of"* are discarded most aggressively. This speeds up training and sharpens the signal for semantically meaningful co-occurrences.

### Deduplicated Scatter-Add

Updating embeddings from a batch is non-trivial: the same word ID can appear multiple times, and a naive `W[ids] -= lr * grads` applies only the **last** gradient for any repeated ID. `np.add.at` is correct but slow. The `_scatter_add` method used here:

1. Finds unique word IDs in the batch via `np.unique`
2. Accumulates all gradients for those IDs into a small temporary matrix
3. Applies a single vectorised `-=` to the weight matrix

This is both correct and fast — the expensive accumulation happens on a tiny unique-count array, not the full weight matrix.

### Numerical Stability

The sigmoid is clipped to $[-15, 15]$ before `exp` to prevent overflow. The loss uses:

$$\log \sigma(x) = -\log(1 + e^{-x}) = -\text{logaddexp}(0, -x)$$

`np.logaddexp` computes $\log(e^a + e^b)$ in a numerically stable way, avoiding catastrophic cancellation near zero.

### Negative Sample Buffer

Rather than calling `np.random.choice` per batch, a buffer of $10^7$ pre-sampled noise IDs is drawn from the unigram table at once and consumed sequentially. The buffer is refilled whenever exhausted. This makes sampling effectively free during the inner loop.

---

## 🏋️ Training

Trained on **17M raw tokens** → **4.7M tokens** remaining after subsampling (subsampling removed ~72% of tokens, mostly stop words). The 71,290-word vocabulary produced **28M skip-gram pairs** across a window size of 5.

| Epoch | Loss |
| :---: | :---: |
| 1 | 2.6225 |
| 2 | 2.2961 |
| 3 | 2.1841 |
| 4 | 2.1163 |
| 5 | 2.0704 |
| 6 | 2.0373 |
| 7 | 2.0118 |
| 8 | 1.9915 |
| 9 | 1.9750 |
| 10 | 1.9620 |

Loss decreases consistently across all 10 epochs, confirming stable convergence with no learning rate instability or divergence.

---

## 📈 Results

Trained on **Text8** (first 100 MB of cleaned English Wikipedia).

### Semantic Similarity

| Word A | Word B | Cosine Similarity | Label |
| :--- | :--- | :---: | :--- |
| software | developer | 0.6511 | ✅ strong |
| king | queen | 0.6024 | ✅ strong |
| software | banana | 0.1602 | ❌ weak |

### Nearest Neighbours

```
Nearest to 'computer':
  1. computers       0.7721
  2. hardware        0.7586
  3. integrator      0.7280
  4. vba             0.6910
  5. computing       0.6859
```

### Analogies

| Query | Top Result | Score |
| :--- | :--- | :---: |
| king − man + woman | **queen** ✅ | 0.58 |
| paris − france + germany | **berlin** ✅ | 0.69 |
| bigger − big + small | **larger** ✅ | 0.56 |

The classic **king − man + woman = queen** analogy demonstrates that the model has learned linear relational structure: the difference vector $\vec{king} - \vec{man}$ encodes "royalty independent of gender", which when added to $\vec{woman}$ lands near $\vec{queen}$.

---

## 🛠️ Project Structure

```
.
├── train.py          # Preprocessing, unigram table, Word2VecSGNS class, training loop
├── test.py           # Similarity, nearest-neighbour, and analogy evaluation
├── W_in.npy          # Trained input embeddings  (vocab × 100)
├── W_out.npy         # Trained output embeddings (vocab × 100)
├── word_to_id.json   # Vocabulary → integer ID mapping
└── text.txt          # Text8 corpus (~100 MB)
```

---

## ⚙️ Hyperparameters

| Parameter | Value |
| :--- | :---: |
| Embedding dimension $d$ | 100 |
| Context window size | 5 |
| Negative samples $K$ | 5 |
| Batch size | 4096 |
| Epochs | 10 |
| Initial learning rate $\eta_0$ | 0.025 |
| Min word count | 5 |
| Subsample threshold $t$ | $10^{-5}$ |

---

## 🏃 How to Run

> `text.txt` is not included in this repository due to file size.
> Download the **Text8** corpus from http://mattmahoney.net/dc/text8.zip,
> extract it, and rename the file to `text.txt` in the project root.

**Train:**

```bash
python train.py
```

**Evaluate:**

```bash
python test.py
```

Both scripts expect `text.txt` and the `.npy` / `.json` files in the same directory.

---

## 📚 References

- Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* (2013)
- Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013)
