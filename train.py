import numpy as np
from collections import Counter
import math
import json


# Preapare data
def preprocess(text, min_count=5, subsample_t=1e-5):
    print("\n--- Preprocessing ---")

    # 1. Tokenize (Text8 was used, it is already clean, so just split)
    raw_words = text.lower().split()
    
    # 2. Filter rare words to reduce noise and model size
    word_counts = Counter(raw_words)
    words = [w for w in raw_words if word_counts[w] >= min_count]
    
    # 3. Create lookup tables
    vocab = sorted([w for w in word_counts if word_counts[w] >= min_count], key=word_counts.get, reverse=True)  # list of words from most to least common
    word_to_id = {word: i for i, word in enumerate(vocab)}
    id_to_word = {i: word for i, word in enumerate(vocab)}
    
    # 4. Convert text to list of IDs
    indexed_text = np.array([word_to_id[w] for w in words if w in word_to_id], dtype=np.int32)  # dtype=np.int32 -> uses half cache and memory than int64

    # 5. Subsampling Frequent Words (randomly discard tokens from indexed_text before training. High-frequency words get discarded most often. those will probably be 'a', 'and', 'the',...)
    # After building indexed_text, compute frequency of each word ID
    total_words = len(indexed_text)
    freq = np.bincount(indexed_text) / total_words                          # vectorized: freq of every word ID at once
    keep_prob = np.minimum(1.0, np.sqrt(subsample_t / freq))                # vectorized: P(keep) for every word ID at once
    mask = np.random.rand(len(indexed_text)) < keep_prob[indexed_text]      # one random draw per token; mask: True = keep this token, False = discard it
    indexed_text = indexed_text[mask]                                       # applies the mask, keeping only surviving tokens

    print(f"Total raw words in file: {len(raw_words)}")
    print(f"Vocabulary Size: {len(vocab)}")
    print(f"Words removed (count < {min_count}): {len(raw_words) - len(words)}")
    print(f"Processed tokens remaining: {len(indexed_text)}")

    return indexed_text, word_to_id, id_to_word, word_counts


# Create lookup table
def create_unigram_table(word_to_id, id_to_word, word_counts, table_size=10**6):
    print("\n--- Building Negative Sampling Table ---")
    # A giant lookup table so that during training, sampling negative words is just a cheap array index — no expensive probability calculations per batch
    
    vocab_size = len(word_to_id)
    f = np.array([word_counts[id_to_word[i]] for i in range(vocab_size)])   # f[0] = count of the most frequent word, f[1] = count of the second most frequent, etc.
    # Probability distribution that sums to 1
    p = f**0.75 / np.sum(f**0.75)       # power of 0.75 is the Word2Vec standard for pulling frequent words down and rare words up
    
    # Create a large array of IDs where each ID appears proportional to p
    cdf = np.cumsum(p)
    table = np.searchsorted(cdf, np.random.rand(table_size)).astype(np.int32)

    print(f"Unigram table created with {table_size} entries.")
    print(f"Sample from table (Word IDs): {table[:10]}")

    return table


class Word2VecSGNS:
    def __init__(self, vocab_size, embed_size=100, lr=0.01):
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.lr = lr
        
        # Initialize weights with small random values
        # float32: halves memory vs float64(default) and is faster on CPU, Word2Vec is not precision sensitive so its fine
        self.W_in  = np.random.uniform(-0.5/embed_size, 0.5/embed_size, (vocab_size, embed_size)).astype(np.float32)    # center word
        self.W_out = np.random.uniform(-0.5/embed_size, 0.5/embed_size, (vocab_size, embed_size)).astype(np.float32)    # context word

        print(f"\n--- Model Initialized ---")

    # The sigmoid function, squashes any real number into (0, 1). Used to turn dot products into probabilities.
    def sigmoid(self, x):
        # Use np.clip to prevent overflow errors in exp
        return 1 / (1 + np.exp(-np.clip(x, -15, 15)))
    
    # Numerically stable log(sigmoid(x)) — avoids precision loss when sigmoid approaches 0
    def log_sigmoid(self, x):
        return -np.logaddexp(0, -x)
    
    def _scatter_add(self, matrix, indices, grads, lr):
        # Deduplicate indices before updating — much faster than np.add.at on large matrices because the slow accumulation happens on a tiny unique-count array, then a single vectorised -= hits the weight matrix.
        unique_ids, inverse = np.unique(indices, return_inverse=True)
        grad_acc = np.zeros((len(unique_ids), self.embed_size), dtype=np.float32)   # Creates a small temporary gradient accumulation matrix — one row per unique word ID, not per batch entry. Much smaller than the full weight matrix.
        # np.add.at is required (not +=) because the same index can appear multiple times in a batch; += would apply only the last update where add.at accumulates all of them.
        # add.at is slow and bottleneck; The proper fix would require Cython, Numba or moving to some framework
        np.add.at(grad_acc, inverse, grads)
        matrix[unique_ids] -= lr * grad_acc # weight matrix whose word IDs appeared in this batch

    def train_step(self, center_ids, context_ids, negative_samples, lr):
        # B = batch size (4096),     D = embedding size (100),    K = number of negative samples (5)
        # center_ids       : (B,)    int32 — batch of center word IDs
        # context_ids      : (B,)    int32 — batch of positive context IDs
        # negative_samples : (B, K)  int32 — K negatives per pair
        
        # 1. Forward Pass
        # Get vectors
        u_w   = self.W_in[center_ids]                                                           # (B, D)  Center word vectors
        v_c   = self.W_out[context_ids]                                                         # (B, D)  Positive context vectors
        v_neg = self.W_out[negative_samples]                                                    # (B, K, D)  Negative context vectors

        # for each item in the batch, compute the dot product between center and context vector
        pos_dot  = np.einsum('bd,bd->b',   u_w, v_c)                                            # (B,)
        # same but for all K negatives at once
        neg_dots = np.einsum('bd,bkd->bk', u_w, v_neg)                                          # (B, K)
        
        # Calculate scores - Converts raw dot product scores into probabilities between 0 and 1
        pos_score  = self.sigmoid(pos_dot)                                                      # (B,)
        neg_scores = self.sigmoid(neg_dots)                                                     # (B, K)
        
        # 2. Gradients (The Calculus)
        # Error for positive: (prediction - target) where target is 1
        grad_v_pos = (pos_score - 1)[:, None] * u_w                                             # (B, D)
        
        # Error for negative: (prediction - target) where target is 0; This results in (neg_score - 0) * u_w
        grad_v_neg = np.einsum('bk,bd->bkd', neg_scores, u_w)                                   # (B, K, D)
        
        # Gradient for the center word is the sum of errors from pos and neg contexts
        # (pos_score - 1)[:, None] -> pull center word toward its real context        np.einsum('bk,bkd->bd', neg_scores, v_neg) —> push center word away from all K fake contexts
        grad_u_w = (pos_score - 1)[:, None] * v_c + np.einsum('bk,bkd->bd', neg_scores, v_neg)  # (B, D)
        
        # 3. Parameter Updates (SGD)
        # insteead of np.add.at
        # Safe because ravel() and reshape(-1, D) traverse (B, K) in the same row-major order, so index i in the flat indices corresponds to row i of the flat gradients.
        # Fragile only if the two shapes diverge — they can't here since both derive from the same (B, K) negative_samples array.
        self._scatter_add(self.W_in,  center_ids, grad_u_w, lr)
        self._scatter_add(self.W_out, context_ids, grad_v_pos, lr)
        self._scatter_add(self.W_out, negative_samples.ravel(), grad_v_neg.reshape(-1, self.embed_size), lr)
        
        # Return loss for monitoring
        # loss is computed from the pre-update scores (pos_score, neg_scores) but returned after the weight matrices have already been modified.
        # This means printed loss is slightly optimistic but trends correctly — acceptable for monitoring; should not be used for exact diagnostics.
        loss = -self.log_sigmoid(pos_dot) - np.sum(self.log_sigmoid(-neg_dots), axis=1)
        return loss.mean()


# Sliding Window (this function walks through the entire corpus and yields every (center, context) pair by sliding a window over each word)
def get_target_context_pairs(indexed_text, window_size=5):
    for i, center_id in enumerate(indexed_text):
        # Define the boundaries of the window
        actual_window = np.random.randint(1, window_size + 1)   # Randomly picks a window radius between 1 and window_size

        # don't go out of bounds at the start or end of the text.
        start = max(0, i - actual_window)
        end = min(len(indexed_text), i + actual_window + 1)
        
        # Get all words in window except the center word itself
        for j in range(start, end):
            if i == j:
                continue
            context_id = indexed_text[j]
            yield center_id, context_id


# Materialize into Arrays
def build_pairs(indexed_text, window_size):
    # Build and return all (center, context) pair arrays from the corpus once, before the epoch loop.
    # This avoids re-running the Python generator every epoch and lets NumPy shuffle and slice the data cheaply with array indexing.
    print("Building pair arrays... ", end="", flush=True)
    pairs = np.array(list(get_target_context_pairs(indexed_text, window_size)), dtype=np.int32)
    all_centers  = pairs[:, 0]
    all_contexts = pairs[:, 1]
    n_pairs = len(all_centers)
    # Warning about memory consumption: pairs is (n_pairs, 2) int32 = 8 bytes per pair
    estimated_mb = n_pairs * 2 * 4 / 1e6
    print(f"{n_pairs:,} pairs ready. (Memory: ~{estimated_mb:.0f} MB)")
    return all_centers, all_contexts


# Full Training Loop
def train(model, all_centers, all_contexts, neg_sampling_table, epochs, batch_size, num_negative_samples):
    # Run the full training loop and return the trained model.
    print("\n--- Training Started ---")

    n_pairs = len(all_centers)
    total_steps = epochs * math.ceil(n_pairs / batch_size)      # total number of batches across all epochs combined
    step = 0

    # Pre-generate a large buffer of negative samples — faster than calling np.random.choice for every batch individually
    BUFFER_SIZE = 10_000_000
    neg_buffer = neg_sampling_table[np.random.randint(0, len(neg_sampling_table), size=BUFFER_SIZE)].astype(np.int32)
    buf_ptr = 0

    for epoch in range(epochs):
        total_loss   = 0.0
        total_tokens = 0

        # Shuffle pairs at the start of each epoch
        perm = np.random.permutation(n_pairs)
        centers_epoch = all_centers[perm]
        contexts_epoch = all_contexts[perm]

        # Slice out one batch
        for start in range(0, n_pairs, batch_size):
            end = min(start + batch_size, n_pairs)
            b_centers = centers_epoch[start:end]    # (B,)
            b_contexts = contexts_epoch[start:end]  # (B,)
            B = len(b_centers)                      # actual batch size

            # Decay lr using the model's initial lr
            current_lr = max(model.lr * (1 - step / total_steps), model.lr * 0.0001)
            step += 1

            # Refill buffer when exhausted
            if buf_ptr + B * num_negative_samples > BUFFER_SIZE:
                neg_buffer = neg_sampling_table[np.random.randint(0, len(neg_sampling_table), size=BUFFER_SIZE)].astype(np.int32)
                buf_ptr = 0
            neg_samples = neg_buffer[buf_ptr : buf_ptr + B * num_negative_samples].reshape(B, num_negative_samples)
            buf_ptr += B * num_negative_samples

            # Replace any negative that collides with its own center or context word.
            # Treating the true context as a "noise" word corrupts the gradient signal.
            MAX_COLLISION_RETRIES = 10
            for _ in range(MAX_COLLISION_RETRIES):
                collision_mask = ((neg_samples == b_centers[:, None]) | (neg_samples == b_contexts[:, None]))
                if not collision_mask.any():
                    break
                n_collisions = collision_mask.sum()
                neg_samples[collision_mask] = neg_sampling_table[np.random.randint(0, len(neg_sampling_table), size=n_collisions)]
            # any remaining collisions after MAX_COLLISION_RETRIES are left as-is; rare and harmless on a realistically-sized vocabulary

            loss = model.train_step(b_centers, b_contexts, neg_samples, current_lr)
            total_loss   += loss * B   # weight by actual batch size, not just +1
            total_tokens += B

        print(f"Epoch {epoch+1}/{epochs}  Loss: {total_loss / total_tokens:.4f}")

    print("\n--- Training Finished ---")
    return model



# Save embeddings and vocabulary to disk.
def save_model(model, word_to_id):
    np.save('W_in.npy', model.W_in)
    np.save('W_out.npy', model.W_out)       # needed for fine-tuning
    with open('word_to_id.json', 'w', encoding='utf-8') as f:   # np.save('word_to_id.npy', word_to_id) can make problems for loading
        json.dump(word_to_id, f, ensure_ascii=False)
    print("\n--- Model Saved ---")



def main():
    # Parameters
    EPOCHS               = 10
    WINDOW_SIZE          = 5
    EMBED_SIZE           = 100
    BATCH_SIZE           = 4096
    NUM_NEGATIVE_SAMPLES = 5
    LEARNING_RATE        = 0.025

    # 1. Setup Data
    try:
        with open('text.txt', 'r', encoding='utf-8') as f:
            text_data = f.read()
    except FileNotFoundError:
        print("Error: 'text.txt' not found in the directory.")
        exit()

    # 2. Preprocess
    indexed_text, word_to_id, id_to_word, word_counts = preprocess(text_data)
    neg_sampling_table = create_unigram_table(word_to_id, id_to_word, word_counts)  # Create the table once before training starts

    # 3. Build training pairs
    all_centers, all_contexts = build_pairs(indexed_text, WINDOW_SIZE)

    # 4. Train
    model = Word2VecSGNS(vocab_size=len(word_to_id), embed_size=EMBED_SIZE, lr=LEARNING_RATE)
    train(model, all_centers, all_contexts, neg_sampling_table, EPOCHS, BATCH_SIZE, NUM_NEGATIVE_SAMPLES)

    # 5. Save
    save_model(model, word_to_id)



if __name__ == "__main__":
    main()