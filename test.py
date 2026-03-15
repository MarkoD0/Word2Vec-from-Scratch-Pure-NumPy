import numpy as np
import json


# Load model
W_in = np.load('W_in.npy')
with open('word_to_id.json', 'r', encoding='utf-8') as f:
    word_to_id = json.load(f)
id_to_word = {i: w for w, i in word_to_id.items()}
# Precomputed once, reused by all functions
W_norm = W_in / (np.linalg.norm(W_in, axis=1, keepdims=True) + 1e-8)


# Helper function for output
def _score_label(score):
    if score >= 0.6:  return "strong"
    if score >= 0.35: return "related"
    if score >= 0.1:  return "weak"
    return "unrelated"


def get_similarity(word_a, word_b):
    if word_a not in word_to_id or word_b not in word_to_id: return None     # Return None if words aren't found
    return float(np.dot(W_norm[word_to_id[word_a]], W_norm[word_to_id[word_b]]))


def nearest_neighbors(word, top_n=10):
    if word not in word_to_id:
        return []
    wid = word_to_id[word]
    scores = W_norm @ W_norm[wid]   # all cosine sims in one matmul
    scores[wid] = -1.0              # exclude the query word itself

    top_ids = np.argpartition(scores, -top_n)[-top_n:]
    top_ids = top_ids[np.argsort(scores[top_ids])[::-1]]
    return [(id_to_word[i], float(scores[i])) for i in top_ids]


def analogy(pos1, pos2, neg1, top_n=5):
    # pos1 - neg1 + pos2 ≈ ?    <=>   king - man + woman ≈ queen
    for w in [pos1, pos2, neg1]:
        if w not in word_to_id:
            print(f"  '{w}' not in vocabulary")
            return []

    target  = W_norm[word_to_id[pos1]] - W_norm[word_to_id[neg1]] + W_norm[word_to_id[pos2]]
    target /= np.linalg.norm(target) + 1e-8
    scores  = W_norm @ target

    # Exclude the three input words from results
    for w in [pos1, pos2, neg1]:
        scores[word_to_id[w]] = -1.0

    top_ids = np.argpartition(scores, -top_n)[-top_n:]
    top_ids = top_ids[np.argsort(scores[top_ids])[::-1]]
    return [(id_to_word[i], float(scores[i])) for i in top_ids]



def main():
    print("\n--- Model Test Results ---")

    # TEST 1 - Similarity Tests
    print("\n--- Similarity Tests ---")
    pairs = [
        ("software", "developer"),
        ("software", "banana"),
        ("king",     "queen"),
    ]
    for wa, wb in pairs:
        sim = get_similarity(wa, wb)
        if sim is None: print(f"  '{wa}' / '{wb}':  not in vocabulary")
        else: print(f"  '{wa}' / '{wb}':  {sim:.4f}  ({_score_label(sim)})")

    # TEST 2 - Nearest neighbours
    print("\n--- Nearest Neighbours Tests ---")
    for w in ["software", "king", "computer"]:
        nbrs = nearest_neighbors(w, top_n=8)
        if not nbrs:
            print(f"  '{w}' not in vocabulary")
            continue
        print(f"\n  Nearest to '{w}':")
        for rank, (neighbor, score) in enumerate(nbrs, 1):
            print(f"    {rank}. {neighbor:<20} {score:.4f}  ({_score_label(score)})")

    # TEST 3 - Analogy Tests (expected output from combining words)
    print("\n--- Analogy Tests ---")
    tests = [
        ("king",   "woman", "man"),       # queen
        ("paris",  "germany", "france"),  # berlin
        ("bigger", "small",  "big"),      # smaller
    ]
    for pos1, pos2, neg1 in tests:
        results = analogy(pos1, pos2, neg1, top_n=3)
        if results:
            answers = ", ".join(f"{w} ({s:.2f}, {_score_label(s)})" for w, s in results)
            print(f"  {pos1} - {neg1} + {pos2}:  {answers}")



if __name__ == "__main__":
    main()