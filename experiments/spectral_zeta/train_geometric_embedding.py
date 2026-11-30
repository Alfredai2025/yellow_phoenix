#!/usr/bin/env python3
"""
Train 384-dim -> 5-dim geometric projection end-to-end.
Hypothesis: bivector part of geometric product carries retrieval signal.
"""
import numpy as np
import os
import json

from cl5 import vector_to_mv, geometric_product


def load_embeddings():
    for name in ['paper_embeddings_100k.npy', 'paper_embeddings.npy', 'paper_embeddings_arxiv_1m.npy']:
        p = os.path.expanduser(f'~/yellow_phoenix/data/{name}')
        if os.path.exists(p):
            return np.load(p).astype(np.float32)
    raise FileNotFoundError("No embeddings")


def sample_triplets(embeddings, n_triplets=1000, k=5):
    n = len(embeddings)
    triplets = []
    emb_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)

    for _ in range(n_triplets):
        q_idx = np.random.randint(0, n)
        q = emb_norm[q_idx]
        sims = emb_norm @ q
        top_k = np.argsort(sims)[-k - 1:-1]
        pos_idx = np.random.choice(top_k)
        neg_idx = np.random.randint(0, n)
        while neg_idx == q_idx or neg_idx in top_k:
            neg_idx = np.random.randint(0, n)
        triplets.append((q_idx, pos_idx, neg_idx))

    return triplets


def project_and_geometric(q_emb, p_emb, W):
    q5 = W @ q_emb
    p5 = W @ p_emb
    q5 = q5 / (np.linalg.norm(q5) + 1e-8)
    p5 = p5 / (np.linalg.norm(p5) + 1e-8)
    q_mv = vector_to_mv(q5)
    p_mv = vector_to_mv(p5)
    rel = geometric_product(q_mv, p_mv)
    scalar = abs(rel[0])
    vector_norm = np.linalg.norm(rel[1:6])
    bivector_norm = np.linalg.norm(rel[6:16])
    return scalar, vector_norm, bivector_norm, rel


def geometric_score(q_emb, p_emb, W, grade_weights):
    s, v, b, _ = project_and_geometric(q_emb, p_emb, W)
    return grade_weights[0] * s + grade_weights[1] * v + grade_weights[2] * b


def train(embeddings, triplets, n_epochs=200, lr=0.01, margin=0.5):
    d = embeddings.shape[1]

    from sklearn.decomposition import PCA
    pca = PCA(n_components=5, svd_solver='randomized')
    pca.fit(embeddings[:5000])
    W = pca.components_.copy()

    grade_weights = np.array([1.0, 0.1, 0.1])
    best_loss = float('inf')
    history = []

    for epoch in range(n_epochs):
        total_loss = 0.0
        n_violations = 0

        for q_idx, pos_idx, neg_idx in triplets:
            q = embeddings[q_idx]
            pos = embeddings[pos_idx]
            neg = embeddings[neg_idx]

            score_pos = geometric_score(q, pos, W, grade_weights)
            score_neg = geometric_score(q, neg, W, grade_weights)
            loss = max(0.0, margin - score_pos + score_neg)
            total_loss += loss

            if score_pos <= score_neg + margin:
                n_violations += 1

            if loss == 0:
                continue

            eps = 0.001
            for i in range(5):
                W_perturbed = W.copy()
                W_perturbed[i] += eps * np.random.randn(d)

                sp = geometric_score(q, pos, W_perturbed, grade_weights)
                sn = geometric_score(q, neg, W_perturbed, grade_weights)
                loss_perturbed = max(0.0, margin - sp + sn)

                grad = (loss_perturbed - loss) / eps
                W[i] -= lr * grad * 0.1

            for j in range(3):
                gw_perturbed = grade_weights.copy()
                gw_perturbed[j] += eps

                sp = geometric_score(q, pos, W, gw_perturbed)
                sn = geometric_score(q, neg, W, gw_perturbed)
                loss_perturbed = max(0.0, margin - sp + sn)

                grad = (loss_perturbed - loss) / eps
                grade_weights[j] -= lr * grad

            grade_weights = np.maximum(grade_weights, 0.01)
            grade_weights = grade_weights / grade_weights[0]

        avg_loss = total_loss / len(triplets)
        history.append({
            'epoch': epoch,
            'loss': float(avg_loss),
            'violations': n_violations,
            'weights': grade_weights.tolist(),
        })

        if avg_loss < best_loss:
            best_loss = avg_loss

        if epoch % 20 == 0:
            print(f"Epoch {epoch}: loss={avg_loss:.4f}, violations={n_violations}/{len(triplets)}, "
                  f"weights=[{grade_weights[0]:.3f}, {grade_weights[1]:.3f}, {grade_weights[2]:.3f}]")

    return W, grade_weights, history


def evaluate(W, grade_weights, embeddings, n_test=200):
    n = len(embeddings)
    emb_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)

    geo_r1 = 0
    cos_r1 = 0

    for _ in range(n_test):
        q_idx = np.random.randint(0, n)
        q = emb_norm[q_idx]

        cos_sims = emb_norm @ q
        gt = np.argsort(cos_sims)[-2]

        geo_scores = []
        for i in range(n):
            if i == q_idx:
                continue
            score = geometric_score(q, emb_norm[i], W, grade_weights)
            geo_scores.append((score, i))
        geo_scores.sort(reverse=True)
        geo_best = geo_scores[0][1]

        if geo_best == gt:
            geo_r1 += 1

        cos_best = np.argsort(cos_sims)[-2]
        if cos_best == gt:
            cos_r1 += 1

    print(f"\nEvaluation on {n_test} queries:")
    print(f"  Geometric R@1: {geo_r1}/{n_test} = {geo_r1/n_test*100:.1f}%")
    print(f"  Cosine R@1:    {cos_r1}/{n_test} = {cos_r1/n_test*100:.1f}%")
    return geo_r1 / n_test


def main():
    print("Loading embeddings...")
    embeddings = load_embeddings()
    print(f"Shape: {embeddings.shape}")

    print("Sampling triplets...")
    triplets = sample_triplets(embeddings, n_triplets=500, k=5)
    print(f"Triplets: {len(triplets)}")

    print("\nTraining geometric embedding...")
    W, weights, history = train(embeddings, triplets, n_epochs=200, lr=0.01, margin=0.5)

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Learned grade weights: scalar={weights[0]:.3f}, vector={weights[1]:.3f}, bivector={weights[2]:.3f}")

    if weights[2] > 0.3:
        print("  -> BIVECTOR IS SIGNIFICANT. Geometric structure carries signal!")
    elif weights[1] > 0.3:
        print("  -> Vector part is significant. Direction matters.")
    else:
        print("  -> Scalar dominates. Geometric brain = cosine in disguise.")

    evaluate(W, weights, embeddings, n_test=200)

    out_dir = os.path.expanduser('~/yellow_phoenix/data/geometric_trained')
    os.makedirs(out_dir, exist_ok=True)
    np.save(f"{out_dir}/W_trained.npy", W)
    np.save(f"{out_dir}/grade_weights.npy", weights)
    with open(f"{out_dir}/history.json", 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == '__main__':
    main()
