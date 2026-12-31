#!/usr/bin/env python3
"""Settings that were tuned on one set of queries, scored on another one.

    python3 tune.py <tuning set> <evaluation set> <tuning answers> <evaluation answers> [--target 0.99,0.999] [--sample 100] [--clusters 20]

Both answer files come from the same settings on data sets with the same points and different queries, in a format that score.py reads. The chosen
setting is the fastest one that reaches the target on the tuning queries, or the one with the highest recall if none does. The program prints

  its recall on the evaluation queries,
  with --sample, how often the setting chosen on that many random tuning queries reaches the target on the evaluation queries, in 500 draws,
  with --clusters, its recall on the worst cluster. k-means groups the tuning queries by their directions, every evaluation query belongs to the
  nearest center, and a cluster counts if it has at least 10 queries of each kind.
"""
import argparse
from pathlib import Path

import numpy as np

from score import read_queries, scored


def pick(ms, recall, target):
    good = recall >= target - 1e-12
    return int(np.argmin(np.where(good, ms, np.inf))) if good.any() else int(np.argmax(recall))


def cluster(x, k, rounds=50):
    centers = x[np.random.default_rng(1).choice(len(x), k, replace=False)]
    for _ in range(rounds):
        label = np.argmax(x @ centers.T, 1)
        centers = np.stack([x[label == j].mean(0) if (label == j).any() else centers[j] for j in range(k)])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    return centers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tuning_set", type=Path)
    parser.add_argument("evaluation_set", type=Path)
    parser.add_argument("tuning_answers", type=Path)
    parser.add_argument("evaluation_answers", type=Path)
    parser.add_argument("--target", default="0.99,0.999")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--clusters", type=int)
    parser.add_argument("--k", type=int, default=50)
    a = parser.parse_args()
    tuning, evaluation = scored(a.tuning_set, a.tuning_answers, a.k), scored(a.evaluation_set, a.evaluation_answers, a.k)
    settings = [s for s in tuning if s in evaluation]
    ms, recall = (np.stack([tuning[s][i] for s in settings]) for i in (0, 1))
    result = np.stack([evaluation[s][1] for s in settings])
    rng = np.random.default_rng(86)
    for target in map(float, a.target.split(",")):
        best = pick(ms.mean(1), recall.mean(1), target)
        print(f"target {target}: setting {settings[best]}, recall {recall[best].mean():.4f} on the tuning queries and {result[best].mean():.4f} on the evaluation queries")
        if a.sample:
            draws = [rng.choice(ms.shape[1], a.sample, replace=False) for _ in range(500)]
            hits = [result[pick(ms[:, q].mean(1), recall[:, q].mean(1), target)].mean() >= target - 1e-12 for q in draws]
            print(f"  tuned on {a.sample} random queries: reaches the target in {np.mean(hits):.0%} of the draws")
        if a.clusters:
            x, y = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (read_queries(a.tuning_set), read_queries(a.evaluation_set)))
            centers = cluster(x, a.clusters)
            of_x, of_y = np.argmax(x @ centers.T, 1), np.argmax(y @ centers.T, 1)
            used = [j for j in range(a.clusters) if min((of_x == j).sum(), (of_y == j).sum()) >= 10]
            print(f"  worst of {len(used)} clusters: recall {min(result[best][of_y == j].mean() for j in used):.4f}" if used else "  no cluster has 10 queries of each kind")


if __name__ == "__main__":
    main()
