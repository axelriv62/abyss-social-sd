import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering


def compute_clusters(docs, n_clusters=3):
    if len(docs) < 2:
        return None

    valid_docs = [doc for doc in docs if isinstance(doc.get("embedding"), list) and len(doc["embedding"]) > 0]

    if len(valid_docs) < 2:
        return None

    sizes = [len(doc["embedding"]) for doc in valid_docs]
    expected_size = max(set(sizes), key=sizes.count)
    valid_docs = [doc for doc in valid_docs if len(doc["embedding"]) == expected_size]

    if len(valid_docs) < 2:
        return None

    embeddings = np.array([doc["embedding"] for doc in valid_docs], dtype=np.float32)

    similarity_matrix = cosine_similarity(embeddings)
    distance_matrix = 1 - similarity_matrix

    n = min(n_clusters, len(valid_docs))

    clustering = AgglomerativeClustering(
        n_clusters=n,
        metric="precomputed",
        linkage="average"
    )

    labels = clustering.fit_predict(distance_matrix)
    return labels
