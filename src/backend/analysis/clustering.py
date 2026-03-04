import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering


def compute_clusters(docs, n_clusters=3):

    if len(docs) < 2:
        return None

    embeddings = np.array([doc["embedding"] for doc in docs])

    similarity_matrix = cosine_similarity(embeddings)
    distance_matrix = 1 - similarity_matrix

    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average"
    )

    labels = clustering.fit_predict(distance_matrix)

    return labels