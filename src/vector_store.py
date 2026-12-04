import faiss
import numpy as np
import pickle
import os


class FAISSVectorStore:

    def __init__(self, dimension=384, store_path="vector_store"):

        self.dimension = dimension

        self.store_path = store_path

        os.makedirs(store_path, exist_ok=True)

        self.index = faiss.IndexFlatIP(dimension)

        self.metadata = []

    def add_embeddings(self, embeddings, metadata):

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings and metadata count mismatch")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        self.index.add(embeddings)

        self.metadata.extend(metadata)

    def save(self):

        index_path = os.path.join(
            self.store_path,
            "faiss.index"
        )

        metadata_path = os.path.join(
            self.store_path,
            "metadata.pkl"
        )

        faiss.write_index(self.index, index_path)

        with open(metadata_path, "wb") as file:

            pickle.dump(self.metadata, file)

        print("FAISS vector database saved successfully!")

    def load(self):

        index_path = os.path.join(
            self.store_path,
            "faiss.index"
        )

        metadata_path = os.path.join(
            self.store_path,
            "metadata.pkl"
        )

        if not os.path.exists(index_path):
            return False

        if not os.path.exists(metadata_path):
            return False

        self.index = faiss.read_index(index_path)

        with open(metadata_path, "rb") as file:

            self.metadata = pickle.load(file)

        return True

    def search(self, query_embedding, top_k=5):

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        query_embedding = query_embedding.reshape(1, -1)

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append({

                "score": float(score),

                "metadata": self.metadata[idx]

            })

        return results
