class PaperRetriever:

    def __init__(self, embedding_model, vector_store):

        self.embedding_model = embedding_model

        self.vector_store = vector_store

    def search(self, query, top_k=5):

        # Generate query embedding
        query_embedding = (
            self.embedding_model.generate_query_embedding(query)
        )

        # Search FAISS
        results = self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

        return results
