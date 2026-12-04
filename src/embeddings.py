from sentence_transformers import SentenceTransformer

class EmbeddingsModel:
    def __init__(self):
        print("Sentence Transformer Loading ...")
        self.model = SentenceTransformer('all-mimLM-L6-v2')

    def generate_embeddings(self, texts):
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return embeddings

    def genereta_query_embeddings(self, query):
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

