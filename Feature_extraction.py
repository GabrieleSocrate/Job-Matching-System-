from langchain_community.embeddings import HuggingFaceEmbeddings
from similarity_search import SimilaritySearch

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
class FeatureExtraction:
    def similarity(cv_text_x, cv_text_y):
        vector_x = embedding_model.embed_query(cv_text_x)
        vector_y = embedding_model.embed_query(cv_text_y)
        return SimilaritySearch.cossim(vector_x, vector_y)
    

