from langchain_community.embeddings import HuggingFaceEmbeddings
from similarity_search import SimilaritySearch
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from geopy.distance import geodesic

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
geolocator = Nominatim(user_agent = "distance computation", timeout = 10)
geocode = RateLimiter(geolocator.geocode, min_delay_seconds = 1)
class FeatureExtraction:
    def similarity(cv_text_x, cv_text_y):
        vector_x = embedding_model.embed_query(cv_text_x)
        vector_y = embedding_model.embed_query(cv_text_y)
        return SimilaritySearch.cossim(vector_x, vector_y)
    
    def distance_km(city_1, city_2):
        
        # Now we want the coordinates of both the cities
        location_1 = geocode(city_1)
        location_2 = geocode(city_2)

        # Let's compute the distance 
        distance = geodesic((location_1.latitude, location_1.longitude),
                            (location_2.latitude, location_2.longitude)).kilometers

        return distance

    def diff_years_experience(years_cv, years_job):
        scores = {
            0: 0,
            1: -10,
            3: -100,
            "3+": -1000
            }
        diff = years_job - years_cv
        if diff <= 0:
            diff = scores[0]
        if diff > 0 and diff <=1:
            diff = scores[1]
        if diff > 1 and diff <= 3:
            diff = scores[3]
        if diff > 3:
            diff = scores["3+"]
            
        return diff
