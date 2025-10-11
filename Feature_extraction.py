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

    def diff_years_experience(year_cv, year_job):
        diff = year_job - year_cv
        return diff
    
    def diff_skills_matching_cossim(skills_x, skills_y):
        vector_x = embedding_model.embed_query(skills_x)
        vector_y = embedding_model.embed_query(skills_y)
        return SimilaritySearch.cossim(vector_x, vector_y)
    
    def known_languages(languages_x, languages_y):
        known = 0
        languages_x = [x.strip().lower() for x in languages_x.split(";")]
        languages_y = [y.strip().lower() for y in languages_y.split(";")]
        if len(languages_y) == 0:
            return 1
        for language in languages_x:
            if language in languages_y:
                known += 1
        return known/len(languages_y)