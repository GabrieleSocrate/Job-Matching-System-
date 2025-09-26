from Feature_extraction import FeatureExtraction
import pandas as pd

df = pd.read_csv("Dataset_Job_Matching.csv")

Cosine_Similarity = []
for i in range(len(df["cv_text_x"])):
    cv_text_x = df["cv_text_x"].loc[i]
    cv_text_y = df["cv_text_y"].loc[i]
    Cosine_Similarity.append(FeatureExtraction.similarity(cv_text_x, cv_text_y))


Distance_Km = []
for i in range(len(df["location_city_x"])):
    city_1 = df["location_city_x"].loc[i]
    city_2 = df["location_city_y"].loc[i]
    Distance_Km.append(FeatureExtraction.distance_km(city_1, city_2))

Model_database = pd.DataFrame({
    "Cosine Similarity": Cosine_Similarity,
    "Distance Km": Distance_Km
})
Model_database.to_csv("C:/Users/gabri/OneDrive/Desktop/Job_Matching_System_Project/Model_database.csv", index=False)


