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

diff_experience = []
for i in range(len(df["years_experience_x"])):
    years_cv = df["years_experience_x"].loc[i]
    years_job = df["years_experience_y"].loc[i]
    diff_experience.append(FeatureExtraction.diff_years_experience(years_cv, years_job))

diff_skills = []
for i in range(len(df["skills_x"])):
    skills_x = df["skills_x"].loc[i]
    skills_y = df["skills_y"].loc[i]
    diff_skills.append(FeatureExtraction.diff_skills_matching_cossim(skills_x,skills_y))

known_languages = []
for i in range(len(df["languages_x"])):
    languages_x = df["languages_x"].loc[i]
    languages_y = df["languages_y"].loc[i]
    known_languages.append(FeatureExtraction.known_languages(languages_x, languages_y))


Model_database = pd.DataFrame({
    "Cosine Similarity": Cosine_Similarity,
    "Distance Km": Distance_Km,
    "Diff Experience": diff_experience,
    "Diff Skills": diff_skills,
    "Known Languages": known_languages
})

Model_database.to_csv("C:/Users/Predator/Desktop/Job_Matching_System_Project/Model_database.csv", index=False)