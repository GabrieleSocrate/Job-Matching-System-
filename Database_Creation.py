from Feature_extraction import FeatureExtraction
import pandas as pd

df = pd.read_csv("C:\\Users\\Predator\\Desktop\\Git_prova\\prodotto_cartesiano_english_v2.csv")

Cosine_Similarity = []
for i in range(len(df["cv_text_x"])):
    cv_text_x = df["cv_text_x"].loc[i]
    cv_text_y = df["cv_text_y"].loc[i]
    Cosine_Similarity.append(FeatureExtraction.similarity(cv_text_x, cv_text_y))

Model_dataframe = pd.DataFrame(Cosine_Similarity, columns = ["Cosine_Similarity"])
Model_dataframe.to_csv("C:\\Users\\Predator\\Desktop\\Git_prova\\cosine_similarity.csv", index=False)
