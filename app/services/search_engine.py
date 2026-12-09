import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class DrugSearchEngine:
    def __init__(self, csv_path: str = "data/drug_catalog.csv"):
        self.csv_path = csv_path
        self.df = pd.DataFrame()
        self.vectorizer = None
        self.tfidf_matrix = None
        self._initialize_model()

    def _initialize_model(self):
        """Loads the drug catalog and fits the TF-IDF vectorizer on startup."""
        if os.path.exists(self.csv_path):
            self.df = pd.read_csv(self.csv_path)
            # Replace missing text fields with empty strings to prevent errors
            self.df = self.df.fillna("")
            
            # Create a combined search corpus from relevant columns 
            # (adjust column names if your CSV uses slightly different headers)
            name_col = "brand_name" if "brand_name" in self.df.columns else self.df.columns[0]
            generic_col = "generic_name" if "generic_name" in self.df.columns else name_col
            
            self.df["search_corpus"] = self.df[name_col].astype(str) + " " + self.df[generic_col].astype(str)
            
            # Initialize and fit the TF-IDF Vectorizer
            self.vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
            self.tfidf_matrix = self.vectorizer.fit_transform(self.df["search_corpus"])

    def search_drugs(self, query: str, top_n: int = 5):
        """Searches the drug catalog using cosine similarity on TF-IDF vectors."""
        if self.df.empty or not query.strip():
            return []

        # Transform the user's search query into a vector
        query_vector = self.vectorizer.transform([query])
        
        # Calculate similarity scores against all drugs in the catalog
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get indices of the highest scoring matches
        top_indices = similarity_scores.argsort()[::-1][:top_n]
        
        results = []
        for idx in top_indices:
            score = float(similarity_scores[idx])
            # Only include results with a meaningful relevance score
            if score > 0.0:
                drug_record = self.df.iloc[idx].to_dict()
                drug_record["relevance_score"] = round(score, 4)
                results.append(drug_record)
                
        return results