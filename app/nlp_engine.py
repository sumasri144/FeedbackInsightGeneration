import pandas as pd
from transformers import pipeline

from config import SENTIMENT_MODEL

class NLPEngine:
    def __init__(self):
        # Pre-trained model for sentiment analysis (Transformer)
        print("Model loading...")
        # We use a more advanced RoBERTa model for better context understanding instead of a simple DistilBERT.
        self.sentiment_analyzer = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)

    def load_data(self, file_path):
        """Loads the cleaned dataset."""
        df = pd.read_csv(file_path)
        return df

    def get_sentiment_batch(self, texts):
        """It retrieves the text list and returns the sentiment results."""
        # Batch processing for performance
        cleaned_texts = [str(t)[:512] for t in texts] # 512 character limit for Transformer
        results = self.sentiment_analyzer(cleaned_texts)
        # Standardize labels to lowercase to avoid case-sensitivity issues
        for res in results:
            res['label'] = res['label'].lower()
        return results
        # label : positive, negative, neutral
        # score : How model is confident about the prediction (0 to 1)

    @staticmethod
    def find_anomalies(df):
        """It finds the inconsistencies between Rating and Sentiment."""
        # Detect reviews with high rating but negative sentiment
        high_rating_neg_sent = df[(df['Rating'] >= 4) & (df['sentiment_label'] == 'negative')]
        # Detect reviews with low rating but positive sentiment
        low_rating_pos_sent = df[(df['Rating'] <= 2) & (df['sentiment_label'] == 'positive')]
        return pd.concat([high_rating_neg_sent, low_rating_pos_sent])
    

    # Helper function for pandas apply (Consistency Score Calculation)
    @staticmethod # means this method does not depend on the instance of the class, it can be called without creating an object of the class. It just takes a row as input and calculates the consistency score based on the rating and sentiment.
    def calculate_consistency(row):
        """Calculates how much the Rating and Sentiment match."""
        rating = row['Rating']
        label = str(row['sentiment_label']).lower()
        score = row['sentiment_score']
        is_intense = row['is_intense']

        consistency = 0.5 # True neutral: Rating 3, or a sentiment/rating combo with no directional signal.
        # Scenario 1: Consistent Positive (Rating 4-5 and Positive) OR Consistent Negative (Rating 1-2 and Negative)
        if (rating >= 4 and label == 'positive') or (rating <= 2 and label == 'negative'):
            consistency = score
        # Scenario 2: Total Conflict (Rating 5 but Negative / Rating 1 but Positive)
        elif (rating == 5 and label == 'negative') or (rating == 1 and label == 'positive'):
            consistency = 1 - score # Consistency is very low
            # Special Case: an intense (high-exclamation) total conflict is a stronger
            # signal of a genuinely suspicious review, so push the score even lower.
            if is_intense:
                consistency = max(0.0, consistency - 0.15)
        # Scenario 3: Moderate Conflict (Rating 4 but Negative / Rating 2 but Positive). Not as
        # extreme as Scenario 2, but still a real mismatch worth surfacing - previously this fell
        # through to the flat 0.5 neutral score, which made it invisible next to genuinely neutral
        # reviews in the dashboard's "lowest consistency" anomaly list even though find_anomalies()
        # already counted it as an anomaly. Scaled below 0.5 (but kept above the total-conflict
        # range) so higher-confidence mismatches sink further, without matching the severity of a
        # full 5-star-negative / 1-star-positive conflict.
        elif (rating == 4 and label == 'negative') or (rating == 2 and label == 'positive'):
            consistency = max(0.0, 0.5 - (score * 0.3))
        return consistency

if __name__ == "__main__":
    engine = NLPEngine()
    df = engine.load_data('data/clean_reviews.csv')
    results = engine.get_sentiment_batch(df['full_text'].tolist())
    df['sentiment_label'] = [r['label'] for r in results]
    df['sentiment_score'] = [r['score'] for r in results]
    
    anomalies = engine.find_anomalies(df)
    print("Anomalies found:")
    print(anomalies[['Rating', 'sentiment_label', 'full_text']].head())