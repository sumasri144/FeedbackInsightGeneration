# app/nlp_run_pipeline.py

import argparse

import mlflow
import pandas as pd
from nlp_engine import NLPEngine
from tqdm import tqdm

from config import (
    ANALYZED_DATA_PATH,
    CLEAN_DATA_PATH,
    PIPELINE_NEGATIVE_OVERSAMPLE,
    PIPELINE_SAMPLE_SIZE,
    SENTIMENT_MODEL,
)


def main():
    parser = argparse.ArgumentParser(description="Run sentiment + consistency scoring over the cleaned reviews.")
    parser.add_argument(
        "--full", action="store_true",
        help="Score every row in clean_reviews.csv instead of the small head()+negative-oversample "
             "subsample. Slower, but needed if a resume/report claims the full corpus was analyzed.",
    )
    args = parser.parse_args()

    engine = NLPEngine()
    df = pd.read_csv(CLEAN_DATA_PATH)

    if args.full:
        total_df = df.copy()
        mode = "full"
    else:
        sample_df = df.head(PIPELINE_SAMPLE_SIZE).copy()
        # Ratings skew ~77% positive in this dataset, so low ratings are oversampled here
        # to give the sentiment/consistency step a more balanced view of negative language.
        # Excludes rows already pulled into sample_df - otherwise any low-rated review in the
        # first PIPELINE_SAMPLE_SIZE rows would be scored and indexed twice under two IDs.
        negative_df = df[(df['Rating'] <= 2) & (~df.index.isin(sample_df.index))].head(PIPELINE_NEGATIVE_OVERSAMPLE).copy()
        total_df = pd.concat([sample_df, negative_df], ignore_index=True)
        mode = "sample"

    print(f"Starting analysis for {len(total_df)} rows in '{mode}' mode. "
          f"{'This covers the whole cleaned dataset.' if args.full else 'This will take a while (approx 10 minutes).'}")

    mlflow.set_experiment("reviewlens_sentiment_pipeline")
    with mlflow.start_run():
        mlflow.log_param("sentiment_model", SENTIMENT_MODEL)
        mlflow.log_param("mode", mode)
        mlflow.log_param("sample_size", PIPELINE_SAMPLE_SIZE)
        mlflow.log_param("negative_oversample", PIPELINE_NEGATIVE_OVERSAMPLE)
        mlflow.log_param("total_rows", len(total_df))

        # Sentiment Analysis
        print("Running sentiment analysis...")
        results = engine.get_sentiment_batch(tqdm(total_df['full_text'].tolist(), desc="Sentiment inference"))
        total_df['sentiment_label'] = [r['label'] for r in results]
        total_df['sentiment_score'] = [r['score'] for r in results]

        # Consistency Score Calculation
        print("Calculating consistency scores...")
        total_df['consistency_score'] = total_df.apply(engine.calculate_consistency, axis=1)

        anomalies = engine.find_anomalies(total_df)

        for label in ['positive', 'negative', 'neutral']:
            mlflow.log_metric(f"pct_{label}", float((total_df['sentiment_label'] == label).mean()))
        mlflow.log_metric("mean_consistency_score", float(total_df['consistency_score'].mean()))
        mlflow.log_metric("num_anomalies", len(anomalies))
        mlflow.log_metric("anomaly_rate", len(anomalies) / len(total_df))

        # Save
        total_df.to_csv(ANALYZED_DATA_PATH, index=False)
        mlflow.log_artifact(ANALYZED_DATA_PATH)
        print(f"Pipeline finished! Data saved to {ANALYZED_DATA_PATH}")


if __name__ == "__main__":
    main()
