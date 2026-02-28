"""NLP pipeline: sentiment analysis, topic modeling, and churn signal extraction."""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline as hf_pipeline

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Known churn signal keywords (lightweight rule layer on top of ML)
CHURN_SIGNAL_PATTERNS = {
    "pricing_concern": ["expensive", "cost", "price", "cheaper", "afford", "billing", "charged", "fee", "overpriced"],
    "competitor_mention": ["competitor", "alternative", "switch", "switching", "migrate", "other tool"],
    "product_frustration": ["crash", "bug", "broken", "slow", "unreliable", "frustrating", "useless", "terrible"],
    "support_dissatisfaction": ["support", "response time", "no response", "unresolved", "ignored", "wait"],
    "low_value_perception": ["not worth", "roi", "justify", "cancel", "not using", "adoption"],
}


class FeedbackIntelligence:
    """Analyzes customer feedback for sentiment, topics, and churn signals."""

    def __init__(self, embedding_model_name: str = None, n_topics: int = 8):
        nlp_cfg = settings["nlp"]
        self.embedding_model_name = embedding_model_name or nlp_cfg["embedding_model"]
        self.n_topics = n_topics

        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.embedder = SentenceTransformer(self.embedding_model_name)

        logger.info("Loading sentiment pipeline")
        self.sentiment_pipeline = hf_pipeline(
            "sentiment-analysis",
            model=nlp_cfg["sentiment_model"],
            truncation=True,
            max_length=512,
        )

        self.topic_model = None
        self.topic_labels = {}
        self.topic_centers = None

    def compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Encode text list into dense embeddings."""
        embeddings = self.embedder.encode(texts, show_progress_bar=True, batch_size=64)
        logger.info(f"Computed embeddings: {embeddings.shape}")
        return embeddings

    def analyze_sentiment(self, texts: list[str]) -> list[dict]:
        """Run sentiment classification on texts."""
        results = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            preds = self.sentiment_pipeline(batch)
            results.extend(preds)
        logger.info(f"Sentiment analysis complete for {len(texts)} texts")
        return results

    def fit_topics(self, embeddings: np.ndarray, texts: list[str]):
        """Fit lightweight topic model using KMeans on embeddings."""
        self.topic_model = MiniBatchKMeans(
            n_clusters=self.n_topics, random_state=42, batch_size=256
        )
        self.topic_model.fit(embeddings)
        self.topic_centers = self.topic_model.cluster_centers_

        # Auto-label topics by finding closest texts to each centroid
        labels = self.topic_model.predict(embeddings)
        for topic_id in range(self.n_topics):
            mask = labels == topic_id
            if not mask.any():
                self.topic_labels[topic_id] = f"Topic {topic_id}"
                continue
            topic_texts = [texts[i] for i in range(len(texts)) if mask[i]]
            # Use first 3 words of closest text as label proxy
            centroid = self.topic_centers[topic_id].reshape(1, -1)
            topic_embeds = embeddings[mask]
            sims = cosine_similarity(centroid, topic_embeds)[0]
            best_idx = sims.argmax()
            representative = topic_texts[best_idx][:80]
            self.topic_labels[topic_id] = representative

        logger.info(f"Fit {self.n_topics} topics via KMeans on embeddings")

    def predict_topics(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Assign topics and compute confidence."""
        labels = self.topic_model.predict(embeddings)
        # Confidence = cosine sim to assigned centroid
        confidences = np.array([
            cosine_similarity(
                embeddings[i].reshape(1, -1),
                self.topic_centers[labels[i]].reshape(1, -1)
            )[0][0]
            for i in range(len(embeddings))
        ])
        return labels, confidences

    def detect_churn_signals(self, text: str) -> list[str]:
        """Rule-based churn signal detection from text."""
        text_lower = text.lower()
        signals = []
        for signal, keywords in CHURN_SIGNAL_PATTERNS.items():
            if any(kw in text_lower for kw in keywords):
                signals.append(signal)
        return signals

    def analyze_all(self, feedback: pd.DataFrame) -> pd.DataFrame:
        """Full feedback intelligence pipeline."""
        texts = feedback["text"].fillna("").tolist()
        valid_mask = [len(t.strip()) >= 10 for t in texts]
        valid_texts = [t for t, m in zip(texts, valid_mask) if m]

        if not valid_texts:
            logger.warning("No valid feedback texts to analyze")
            return feedback.assign(
                sentiment="neutral", sentiment_score=0.0,
                topic_id=-1, topic_label="none", topic_confidence=0.0,
                churn_signals="",
            )

        # Embeddings
        embeddings = self.compute_embeddings(valid_texts)

        # Sentiment
        sentiments = self.analyze_sentiment(valid_texts)
        sent_labels = [s["label"].lower() for s in sentiments]
        sent_scores = [
            s["score"] if s["label"] == "POSITIVE" else -s["score"]
            for s in sentiments
        ]

        # Topics
        self.fit_topics(embeddings, valid_texts)
        topic_ids, topic_confs = self.predict_topics(embeddings)

        # Churn signals
        churn_sigs = [self.detect_churn_signals(t) for t in valid_texts]

        # Map back to full DataFrame
        result = feedback.copy()
        result["sentiment"] = "neutral"
        result["sentiment_score"] = 0.0
        result["topic_id"] = -1
        result["topic_label"] = "none"
        result["topic_confidence"] = 0.0
        result["churn_signals"] = ""

        valid_idx = [i for i, m in enumerate(valid_mask) if m]
        for j, idx in enumerate(valid_idx):
            result.at[idx, "sentiment"] = sent_labels[j]
            result.at[idx, "sentiment_score"] = sent_scores[j]
            result.at[idx, "topic_id"] = int(topic_ids[j])
            result.at[idx, "topic_label"] = self.topic_labels.get(int(topic_ids[j]), "unknown")
            result.at[idx, "topic_confidence"] = float(topic_confs[j])
            result.at[idx, "churn_signals"] = "|".join(churn_sigs[j])

        logger.info("Feedback intelligence pipeline complete")
        return result

    def get_customer_intelligence(self, analyzed_feedback: pd.DataFrame, customer_id: str) -> dict:
        """Aggregate feedback intelligence for a single customer."""
        cust_fb = analyzed_feedback[analyzed_feedback["customer_id"] == customer_id]

        if cust_fb.empty:
            return {
                "customer_id": customer_id,
                "dominant_topic": "no_feedback",
                "topic_confidence": 0.0,
                "sentiment": "neutral",
                "sentiment_score": 0.0,
                "evidence_snippets": [],
                "churn_signals": [],
            }

        # Dominant sentiment
        avg_sent = cust_fb["sentiment_score"].mean()
        if avg_sent > 0.2:
            dom_sent = "positive"
        elif avg_sent < -0.2:
            dom_sent = "negative"
        else:
            dom_sent = "neutral"

        # Most common topic
        if (cust_fb["topic_id"] >= 0).any():
            dom_topic_id = cust_fb.loc[cust_fb["topic_id"] >= 0, "topic_id"].mode().iloc[0]
            dom_topic = self.topic_labels.get(int(dom_topic_id), "unknown")
            topic_conf = cust_fb.loc[cust_fb["topic_id"] == dom_topic_id, "topic_confidence"].mean()
        else:
            dom_topic = "none"
            topic_conf = 0.0

        # Evidence: most negative feedback snippets
        negative_fb = cust_fb.nsmallest(3, "sentiment_score")
        evidence = negative_fb["text"].tolist()

        # Unique churn signals
        all_signals = set()
        for sig_str in cust_fb["churn_signals"]:
            if sig_str:
                all_signals.update(sig_str.split("|"))

        return {
            "customer_id": customer_id,
            "dominant_topic": dom_topic,
            "topic_confidence": float(topic_conf),
            "sentiment": dom_sent,
            "sentiment_score": float(avg_sent),
            "evidence_snippets": evidence,
            "churn_signals": list(all_signals),
        }
