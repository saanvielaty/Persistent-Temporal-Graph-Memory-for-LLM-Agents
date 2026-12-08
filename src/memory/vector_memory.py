"""FAISS-backed temporal vector memory for GDELT events (the vector baseline).

This is the class from TemporalVectorBaseline.ipynb, moved into a module and
extended with save/load so the agent can use it without re-embedding.
"""
import json
import os
from typing import Optional

import faiss
import numpy as np
import pandas as pd

MODEL_NAME = "all-MiniLM-L6-v2"


def generate_embedding_text(row: pd.Series) -> str:
    """Same text template as the notebook, so embeddings are identical."""
    date = row.get("Day", "Unknown Date")
    country1 = row.get("Actor1CountryCode", "UNK")
    country2 = row.get("Actor2CountryCode", "UNK")
    actor = row.get("Actor1Name", "Unspecified Actor")
    target = row.get("Actor2Name", "Unspecified Target")
    root_action = row.get("EventRootDescription", "Unspecified Root Action")
    event_description = row.get("EventDescription", "Unspecified Event Description")

    return (
        f"Date: {date}. "
        f"ActorCountryCode: {country1}. "
        f"Actor: {actor}. "
        f"TargetCountryCode: {country2}. "
        f"Target: {target}. "
        f"Root Action: {root_action}. "
        f"Specific Action: {event_description}."
    )


class TemporalGDELTVectorMemory:
    def __init__(self, model=None, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = model
        self.index = None
        self.metadata = pd.DataFrame()

    # ---- embedding model (lazy so loading a snapshot is cheap) ----
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts, batch_size=64):
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

    # ---- ingestion ----
    def add_batch(self, df_batch: pd.DataFrame, text_column: str = "EmbeddingText"):
        """Encode and append a temporal batch of events to the FAISS index."""
        if df_batch.empty:
            return

        embeddings = self._encode(df_batch[text_column].tolist())

        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])

        self.index.add(embeddings)
        self.metadata = pd.concat([self.metadata, df_batch], ignore_index=True)
        print(f"Added {len(df_batch)} events. Total vectors in memory: {self.index.ntotal}")

    # ---- retrieval ----
    def retrieve(self, query: str, top_k: Optional[int] = 5) -> pd.DataFrame:
        """Top-k semantic matches. top_k=None ranks every stored event."""
        if self.index is None or self.index.ntotal == 0:
            return pd.DataFrame()

        k = self.index.ntotal if top_k is None else min(top_k, self.index.ntotal)
        scores, indices = self.index.search(self._encode([query]), k)

        keep = indices[0] >= 0
        results = self.metadata.iloc[indices[0][keep]].copy()
        results["faiss_similarity_score"] = scores[0][keep]
        return results

    # ---- persistence ----
    def save(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        self.metadata.to_pickle(os.path.join(directory, "metadata.pkl"))
        with open(os.path.join(directory, "config.json"), "w") as f:
            json.dump({"model_name": self.model_name}, f)
        return directory

    @classmethod
    def load(cls, directory: str, model=None):
        with open(os.path.join(directory, "config.json")) as f:
            config = json.load(f)

        memory = cls(model=model, model_name=config["model_name"])
        memory.index = faiss.read_index(os.path.join(directory, "index.faiss"))
        memory.metadata = pd.read_pickle(os.path.join(directory, "metadata.pkl"))
        return memory