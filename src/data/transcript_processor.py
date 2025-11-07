"""
Transcript processing and embedding generation.
"""

from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer


class TranscriptEmbedder:
    """
    Handles transcript text embedding using pre-trained models.

    This class converts raw transcript text into high-dimensional vector
    representations that capture semantic meaning.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the transcript embedder.

        Args:
            model_name: Name of the sentence-transformers model to use.
                       Default is a lightweight, fast model suitable for starting out.
        """
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def embed_transcript(self, text, chunk_size: int = 500, overlap: int = 50) -> np.ndarray:
        chunks = self.chunk_transcript(text, chunk_size, overlap)
        embeddings = self.model.encode(chunks)
        return embeddings
    # TODO(human): Implement the embed_transcript method

    def chunk_transcript(
        self,
        transcript: str,
        chunk_size: int = 512,
        overlap: int = 50
    ) -> List[str]:
        """
        Split long transcripts into overlapping chunks for embedding.

        Long transcripts may exceed model token limits. This method splits them
        into manageable pieces with overlap to preserve context at boundaries.

        Args:
            transcript: The full transcript text
            chunk_size: Maximum words per chunk
            overlap: Number of overlapping words between chunks

        Returns:
            List of transcript chunks
        """
        words = transcript.split()
        chunks = []

        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)

            if i + chunk_size >= len(words):
                break

        return chunks if chunks else [transcript]
