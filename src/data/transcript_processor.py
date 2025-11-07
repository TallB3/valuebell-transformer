"""
Transcript processing and embedding generation.
"""

import re
from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer


class TranscriptEmbedder:
    """
    Handles transcript text embedding using pre-trained models.

    This class converts raw transcript text into high-dimensional vector
    representations that capture semantic meaning.
    """

    def __init__(self, model_name: str = "imvladikon/sentence-transformers-alephbert"):
        """
        Initialize the transcript embedder.

        Args:
            model_name: Name of the sentence-transformers model to use.
                       Default is a Hebrew-specific model (AlephBERT) optimized for Hebrew text.
        """
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def parse_segments(self, transcript: str) -> List[Dict[str, str]]:
        """
        Parse transcript into structured segments by speaker turn.

        Parses transcript with format:
            [HH:MM:SS] speaker_N:
            <text content>
            <blank line>

        Args:
            transcript: Raw transcript text with speaker headers

        Returns:
            List of dicts with keys: 'timestamp', 'speaker', 'text'
        """
        segments = []
        # Pattern: [HH:MM:SS] speaker_N: followed by text
        pattern = r'\[(\d{2}:\d{2}:\d{2})\]\s+(speaker_\d+):\n(.*?)(?=\n\[|\Z)'

        matches = re.finditer(pattern, transcript, re.DOTALL)

        for match in matches:
            timestamp, speaker, text = match.groups()
            # Clean up text: remove extra whitespace but preserve line structure
            text = text.strip()
            if text:  # Only add non-empty segments
                segments.append({
                    'timestamp': timestamp,
                    'speaker': speaker,
                    'text': text
                })

        return segments

    def chunk_transcript(
        self,
        transcript: str,
        chunk_size: int = 400,
        overlap_segments: int = 4
    ) -> List[str]:
        """
        Split transcripts into semantic chunks preserving speaker headers.

        Uses semantic exchange chunking: groups consecutive speaker turns while
        preserving [timestamp] speaker_N: headers. This maintains conversational
        context better than word-based chunking.

        Args:
            transcript: The full transcript text
            chunk_size: Target number of words per chunk (~300-500 recommended)
            overlap_segments: Number of segments to overlap between chunks (typically 3-5)

        Returns:
            List of formatted transcript chunks with headers preserved
        """
        segments = self.parse_segments(transcript)

        if not segments:
            return [transcript]

        chunks = []
        i = 0

        while i < len(segments):
            # Collect segments for this chunk
            chunk_segments = []
            word_count = 0

            # Add segments until we reach target size
            while i < len(segments) and (word_count < chunk_size or len(chunk_segments) < 3):
                segment = segments[i]
                segment_words = len(segment['text'].split())
                word_count += segment_words

                chunk_segments.append(segment)
                i += 1

                # Stop if we've exceeded target size
                if word_count >= chunk_size and len(chunk_segments) >= 3:
                    break

            # Format chunk with headers preserved
            if chunk_segments:
                formatted_chunk = "\n\n".join(
                    f"[{seg['timestamp']}] {seg['speaker']}:\n{seg['text']}"
                    for seg in chunk_segments
                )
                chunks.append(formatted_chunk)

                # Move back for overlap: start next chunk with last N segments
                if overlap_segments > 0 and i < len(segments):
                    i = max(i - overlap_segments, 0)
                    # Prevent infinite loops if overlap is too large
                    if len(chunk_segments) <= overlap_segments:
                        i = len(chunk_segments) - min(overlap_segments, len(chunk_segments) - 1)

        return chunks if chunks else [transcript]

    def embed_transcript(self, text: str, chunk_size: int = 400, overlap_segments: int = 4) -> np.ndarray:
        """
        Embed transcript by chunking and encoding with transformer model.

        Args:
            text: Raw transcript text
            chunk_size: Target number of words per chunk
            overlap_segments: Number of segments to overlap between chunks

        Returns:
            Array of embeddings, shape (num_chunks, embedding_dim)
        """
        chunks = self.chunk_transcript(text, chunk_size, overlap_segments)
        embeddings = self.model.encode(chunks)
        return embeddings