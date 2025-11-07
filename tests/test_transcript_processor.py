"""
Tests for transcript processing and embedding generation.
"""

import pytest
from src.data.transcript_processor import TranscriptEmbedder


class TestParseSegments:
    """Test the parse_segments method"""

    def test_parse_simple_transcript(self):
        """Test parsing a simple two-speaker transcript"""
        transcript = """[00:00:00] speaker_0:
Hello, this is the first speaker.

[00:00:05] speaker_1:
And this is the second speaker.
"""
        embedder = TranscriptEmbedder()
        segments = embedder.parse_segments(transcript)

        assert len(segments) == 2
        assert segments[0]['timestamp'] == '00:00:00'
        assert segments[0]['speaker'] == 'speaker_0'
        assert 'first speaker' in segments[0]['text']

        assert segments[1]['timestamp'] == '00:00:05'
        assert segments[1]['speaker'] == 'speaker_1'
        assert 'second speaker' in segments[1]['text']

    def test_parse_multiline_segment(self):
        """Test parsing segments with multiple lines of text"""
        transcript = """[00:00:00] speaker_0:
This is the first line.
This is the second line.
This is the third line.

[00:00:10] speaker_1:
Another speaker.
"""
        embedder = TranscriptEmbedder()
        segments = embedder.parse_segments(transcript)

        assert len(segments) == 2
        # Check that multiline text is preserved
        assert 'first line' in segments[0]['text']
        assert 'second line' in segments[0]['text']
        assert 'third line' in segments[0]['text']

    def test_parse_empty_transcript(self):
        """Test parsing an empty transcript"""
        embedder = TranscriptEmbedder()
        segments = embedder.parse_segments("")

        assert len(segments) == 0

    def test_parse_preserves_speaker_id(self):
        """Test that speaker IDs with various numbers are preserved"""
        transcript = """[00:00:00] speaker_0:
First speaker.

[00:00:05] speaker_1:
Second speaker.

[00:00:10] speaker_2:
Third speaker.
"""
        embedder = TranscriptEmbedder()
        segments = embedder.parse_segments(transcript)

        assert len(segments) == 3
        assert segments[0]['speaker'] == 'speaker_0'
        assert segments[1]['speaker'] == 'speaker_1'
        assert segments[2]['speaker'] == 'speaker_2'


class TestChunkTranscript:
    """Test the chunk_transcript method"""

    def test_chunk_preserves_headers(self):
        """Test that chunk_transcript preserves speaker headers"""
        transcript = """[00:00:00] speaker_0:
This is a segment about one topic that is fairly long with multiple words.

[00:00:05] speaker_1:
This is a response about the same topic with more details here.

[00:00:10] speaker_0:
And a follow-up comment to continue the conversation about the topic.
"""
        embedder = TranscriptEmbedder()
        chunks = embedder.chunk_transcript(transcript, chunk_size=100, overlap_segments=1)

        # Verify chunks contain headers
        assert len(chunks) > 0
        for chunk in chunks:
            # Each chunk should contain at least one formatted header
            assert '[' in chunk and ']' in chunk
            assert 'speaker_' in chunk

    def test_chunk_no_cutting_through_headers(self):
        """Test that chunks don't cut headers apart"""
        transcript = """[00:00:00] speaker_0:
First speaker segment with some content.

[00:00:05] speaker_1:
Second speaker segment with more content.

[00:00:10] speaker_0:
Third speaker segment continuing the dialogue.

[00:00:15] speaker_1:
Final speaker segment to wrap up.
"""
        embedder = TranscriptEmbedder()
        chunks = embedder.chunk_transcript(transcript, chunk_size=100, overlap_segments=1)

        # Check that no chunk has broken header format
        for chunk in chunks:
            lines = chunk.split('\n')
            for i, line in enumerate(lines):
                # If line starts with timestamp, next line should be part of text
                if line.startswith('[') and ']' in line and 'speaker_' in line:
                    # Timestamp line should be complete
                    assert line.count('[') == 1
                    assert line.count(']') == 1

    def test_chunk_single_long_segment(self):
        """Test chunking when there's a very long segment"""
        long_text = " ".join(["word"] * 500)  # 500-word segment
        transcript = f"""[00:00:00] speaker_0:
{long_text}

[00:05:00] speaker_1:
Short response.
"""
        embedder = TranscriptEmbedder()
        chunks = embedder.chunk_transcript(transcript, chunk_size=100, overlap_segments=1)

        # Should still create chunks without breaking headers
        assert len(chunks) > 0
        for chunk in chunks:
            assert '[00:' in chunk

    def test_chunk_with_overlap(self):
        """Test that overlap creates overlapping segments"""
        transcript = """[00:00:00] speaker_0:
Segment one content here.

[00:00:05] speaker_1:
Segment two content here.

[00:00:10] speaker_0:
Segment three content here.

[00:00:15] speaker_1:
Segment four content here.

[00:00:20] speaker_0:
Segment five content here.
"""
        embedder = TranscriptEmbedder()
        chunks = embedder.chunk_transcript(transcript, chunk_size=50, overlap_segments=2)

        # With overlap, we should see some segments repeated across chunks
        # This is harder to test directly, but we can verify chunks were created
        assert len(chunks) >= 2

    def test_chunk_empty_transcript(self):
        """Test chunking an empty transcript"""
        embedder = TranscriptEmbedder()
        chunks = embedder.chunk_transcript("", chunk_size=100, overlap_segments=1)

        assert len(chunks) == 1
        assert chunks[0] == ""

    def test_chunk_returns_formatted_text(self):
        """Test that returned chunks have proper formatting"""
        transcript = """[00:00:00] speaker_0:
First message.

[00:00:05] speaker_1:
Second message.
"""
        embedder = TranscriptEmbedder()
        chunks = embedder.chunk_transcript(transcript, chunk_size=100, overlap_segments=1)

        # Chunks should be formatted as "[timestamp] speaker: text"
        for chunk in chunks:
            assert '[00:' in chunk  # Has timestamp
            assert 'speaker_' in chunk  # Has speaker ID
            assert ':' in chunk  # Has colon separator


class TestTranscriptEmbedder:
    """Test the TranscriptEmbedder class"""

    def test_embedder_initialization(self):
        """Test embedder initializes with default Hebrew model"""
        embedder = TranscriptEmbedder()

        assert embedder.model is not None
        assert embedder.embedding_dim > 0

    def test_embedder_custom_model(self):
        """Test embedder can be initialized with custom model"""
        # Using a small English model for testing (faster)
        embedder = TranscriptEmbedder(model_name="all-MiniLM-L6-v2")

        assert embedder.model is not None
        assert embedder.embedding_dim == 384  # MiniLM outputs 384-dim

    def test_embed_transcript_returns_numpy_array(self):
        """Test that embed_transcript returns a numpy array"""
        import numpy as np

        transcript = """[00:00:00] speaker_0:
This is a test segment with enough words to form an embedding.

[00:00:05] speaker_1:
Another segment here.
"""
        # Use English model for speed in tests
        embedder = TranscriptEmbedder(model_name="all-MiniLM-L6-v2")
        embeddings = embedder.embed_transcript(transcript, chunk_size=100, overlap_segments=1)

        assert isinstance(embeddings, np.ndarray)
        assert len(embeddings.shape) == 2
        assert embeddings.shape[0] > 0  # At least one chunk
        assert embeddings.shape[1] == 384  # MiniLM dimension


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
