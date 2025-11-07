# Valuebell Episode Views Predictor

Predict podcast episode view counts (days 1-60) from transcripts and metadata using a transformer-based model.

**Input**: Episode transcript + metadata (host, guest, format, etc.)
**Output**: 60-day view time-series

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Create .env file with your YouTube API key
echo "YOUTUBE_API_KEY=your_key" > .env
```

## Quick Start

```python
from src.data.transcript_processor import TranscriptEmbedder

# Initialize embedder with Hebrew-specific model (768-dimensional)
embedder = TranscriptEmbedder()  # Uses AlephBERT by default

# Embed transcript with semantic chunking
# Preserves speaker headers: [HH:MM:SS] speaker_N:
embeddings = embedder.embed_transcript(
    transcript_text,
    chunk_size=400,        # Target words per chunk
    overlap_segments=4     # Speaker segments to overlap
)
# embeddings.shape: (num_chunks, 768)

# Train model (coming soon)
# from src.models.transformer import ViewsPredictor
# model = ViewsPredictor()
# model.train(data)
```

## Data Format

### Input: Transcript Structure
Transcripts follow this format with speaker headers:
```
[00:00:00] speaker_0:
שלום מאזינות ומאזינים יקרים.

[00:00:04] speaker_1:
אהלן.

[00:00:05] speaker_0:
יענקי הוא יזם ומנכ"ל של חברת קורה...
```
See `data/raw/test-transcript.txt` for a full example (222 segments).

### Output: View Time-Series
Model predicts 60-day view counts in this format:
```json
{
  "episode_id": "example_episode_001",
  "days": [1, 2, 3, ..., 60],
  "views": [1142, 791, 704, ...]
}
```
See `data/raw/example_views_timeseries.json` for a complete example showing typical decay pattern (initial spike → long tail).

## Tech Stack

**Core**: PyTorch • sentence-transformers (AlephBERT) • pandas • numpy • scikit-learn

**Data**: YouTube Data API v3 • ElevenLabs transcripts

**Features**: Hebrew-specific embeddings • Semantic chunking • Conversational structure preservation

## Project Status

**Completed**:
- ✅ Hebrew transcript embedding pipeline (AlephBERT, 768-dim)
- ✅ Semantic chunking with speaker header preservation
- ✅ Comprehensive test suite

**In Progress**:
- ⏳ YouTube API data collector for view time-series
- ⏳ Model architecture design (pending prediction approach decision)

**Upcoming**:
- 📋 PyTorch dataset class
- 📋 Transformer model implementation
- 📋 Training pipeline

---
*Built for Valuebell podcast production*
