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

# Embed transcript
embedder = TranscriptEmbedder()
embedding = embedder.embed_transcript("Your transcript...")

# Train model (coming soon)
# from src.models.transformer import ViewsPredictor
# model = ViewsPredictor()
# model.train(data)
```

## Tech Stack

PyTorch • sentence-transformers • pandas • YouTube API v3

---
*Built for Valuebell podcast production*
