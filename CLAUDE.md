# Valuebell Episode Views Predictor - Project Context

## Project Overview
This project builds a transformer-based deep learning model to predict podcast episode view time-series (days 1-60) based on episode transcripts and metadata.

## Business Context
- **Company**: Valuebell - Israeli podcast production company
- **Use Case**: Predict how many views an episode will get in its first 60 days based on its content (transcript) and metadata
- **Goal**: Help understand what content drives viewership and potentially optimize content strategy

## Data Structure

### Inputs
1. **Transcript Text** (Primary feature):
   - Raw text from ElevenLabs transcription
   - Will be embedded using sentence-transformers into high-dimensional vectors
   - May need chunking for long episodes

2. **Metadata** (Secondary features):
   - Show/podcast identifier
   - Host identity
   - Guest identity
   - Format: video vs audio
   - Publish date/day of week
   - Show subscriber count at publish time
   - Recording type (in-studio/online/location)

### Output
- **View Sequence**: Array of length 60 representing daily view counts from day 1 to day 60
- This is a time-series regression problem

## Technical Architecture

### Model Pipeline
1. **Transcript Embedding**: sentence-transformers → 384-dim vector (or higher with larger models)
2. **Metadata Encoding**: Categorical encoding + normalization
3. **Feature Fusion**: Concatenate transcript embeddings with encoded metadata
4. **Transformer Encoder**: Multi-head self-attention to extract temporal/contextual features
5. **Prediction Head**: Regression layer(s) to output 60-day view sequence

### Technology Stack
- **Framework**: PyTorch
- **Embeddings**: sentence-transformers (HuggingFace)
- **Data**: pandas, numpy
- **Data Collection**: YouTube Data API v3
- **Environment**: Linux (WSL2 on Windows 11), VS Code

## Development Practices
- **TDD**: Use test-driven development - write tests before implementation
- **Learning Mode**: This is a learning project - user (Orr) will implement some code portions with guidance
- **Notebooks**: Use Jupyter notebooks for experimentation and visualization
- **Git**: Track all changes, meaningful commits

## Project Structure
```
transformer/
├── data/
│   ├── raw/           # Raw transcripts, view data (gitignored)
│   └── processed/     # Processed datasets, embeddings (gitignored)
├── notebooks/         # Jupyter notebooks for exploration
├── src/
│   ├── data/          # Data processing and loading
│   ├── models/        # Model architectures
│   └── utils/         # Helper functions
├── models/
│   └── checkpoints/   # Saved model weights (gitignored)
├── config/            # Configuration files
├── tests/             # Unit tests
├── requirements.txt
└── README.md
```

## Current Development Stage
- **Phase**: Initial project setup
- **Status**: Creating data pipeline and transcript embedding utilities
- **Next Steps**:
  1. Complete transcript embedding implementation
  2. Build YouTube API data collector
  3. Create dataset class for PyTorch
  4. Design transformer architecture
  5. Implement training loop

## Important Notes
- User is new to professional development (experienced with Colab/Gradio)
- Provide explanations for bash commands, git operations, and development workflows
- Balance between guidance and hands-on learning opportunities
- Keep data files out of git (large datasets, API credentials)
