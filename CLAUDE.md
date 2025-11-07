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

## Data Files

### Example Files
1. **`data/raw/test-transcript.txt`** - Sample Hebrew podcast transcript
   - 222 speaker segments
   - Format: `[HH:MM:SS] speaker_N:` followed by Hebrew dialogue
   - Used for testing transcript processing pipeline

2. **`data/raw/example_views_timeseries.json`** - Sample target output format
   - Structure: `{"episode_id": "...", "days": [1, 2, ..., 60], "views": [1142, 791, ...]}`
   - Shows typical podcast view pattern: initial spike (1,142 views day 1) declining to long tail (~200-300 views by day 60)
   - This is the format the model will be trained to predict

## Technical Architecture

### Model Pipeline
1. **Transcript Embedding**: sentence-transformers (AlephBERT Hebrew-specific) → 768-dim vector
   - Uses semantic exchange chunking to preserve speaker headers and conversational structure
   - Chunks target ~400 words with 4-segment overlap for context continuity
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
- **Phase**: Data pipeline development
- **Status**: Transcript embedding complete, ready for data collection
- **Completed**:
  1. ✅ Transcript embedding implementation (Hebrew-specific AlephBERT)
  2. ✅ Semantic chunking that preserves speaker headers and conversational structure
  3. ✅ Comprehensive test suite for transcript processing
- **Next Steps**:
  1. Build YouTube API data collector for view time-series
  2. Resolve prediction architecture questions (cold start vs. warm start)
  3. Create dataset class for PyTorch
  4. Design transformer architecture
  5. Implement training loop

## Important Notes
- User is new to professional development (experienced with Colab/Gradio)
- Provide explanations for bash commands, git operations, and development workflows
- Balance between guidance and hands-on learning opportunities
- Keep data files out of git (large datasets, API credentials)

## Open Architecture Questions

The following design decisions need to be resolved before implementing the model architecture:

### 1. Prediction Approach
**Question**: What should the model predict?

**Options**:
- **Option A: Cold Start (Transcript-Only)**: Predict full 60-day sequence from transcript + metadata only
  - Use case: Pre-publish content strategy decisions
  - Training data: Only episodes ≥60 days old

- **Option B: Warm Start (Conditional)**: Predict remaining days given early performance
  - Use case: Refine predictions after seeing days 1-N
  - Training data: Can use partial sequences

- **Option C: Autoregressive**: Predict day N given days 1 to N-1
  - Use case: Daily rolling predictions
  - Training data: Each episode generates 60 examples

**Status**: TBD - depends on available data volume and primary business use case

### 2. Handling Episodes <60 Days Old
**Question**: How to handle episodes that haven't reached 60 days?

**Options**:
- Exclude from training (Option A requirement)
- Use as partial training examples (Options B/C)
- Pad with zeros/special tokens

**Status**: TBD - will be decided along with prediction approach

### 3. Temporal Features
**Question**: Should early-day performance be an input feature?

**Depends on**: Prediction approach chosen above

**Status**: TBD
