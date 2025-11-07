# How View Time-Series Data Connects to the Neural Network

## Data Flow: From Transcript → Neural Network → View Predictions

```
TRAINING EXAMPLE
═══════════════════════════════════════════════════════════════════

INPUT SIDE (what we feed to the model):
┌─────────────────────────────────────────────────────────────┐
│ TRANSCRIPT: "אורח 1: שלום... [Hebrew text]... (223 segments)"   │
└─────────────────────────────────────────────────────────────┘
              ↓ [Embedded via AlephBERT + chunking]
┌─────────────────────────────────────────────────────────────┐
│ TRANSCRIPT VECTOR: [768-dim embedding × 3 chunks]           │
│ Shape: (3, 768)  ← Each chunk is 768-dimensional             │
└─────────────────────────────────────────────────────────────┘

METADATA (secondary features):
┌─────────────────────────────────────────────────────────────┐
│ Show ID: "podcast_5"                                        │
│ Format: "video"                                             │
│ Publish day: "Wednesday"                                    │
│ Subscribers: 15000                                          │
│ Recording type: "in-studio"                                 │
└─────────────────────────────────────────────────────────────┘
              ↓ [Encoded & Normalized]
┌─────────────────────────────────────────────────────────────┐
│ METADATA VECTOR: [32-dim encoded features]                  │
│ Shape: (32,)                                                 │
└─────────────────────────────────────────────────────────────┘

              ↓ [CONCATENATED]
┌─────────────────────────────────────────────────────────────┐
│ COMBINED INPUT: Transcript + Metadata                       │
│ Flattened shape: (3*768 + 32,) = (2336,)                   │
└─────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════

NEURAL NETWORK PROCESSING:
              ↓
    ┌─────────────────────┐
    │ Transformer Encoder │  ← Self-attention learns
    │ (4 attention heads) │     which parts of transcript
    │                     │     matter for views
    └─────────────────────┘
              ↓
    ┌─────────────────────┐
    │ Regression Head     │  ← Fully connected layers
    │ (Linear layers)     │     that output predictions
    └─────────────────────┘
              ↓

OUTPUT SIDE (what the model predicts):
┌─────────────────────────────────────────────────────────────┐
│ PREDICTED VIEWS (60-day sequence):                          │
│ [1050, 780, 710, 680, ..., 240, 220]                       │
│ Shape: (60,)  ← One prediction per day                      │
└─────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════

LOSS CALCULATION (Training):
┌─────────────────────────────────────────────────────────────┐
│ ACTUAL VIEWS (from your example_views_timeseries.json):    │
│ [1142, 791, 704, 809, ..., 216, 235]                       │
│ Shape: (60,)                                                 │
└─────────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────┐
    │ Loss Function (e.g., MSE):              │
    │ Compare predicted vs actual             │
    │ Calculate error, backpropagate          │
    └─────────────────────────────────────────┘
```

---

## In Code Terms:

Here's what this looks like in PyTorch pseudocode:

```python
# Forward pass (simplified)
transcript_embedding = embed_transcript(transcript_text)  # Shape: (3, 768)
metadata_vector = encode_metadata(metadata)               # Shape: (32,)

# Concatenate and flatten
combined = torch.cat([transcript_embedding.flatten(), metadata_vector])  # Shape: (2336,)

# Through transformer
hidden = transformer_encoder(combined)  # Learn patterns

# Output predictions
predicted_views = regression_head(hidden)  # Shape: (60,)

# Calculate loss
actual_views = torch.tensor([1142, 791, 704, ...])  # From JSON file
loss = mse_loss(predicted_views, actual_views)

# Backprop and update weights
loss.backward()
optimizer.step()
```

---

## The Key Connection:

**The 60-day view sequence is your TARGET (Y)**, not an input:

| Component | Input or Output? | Size | Purpose |
|-----------|------------------|------|---------|
| Transcript text | **INPUT** | Variable length | What the model learns from |
| Metadata | **INPUT** | 32 dims | Context about the episode |
| 60-day views | **OUTPUT (TARGET)** | 60 dims | What we're trying to predict |

Your `example_views_timeseries.json` file is **not fed into the model as input**. Instead:
1. The model predicts 60 values
2. We compare those 60 predictions against the actual 60 values from your JSON
3. The difference is the **loss** — this tells the model how wrong it was
4. The model learns to reduce this loss

---

## Key Insights

### Supervised Learning Setup
This is a **supervised learning** setup: we have "ground truth" examples (actual views from past episodes) to teach the model. During training, the model sees transcripts and learns "this type of content → this view pattern." Once trained, you'd give it a *new* transcript (no views data yet) and it predicts what views it will get. This distinction between training (with targets) and inference (predicting new cases) is crucial.

### Data Flow in Practice
- **Training time**: Transcript + metadata (inputs) → Model → Predicted views (output) → Compare with actual views → Calculate loss → Update model weights
- **Inference/prediction time**: New transcript + metadata (inputs) → Model → Predicted views (output) ← This is what you actually use for decision-making

### Why This Architecture?
The transformer encoder with self-attention is particularly good at this because:
1. It can learn which parts of the transcript matter most (e.g., guest names, topic relevance)
2. It can weight different metadata features appropriately
3. The regression head then converts this learned representation into a time-series prediction
