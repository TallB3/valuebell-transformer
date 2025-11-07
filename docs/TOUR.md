# 🎯 Project Tour: Valuebell Episode Views Predictor

Welcome to your project! This tour will walk you through everything we've built so far. Take your time with each section - this is your learning journey.

---

## 📍 Step 1: The Big Picture

### What Problem Are We Solving?

You produce podcasts at Valuebell. Each episode gets views over time. **Can we predict how many views an episode will get based on its transcript?**

This isn't just curiosity - understanding what content drives views helps:
- Optimize episode topics
- Better understand your audience
- Plan content strategy with data

### The Architecture (High Level)

```
📝 Episode Transcript          🏷️ Metadata
  "Today we discuss..."         (host, guest, format, etc.)
         ↓                              ↓
         └──────────┬───────────────────┘
                    ↓
            🧠 AI Model (Transformer)
                    ↓
            📊 Prediction
         [100, 95, 92, 88, ...] (60 days of views)
```

**Key Insight**: We're treating transcripts as the "DNA" of an episode. By embedding them into high-dimensional vectors, we capture the semantic meaning - the topics, tone, and style that might drive viewership.

### Why This Tech Stack?

- **PyTorch**: Industry standard for deep learning research
- **Transformers**: State-of-the-art for understanding sequences and context
- **sentence-transformers**: Pre-trained models that understand text semantics
- **YouTube API**: Your actual view data source

---

## 📍 Step 2: Project Structure Walk

Open your terminal and run:
```bash
cd /home/tallb/projects/transformer
tree -L 2 -I '__pycache__|*.pyc'
```

You'll see this structure:

```
transformer/
├── 📁 src/                    # Your Python package - the "brain"
│   ├── data/                  # How we process input data
│   ├── models/                # The AI models (empty for now)
│   └── utils/                 # Helper functions (empty for now)
├── 📁 data/                   # Your datasets (not in git!)
│   ├── raw/                   # Original transcripts, YouTube data
│   └── processed/             # Cleaned, embedded data ready for training
├── 📁 models/                 # Saved model checkpoints (not in git!)
│   └── checkpoints/           # Your trained model weights
├── 📁 notebooks/              # Jupyter notebooks for experiments
├── 📁 config/                 # Configuration files (hyperparameters, paths)
├── 📁 past-prompts/           # Archive of our planning conversations
├── 📄 requirements.txt        # Python dependencies
├── 📄 README.md               # Quick start guide
├── 📄 CLAUDE.md               # Detailed project context for AI assistants
└── 📄 TOUR.md                 # You are here! 👋
```

### 🎓 Learning Checkpoint #1

**Try this in your terminal:**
```bash
# List all Python files we've created
find src/ -name "*.py"

# Count lines of code so far
find src/ -name "*.py" -exec wc -l {} + | tail -1
```

**Question for you**: Why do we separate `data/raw/` from `data/processed/`?
<details>
<summary>Click to reveal answer</summary>

Raw data is precious - you never modify it. Processed data can always be regenerated from raw. This separation lets you experiment with different processing approaches without risking your original data.
</details>

---

## 📍 Step 3: Dependencies Deep Dive

Open `requirements.txt` and let's understand what each library does:

### Core ML/DL Stack
```python
torch>=2.0.0              # The foundation - neural network framework
transformers>=4.30.0      # Hugging Face transformers (BERT, GPT, etc.)
sentence-transformers     # Text → vector embeddings
```

**Why these?**
- `torch`: You'll define neural networks like Python classes
- `transformers`: Pre-trained models that already understand language
- `sentence-transformers`: Specialized for turning sentences into meaningful vectors

### Data Processing
```python
pandas>=2.0.0             # DataFrames - think Excel but programmatic
numpy>=1.24.0             # Fast numerical operations on arrays
scikit-learn>=1.3.0       # Traditional ML tools (splitting data, metrics)
```

### Visualization
```python
matplotlib>=3.7.0         # Basic plotting
seaborn>=0.12.0          # Pretty statistical plots
plotly>=5.14.0           # Interactive plots
```

### YouTube API
```python
google-api-python-client  # Talk to YouTube's API
google-auth-oauthlib     # Handle authentication
```

**Important**: You'll need a YouTube Data API key. We'll set this up in a `.env` file (which won't be tracked by git).

### Development Tools
```python
jupyter>=1.0.0           # Your familiar notebook environment!
pytest>=7.3.0            # Test-driven development
python-dotenv>=1.0.0     # Load environment variables from .env
tqdm>=4.65.0             # Pretty progress bars
```

### 🎓 Learning Checkpoint #2

**Try this:**
```bash
# Count how many dependencies we have
grep -c "^[a-z]" requirements.txt

# See which ones are for testing
grep test requirements.txt
```

**Question**: Why use `python-dotenv` instead of hardcoding API keys?
<details>
<summary>Click to reveal answer</summary>

Security! API keys in code can accidentally get pushed to GitHub (making them public). Using `.env` files keeps secrets local. Plus, different environments (dev, staging, production) can have different keys.
</details>

---

## 📍 Step 4: The Code - What We've Built

### File: `src/data/transcript_processor.py`

This is where the magic starts! Let's break it down:

#### The TranscriptEmbedder Class

```python
class TranscriptEmbedder:
    """
    Converts transcript text → high-dimensional vectors
    """
```

**What it does**: Takes raw text like "Today we're discussing AI in healthcare..." and converts it into a 384-dimensional vector like `[0.23, -0.45, 0.12, ...]`.

#### Method 1: `__init__(model_name)`

```python
def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
    self.model = SentenceTransformer(model_name)
    self.embedding_dim = self.model.get_sentence_embedding_dimension()
```

**What's happening**:
1. Downloads a pre-trained model (first time only)
2. Model was trained on millions of sentences to understand meaning
3. Stores the embedding dimension (384 for MiniLM)

**The Model**: `all-MiniLM-L6-v2`
- **Fast**: ~120 sentences/second on CPU
- **Small**: Only 80MB to download
- **Good**: Trained specifically for semantic similarity
- **Dimension**: 384 (vs 768 for larger BERT models)

#### Method 2: `chunk_transcript()` ✅ IMPLEMENTED

```python
def chunk_transcript(self, transcript: str, chunk_size: int = 512,
                     overlap: int = 50) -> List[str]:
```

**The Problem**: Podcast transcripts can be 10,000+ words. Models have token limits (~512 tokens ≈ 400 words).

**The Solution**: Split into overlapping chunks:

```
Full Transcript: [Word 1] [Word 2] ... [Word 10,000]

Chunk 1: [Word 1    → Word 512]
Chunk 2:           [Word 462 → Word 974]
Chunk 3:                      [Word 924 → Word 1,436]
...
         ↑ 50-word overlap ↑
```

**Why overlap?** Context at boundaries! If a thought spans chunks, overlap captures it.

**Try reading the code at `src/data/transcript_processor.py:34-53`** - it's elegant!

#### Method 3: `embed_transcript()` ⚠️ YOUR TASK!

```python
# TODO(human): Implement the embed_transcript method
```

**This is where you come in!** You'll implement this method soon. Here's what it needs to do:

1. Take a transcript (string)
2. Decide: embed directly or chunk first?
3. Call `self.model.encode(text)` to get embeddings
4. If using chunks, aggregate them (mean? max? concatenate?)
5. Return a numpy array

We'll implement this together with guidance!

### 🎓 Learning Checkpoint #3

**Try this:**
```bash
# Open the file and read the implementation
cat src/data/transcript_processor.py

# Count how many TODO markers exist
grep -r "TODO" src/
```

**Question**: Why use overlapping chunks instead of splitting at exact boundaries?
<details>
<summary>Click to reveal answer</summary>

Imagine splitting "...learning from mistakes. Starting fresh..." right at the period. Chunk 1 ends with "mistakes" and Chunk 2 starts with "Starting fresh" - losing the connection between learning and starting over. Overlap preserves this context!
</details>

---

## 📍 Step 5: Documentation Files

### CLAUDE.md - The Project Brain

This file contains everything about your project:
- Business context (Valuebell's model)
- Technical architecture decisions
- Development practices (TDD!)
- Your learning needs

**Why it exists**: When you return to this project in 2 weeks, or when I help you in future sessions, this file ensures nothing is forgotten.

**Try this**: Open `CLAUDE.md` and search for "TDD" - you'll see we're committed to test-driven development.

### README.md - The Front Door

Quick start guide for anyone (including future you) who opens this project.

**Design principle**: Can be read in 30 seconds. Gets you running fast.

---

## 📍 Step 6: What's NOT Here Yet (Coming Soon!)

### Missing Files We'll Create:

1. **`.gitignore`** - Tell git to ignore data/models/API keys
2. **`src/data/youtube_collector.py`** - Fetch view data from YouTube
3. **`src/data/dataset.py`** - PyTorch Dataset class
4. **`src/models/transformer.py`** - The actual transformer model
5. **`src/models/trainer.py`** - Training loop
6. **`config/model_config.yaml`** - Hyperparameters
7. **`tests/test_transcript_processor.py`** - Unit tests (TDD!)

### Architecture Pieces Not Yet Built:

```
✅ Transcript Embedder (partial)
❌ Metadata Encoder
❌ Feature Fusion Layer
❌ Transformer Encoder
❌ Prediction Head (60-day output)
❌ Training Pipeline
❌ Evaluation Metrics
```

---

## 📍 Step 7: Your Next Steps

### Immediate (Before Coding More):

1. **Set up git properly**
   ```bash
   # Create .gitignore to protect data and secrets
   # Initialize git tracking
   # Make first commit
   ```

2. **Install dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Test what exists**
   ```bash
   # Start Python and try the embedder
   python3
   >>> from src.data.transcript_processor import TranscriptEmbedder
   >>> embedder = TranscriptEmbedder()
   >>> chunks = embedder.chunk_transcript("This is a test transcript. " * 100)
   >>> print(f"Chunks: {len(chunks)}")
   ```

### Your First Implementation Task:

**Implement `embed_transcript()` method** in `src/data/transcript_processor.py`

You'll need to decide:
- Chunk first, or embed directly?
- How to aggregate chunk embeddings?
- Error handling for empty transcripts?

I'll guide you through this with a "Learn by Doing" task!

---

## 🎓 Final Checkpoint: Test Your Understanding

Answer these (no peeking!):

1. What does `sentence-transformers` do?
2. Why do we use 384-dimensional vectors instead of just storing the text?
3. What's the difference between `data/raw/` and `data/processed/`?
4. Why is the `embed_transcript()` method marked `TODO(human)`?
5. What will the final model output? (hint: not just a number!)

<details>
<summary>Click for answers</summary>

1. Converts text into high-dimensional vectors that capture semantic meaning
2. Math! Neural networks need numbers. Embeddings capture meaning in a format models can process. Similar meanings → similar vectors.
3. Raw = untouched original data. Processed = transformed data ready for training. Keep raw safe!
4. It's a learning opportunity - you'll implement a key design decision about chunking and aggregation
5. A sequence of 60 numbers representing predicted daily views: [day1_views, day2_views, ..., day60_views]
</details>

---

## 🚀 You're Ready!

You now understand:
- ✅ What problem we're solving
- ✅ The project architecture
- ✅ Every file and its purpose
- ✅ What's implemented vs planned
- ✅ Your next coding task

When you're ready to continue, we'll:
1. Set up git properly with `.gitignore`
2. Implement your first method: `embed_transcript()`
3. Write tests for it (TDD!)
4. Build the YouTube data collector

**Take a break, absorb this, and come back ready to code!** 💪

---

*Questions about anything in this tour? Ask away!*
