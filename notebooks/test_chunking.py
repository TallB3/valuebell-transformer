"""
Quick test script to verify transcript chunking works with actual Hebrew transcript.
"""

import sys
sys.path.append('/home/tallb/projects/valuebell-transformer')

from src.data.transcript_processor import TranscriptEmbedder

# Read the actual transcript
with open('/home/tallb/projects/valuebell-transformer/data/raw/test-transcript.txt', 'r', encoding='utf-8') as f:
    transcript_text = f.read()

print("=" * 80)
print("Testing Hebrew Transcript Chunking")
print("=" * 80)

# Initialize embedder (note: will download Hebrew model on first run)
print("\n1. Initializing TranscriptEmbedder with Hebrew-specific model...")
embedder = TranscriptEmbedder()
print(f"   ✓ Model loaded: {embedder.embedding_dim}-dimensional embeddings")

# Parse segments
print("\n2. Parsing transcript into speaker segments...")
segments = embedder.parse_segments(transcript_text)
print(f"   ✓ Found {len(segments)} speaker segments")

# Show first few segments
print("\n3. First 3 segments:")
for i, seg in enumerate(segments[:3]):
    print(f"\n   Segment {i+1}:")
    print(f"   Timestamp: {seg['timestamp']}")
    print(f"   Speaker: {seg['speaker']}")
    print(f"   Text preview: {seg['text'][:80]}...")
    print(f"   Word count: {len(seg['text'].split())} words")

# Chunk the transcript
print("\n4. Chunking transcript (target: 400 words/chunk, 4-segment overlap)...")
chunks = embedder.chunk_transcript(transcript_text, chunk_size=400, overlap_segments=4)
print(f"   ✓ Created {len(chunks)} chunks")

# Show chunk statistics
print("\n5. Chunk statistics:")
for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
    word_count = len(chunk.split())
    lines = chunk.split('\n')
    num_headers = sum(1 for line in lines if line.startswith('[') and 'speaker_' in line)

    print(f"\n   Chunk {i+1}:")
    print(f"   - Words: {word_count}")
    print(f"   - Speaker turns: {num_headers}")
    print(f"   - Preview (first 150 chars):")
    print(f"     {chunk[:150]}...")

# Verify no headers are cut
print("\n6. Verification - checking no headers were cut:")
all_valid = True
for i, chunk in enumerate(chunks):
    lines = chunk.split('\n')
    for line in lines:
        if line.startswith('['):
            # Check that timestamp line is complete
            if line.count('[') != 1 or line.count(']') != 1 or 'speaker_' not in line:
                print(f"   ✗ ERROR: Malformed header in chunk {i+1}: {line}")
                all_valid = False

if all_valid:
    print("   ✓ All chunks have properly formatted headers!")

print("\n" + "=" * 80)
print("Test Complete!")
print("=" * 80)
