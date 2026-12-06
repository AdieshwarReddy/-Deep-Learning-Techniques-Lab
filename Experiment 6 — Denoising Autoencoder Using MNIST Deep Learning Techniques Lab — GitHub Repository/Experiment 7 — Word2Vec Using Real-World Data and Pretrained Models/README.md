# Experiment 7: Word2Vec and Pretrained Word Embeddings

## Aim

To implement Word2Vec using real-world textual data
and study pretrained Word2Vec models for natural
language processing applications.

## Software Requirements

- Python
- Gensim
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab or Jupyter Notebook

## Theory

### Natural Language Processing

Natural Language Processing (NLP) is a field
of artificial intelligence concerned with
processing and understanding human language.

### Word Embeddings

Word embeddings are dense numerical vector
representations of words.

They represent semantic and syntactic
relationships between words in a continuous
vector space.

Words appearing in similar contexts may
have similar vector representations.

### Word2Vec

Word2Vec is a neural network-based technique
for learning word embeddings from text.

It was introduced by Tomas Mikolov and
colleagues at Google in 2013.

Word2Vec learns word representations by
predicting relationships between words
and their surrounding context.

## Word2Vec Architectures

### 1. Continuous Bag of Words (CBOW)

CBOW predicts a target word using its
surrounding context words.

Example:

    Sentence: The cat sits on the mat

    Context: The, cat, on, the

    Target: sits

CBOW combines context word representations
to predict the missing target word.

Advantages:

- Computationally efficient.
- Suitable for large datasets.
- Often performs well for frequent words.

### 2. Skip-Gram

Skip-Gram predicts surrounding context
words using a given target word.

Example:

    Target: sits

    Context: The, cat, on, the

Advantages:

- Can learn useful representations
  for less frequent words.
- Captures word-context relationships.
- Supports semantic similarity analysis.

## CBOW vs Skip-Gram

| Feature | CBOW | Skip-Gram |
|---------|------|-----------|
| Input | Context words | Target word |
| Output | Target word | Context words |
| Training speed | Often faster | Often slower |
| Rare words | May perform less well | Often effective |
| Gensim parameter | sg=0 | sg=1 |

Actual performance depends on the corpus
and training configuration.

## Word2Vec Architecture

    Input Words
         |
         v
    Embedding Layer
         |
         v
    Word Prediction
         |
         v
    Learned Word Vectors

## Dataset

The experiment uses the Text8 dataset
available through Gensim Downloader.

Text8 contains preprocessed text derived
from English Wikipedia.

The dataset is used to train CBOW and
Skip-Gram Word2Vec models.

## Data Preprocessing

The Text8 corpus is already normalized
and tokenized by the dataset provider.

The training workflow includes:

1. Download the Text8 corpus.
2. Load tokenized text sequences.
3. Build the vocabulary.
4. Remove words below the minimum frequency.
5. Generate word-context training examples.
6. Train Word2Vec embeddings.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Vector size | 100 |
| Context window | 5 |
| Minimum word count | 5 |
| Epochs | 5 |
| Negative samples | 5 |
| Workers | 1 |
| Random seed | 42 |
| Architectures | CBOW and Skip-Gram |

A single worker is used to improve
reproducibility.

## Important Hyperparameters

### Vector Size

Determines the dimensionality of the
word embedding.

### Window Size

Controls the maximum context distance
considered around a target word.

### Minimum Count

Excludes words whose corpus frequency
is below the specified threshold.

### Epochs

Determines the number of training
passes through the corpus.

### Negative Sampling

Trains the model using positive
word-context pairs and sampled
negative examples.

It avoids computing a full vocabulary
softmax for every training example.

## Cosine Similarity

Cosine similarity measures the angle
between two vectors.

    similarity(A, B) =
        dot(A, B) / (norm(A) * norm(B))

The theoretical range is -1 to 1.

Higher values indicate greater
directional similarity.

## Word Analogy

Word embeddings can capture certain
relationships through vector arithmetic.

Example:

    king - man + woman

The nearest resulting word may be queen.

Such relationships are learned from
the corpus and are not guaranteed.

## Pretrained Word2Vec

Pretrained embeddings are word vectors
learned previously using large text corpora.

This experiment uses the Google News
Word2Vec model.

Model identifier:

    word2vec-google-news-300

| Property | Value |
|----------|-------|
| Source | Google News |
| Vector dimensions | 300 |
| Vocabulary | Approximately 3 million entries |
| Training corpus | Approximately 100 billion words |

The original pretrained model requires
substantial disk space and memory.

The default program loads only the
first 200000 vocabulary entries to
reduce memory consumption.

This restricted vocabulary is not
equivalent to evaluating the full model.

## Advantages of Pretrained Embeddings

- Avoids training embeddings from scratch.
- Provides representations learned
  from large text corpora.
- Can improve downstream NLP performance.
- Reduces model development effort.

## Limitations of Pretrained Embeddings

- Large download and storage requirements.
- Domain mismatch may affect performance.
- Unseen words may not have embeddings.
- Training data can contain social biases.
- Static embeddings cannot distinguish
  different meanings of the same word.

## Evaluation

The following methods are used:

1. Cosine similarity.
2. Most similar word retrieval.
3. Word analogy prediction.
4. Analogy accuracy.
5. Vocabulary coverage.
6. Shared-question accuracy.
7. Training and loading time.
8. PCA visualization.

## Word Analogy Accuracy

    Accuracy =
        Correct predictions / Evaluated questions

Questions containing unavailable words
are excluded from covered-question accuracy.

Coverage is reported separately.

    Coverage =
        Evaluated questions / Total questions

Models are additionally compared on
the same covered questions.

The small analogy benchmark is intended
for educational demonstration rather
than comprehensive NLP evaluation.

## Principal Component Analysis

PCA reduces high-dimensional word vectors
to two dimensions for visualization.

The resulting plot helps examine
relationships between selected words.

Two-dimensional projections may distort
relationships present in the original
embedding space.

## Algorithm

### Program 1: Word2Vec Training

1. Import the required libraries.
2. Download the Text8 dataset.
3. Configure Word2Vec hyperparameters.
4. Train a CBOW model.
5. Train a Skip-Gram model.
6. Calculate vocabulary size.
7. Retrieve semantically similar words.
8. Calculate cosine similarity.
9. Evaluate word analogies.
10. Compare model performance.
11. Visualize embeddings using PCA.
12. Save trained models and results.

### Program 2: Pretrained Word2Vec

1. Download pretrained Google News vectors.
2. Load a configurable vocabulary subset.
3. Inspect the embedding dimensions.
4. Retrieve word embeddings.
5. Calculate semantic similarity.
6. Perform word analogy predictions.
7. Evaluate vocabulary coverage.
8. Compare with locally trained models.
9. Save evaluation reports.

## Complexity Analysis

Let:

- V = vocabulary size
- D = embedding dimensions
- T = number of corpus tokens
- W = context window size
- K = number of negative samples
- E = number of epochs

Approximate Skip-Gram training complexity
with negative sampling:

    O(E * T * W * K * D)

Actual complexity depends on subsampling,
dynamic context windows and implementation.

Embedding storage complexity:

    O(V * D)

Cosine similarity between two vectors:

    O(D)

Exhaustive similarity search:

    O(V * D)

## Applications

- Natural language processing
- Sentiment analysis
- Document classification
- Recommendation systems
- Information retrieval
- Semantic search
- Text clustering
- Question answering
- Named entity recognition

## Result

CBOW and Skip-Gram Word2Vec models are
implemented using the Text8 corpus.

Pretrained Google News Word2Vec embeddings
are evaluated using semantic similarity,
word analogies and vocabulary coverage.

Actual accuracy and computational
performance must be recorded after execution.

## References

1. Mikolov et al., Efficient Estimation of
   Word Representations in Vector Space, 2013.

   https://arxiv.org/abs/1301.3781

2. Mikolov et al., Distributed Representations
   of Words and Phrases and their
   Compositionality, 2013.

   https://arxiv.org/abs/1310.4546

3. Gensim Word2Vec Documentation.

   https://radimrehurek.com/gensim/models/word2vec.html

4. Gensim Data Repository.

   https://github.com/RaRe-Technologies/gensim-data
