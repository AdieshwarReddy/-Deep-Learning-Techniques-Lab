# Experiment 7: Word2Vec - Output

## Execution Environment

- Programming Language: Python
- Libraries: Gensim, NumPy, Pandas,
  Matplotlib and Scikit-learn
- Dataset: Text8
- Pretrained Model: Google News Word2Vec
- Execution Date: Record after execution

## Dataset Information

| Property | Value |
|----------|-------|
| Dataset | Text8 |
| Source | English Wikipedia |
| Data type | Tokenized text |
| Training architectures | CBOW and Skip-Gram |

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Vector size | 100 |
| Window size | 5 |
| Minimum word count | 5 |
| Epochs | 5 |
| Negative samples | 5 |
| Workers | 1 |
| Random seed | 42 |

## Program 1: Word2Vec Training

### CBOW Model

| Metric | Value |
|--------|-------|
| Vocabulary size | Pending |
| Vector dimensions | 100 |
| Training time | Pending |
| Analogy accuracy | Pending |
| Vocabulary coverage | Pending |

### CBOW Embedding Visualization

![CBOW Embeddings](./outputs/cbow_embeddings.png)

### Skip-Gram Model

| Metric | Value |
|--------|-------|
| Vocabulary size | Pending |
| Vector dimensions | 100 |
| Training time | Pending |
| Analogy accuracy | Pending |
| Vocabulary coverage | Pending |

### Skip-Gram Embedding Visualization

![Skip-Gram Embeddings](./outputs/skip_gram_embeddings.png)

## Semantic Similarity

| Word 1 | Word 2 | CBOW | Skip-Gram |
|--------|--------|------|-----------|
| king | queen | Pending | Pending |
| man | woman | Pending | Pending |
| computer | software | Pending | Pending |
| doctor | hospital | Pending | Pending |
| car | vehicle | Pending | Pending |
| dog | cat | Pending | Pending |
| india | china | Pending | Pending |
| king | computer | Pending | Pending |

[Word Similarity Results](./outputs/word_similarity.csv)

## Most Similar Words

The program retrieves the five most
similar words for selected query words.

[Similar Words](./outputs/similar_words.csv)

## Word Analogy Evaluation

Example analogy:

    king - man + woman

Expected semantic relationship:

    queen

Actual prediction: Pending execution.

[Word Analogy Results](./outputs/word_analogies.csv)

## Training Time Comparison

![Training Time](./outputs/training_time_comparison.png)

## Analogy Accuracy Comparison

![Analogy Accuracy](./outputs/analogy_accuracy_comparison.png)

## Program 2: Pretrained Word2Vec

| Property | Value |
|----------|-------|
| Model | Google News Word2Vec |
| Vector dimensions | 300 |
| Default vocabulary limit | 200000 |
| Loaded vocabulary | Pending |
| Download time | Pending |
| Loading time | Pending |

## Pretrained Embedding Visualization

![Pretrained Embeddings](./outputs/google_news_word2vec_embeddings.png)

## Word Embedding Example

Input word:

    king

Expected embedding shape:

    (300,)

Actual vector values: Pending execution.

## Pretrained Word Analogy

Input:

    king - man + woman

Expected relationship:

    queen

Actual prediction: Pending execution.

## Out-of-Vocabulary Handling

Input:

    unseenwordexample123

Expected behavior:

The program reports that the word is
not available in the loaded vocabulary.

## Final Model Comparison

| Model | Dimensions | Analogy Accuracy | Coverage |
|-------|------------|------------------|----------|
| CBOW | 100 | Pending | Pending |
| Skip-Gram | 100 | Pending | Pending |
| Google News Word2Vec | 300 | Pending | Pending |

## Shared Analogy Accuracy

| Model | Shared Questions | Accuracy |
|-------|------------------|----------|
| CBOW | Pending | Pending |
| Skip-Gram | Pending | Pending |
| Google News Word2Vec | Pending | Pending |

Shared-question accuracy compares models
using the same covered analogy questions.

![Pretrained Accuracy Comparison](./outputs/pretrained_accuracy_comparison.png)

## Vocabulary Coverage

![Vocabulary Coverage](./outputs/vocabulary_coverage_comparison.png)

## Generated Reports

- [Training Summary](./outputs/training_summary.json)
- [Model Comparison](./outputs/model_comparison.csv)
- [Shared Analogy Comparison](./outputs/shared_analogy_comparison.csv)
- [Pretrained Similarity](./outputs/pretrained_similarity.csv)
- [Pretrained Similar Words](./outputs/pretrained_similar_words.csv)
- [Pretrained Analogies](./outputs/pretrained_analogies.csv)
- [Pretrained Summary](./outputs/pretrained_summary.json)
- [Pretrained Model Comparison](./outputs/pretrained_model_comparison.csv)
- [All Model Analogies](./outputs/all_model_analogies.csv)
- [All Model Similarity](./outputs/all_model_similarity.csv)
- [Shared Accuracy](./outputs/all_model_shared_accuracy.csv)

## Expected Observations

1. Word2Vec generates dense numerical
   representations of words.

2. Semantically related words may
   have higher cosine similarity.

3. CBOW and Skip-Gram use different
   word prediction objectives.

4. Skip-Gram may require more training
   time than CBOW.

5. Pretrained embeddings can be reused
   without training from scratch.

6. Pretrained embeddings may provide
   useful semantic relationships learned
   from larger training corpora.

7. Vocabulary coverage affects the
   number of evaluable analogy questions.

8. PCA provides a two-dimensional
   approximation of word relationships.

These observations must be validated
using actual experimental results.

## Test Cases

### Test Case 1: Dataset Loading

Expected: Text8 corpus is loaded.

### Test Case 2: CBOW Training

Expected: A Word2Vec model with sg=0.

### Test Case 3: Skip-Gram Training

Expected: A Word2Vec model with sg=1.

### Test Case 4: Embedding Dimensions

Expected: Both trained models produce
100-dimensional vectors.

### Test Case 5: Cosine Similarity

Expected: Similarity scores within
the theoretical range of -1 to 1,
allowing for floating-point precision.

### Test Case 6: Similar Word Retrieval

Expected: Up to five similar words
are returned for an available query word.

### Test Case 7: Analogy Evaluation

Expected: Predictions are generated
for covered analogy questions.

### Test Case 8: Pretrained Model

Expected: Google News Word2Vec vectors
are loaded successfully.

### Test Case 9: Pretrained Dimensions

Expected: 300-dimensional vectors.

### Test Case 10: OOV Handling

Expected: Unavailable words are
handled without crashing the program.

### Test Case 11: Shared Evaluation

Expected: All compared models are
evaluated on common covered questions.

### Test Case 12: Output Generation

Expected: Models, graphs, CSV reports
and JSON summaries are generated.

## Limitations

- The analogy benchmark is small.
- Text8 and Google News use different
  training corpora.
- Embedding dimensions differ.
- The default pretrained vocabulary
  is restricted to 200000 entries.
- Static word embeddings may contain bias.
- Word2Vec does not directly support
  unseen words.
- Loading time is not equivalent to
  original pretrained model training time.
- Improved downstream NLP accuracy
  is not established by this experiment.

## Result

CBOW and Skip-Gram Word2Vec models are
implemented using the Text8 dataset.

Pretrained Google News Word2Vec embeddings
are evaluated using cosine similarity,
word analogy accuracy and vocabulary coverage.

The experiment demonstrates methods for
training, reusing and evaluating
word embeddings.

## Verification Status

Actual model training, pretrained model
loading and numerical evaluation are pending.

Replace pending values with measured
results after executing both programs.
