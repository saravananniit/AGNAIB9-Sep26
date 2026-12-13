
# Example 1: Sentence Transformers - Code Explanation

## Objective
Understand how a local Sentence Transformer model converts text into numerical embeddings and how to inspect token IDs and token lengths.

## Complete Python Code

```python
from sentence_transformers import SentenceTransformer

def main():
    # This model can be downloaded and used locally
    model = SentenceTransformer('all-MiniLM-L6-v2')
    texts = [
        "Hello world",
        "Embeddings can be used for semantic search",
        "Local models keep your data on your machine."
    ]

    # Generate embeddings - wraps tokenization and embedding
    embeddings = model.encode(texts)
    for i, emb in enumerate(embeddings):
        print(f"Text: {texts[i]}")
        print(f"Embedding Dimension: {len(emb)}")
        print(emb[:10], "...")

    # Here we are only tokenizing to show token lengths
    tokens = [model.tokenizer.encode(text) for text in texts]
    for i, token in enumerate(tokens):
        print(f"Text: {texts[i]}")
        print(f"Tokens: {token}, Token Length: {len(token)}")

if __name__ == "__main__":
    main()
```

## Step-by-Step Explanation

### 1. Import the model class
```python
from sentence_transformers import SentenceTransformer
```
- Imports `SentenceTransformer` from the `sentence-transformers` package.
- It provides pretrained models that transform sentences into fixed-length numeric vectors called **embeddings**.

### 2. Define the main function
```python
def main():
```
- Groups the demonstration logic in a function.
- The final `if __name__ == "__main__":` block runs it when the script is executed directly.

### 3. Load a pretrained model
```python
model = SentenceTransformer('all-MiniLM-L6-v2')
```
- Loads the `all-MiniLM-L6-v2` sentence embedding model.
- On first use, model files are normally downloaded and cached, so internet access may be needed initially. Later runs can load the cached files locally.
- The model produces **384-dimensional sentence embeddings**.
- Local inference means text can be processed on your machine after the required model files are available.

### 4. Prepare input sentences
```python
texts = [
    "Hello world",
    "Embeddings can be used for semantic search",
    "Local models keep your data on your machine."
]
```
- Creates a Python list of three sentences.
- Each sentence is processed separately and receives its own embedding.

### 5. Convert sentences into embeddings
```python
embeddings = model.encode(texts)
```
- The model performs tokenization, converts token IDs into internal representations, processes them through the transformer, pools token representations into a sentence vector, and returns embeddings.
- With default settings, `embeddings` is typically a NumPy array of shape **(3, 384)**: three sentences, each represented by 384 numbers.
- **Important:** The final sentence embedding is not just a token lookup-table entry. It is produced by the transformer and pooling steps.

### 6. Inspect the generated embeddings
```python
for i, emb in enumerate(embeddings):
    print(f"Text: {texts[i]}")
    print(f"Embedding Dimension: {len(emb)}")
    print(emb[:10], "...")
```
- `enumerate(embeddings)` provides each sentence index `i` and its vector `emb`.
- `texts[i]` prints the original sentence.
- `len(emb)` prints **384**, the vector dimension.
- `emb[:10]` displays only the first ten floating-point values to keep the output readable.
- Actual values depend on the model and runtime; the displayed values are not words or token IDs.

### 7. Tokenize each sentence separately
```python
tokens = [model.tokenizer.encode(text) for text in texts]
```
- Calls the model's tokenizer for each sentence.
- The tokenizer splits text into model-specific tokens or subwords and maps them to integer **token IDs**.
- By default, `encode()` typically includes special tokens such as start and end markers for this model.
- This line **does not generate sentence embeddings**. It returns lists of token IDs.

### 8. Display token IDs and lengths
```python
for i, token in enumerate(tokens):
    print(f"Text: {texts[i]}")
    print(f"Tokens: {token}, Token Length: {len(token)}")
```
- Prints the original sentence, its token ID list, and the number of IDs.
- `len(token)` counts tokens, **not words or characters**.
- Punctuation, subword splitting, and special tokens can change the count.

## Tokenization vs. Embedding

| Aspect | Tokenization | Sentence embedding |
|---|---|---|
| Purpose | Convert text into token IDs | Represent the meaning of a sentence numerically |
| Code | `model.tokenizer.encode(text)` | `model.encode(text)` |
| Output | Variable-length list of integers | Fixed-length vector of 384 floating-point numbers |
| Example concept | `"Hello world"` -> token IDs | `"Hello world"` -> 384-value vector |
| Typical use | Preparing text for a model, checking token length | Semantic search, similarity, clustering |

## Conceptual Flow

1. **Input:** `"Hello world"`
2. **Tokenizer:** Split text into tokens/subwords.
3. **Vocabulary lookup:** Convert tokens into integer IDs.
4. **Embedding layer:** Map token IDs to initial token vectors.
5. **Transformer:** Build contextual token representations.
6. **Pooling:** Combine token representations into one sentence vector.
7. **Output:** One 384-dimensional sentence embedding.

> **Key distinction:** A token ID is an integer identifying a token in the vocabulary. A token embedding is a vector associated with a token. A sentence embedding is a vector representing the full input sentence.

## How to Run

Install the package:

```bash
pip install sentence-transformers
```

Save the code as `example1.py`, then run:

```bash
python example1.py
```

**Expected behavior:** The script prints three texts with embedding dimension `384` and the first ten embedding values, followed by each text's token IDs and token length. Exact token IDs and embedding values should be observed from the installed model rather than assumed.

## Key Takeaways

- `SentenceTransformer(...)` loads a pretrained embedding model.
- `model.encode(texts)` creates sentence embeddings.
- `model.tokenizer.encode(text)` returns token IDs only.
- `len(emb)` is the number of embedding dimensions; `len(token)` is the number of tokens.
- The `all-MiniLM-L6-v2` model returns 384-dimensional sentence vectors, useful for comparing text by meaning.




# Example 2: Azure OpenAI Embeddings and Cosine Similarity

## Objective
Understand how to generate embeddings for two sentences using Azure OpenAI through LangChain, and measure their semantic similarity with NumPy.

## Complete Code (as shown in the screenshot)

```python
from langchain_openai import AzureOpenAIEmbeddings
import numpy as np

embeddings_model = AzureOpenAIEmbeddings(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    azure_deployment=AZURE_OPENAI_DEPLOYMENT,
    api_key=AZURE_OPENAI_API_KEY
)

text1 = "AI is transforming industries"
text2 = "Machine learning revolutionizes business processes"

vec1 = embeddings_model.embed_query(text1)
vec2 = embeddings_model.embed_query(text2)

similarity = np.dot(vec1, vec2) / (
    np.linalg.norm(vec1) * np.linalg.norm(vec2)
)
print(f"Similarity: {similarity:.4f}")
```

> **Important:** `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, and `AZURE_OPENAI_API_KEY` are variables in the screenshot. They must be defined before running the code. The Azure deployment must point to a supported embedding model.

## Step-by-Step Code Explanation

### Step 1: Import Azure OpenAI embeddings

```python
from langchain_openai import AzureOpenAIEmbeddings
```

- `langchain_openai` is a LangChain integration package for OpenAI and Azure OpenAI services.
- `AzureOpenAIEmbeddings` provides an interface to generate text embeddings using a model deployed in Azure OpenAI.
- An **embedding** is a numerical vector that represents characteristics of text, including semantic meaning.

### Step 2: Import NumPy

```python
import numpy as np
```

- NumPy supports numerical calculations on arrays and vectors.
- `np` is a short alias for `numpy`.
- Here, NumPy calculates the dot product and vector lengths needed for cosine similarity.

### Step 3: Configure the Azure OpenAI embedding client

```python
embeddings_model = AzureOpenAIEmbeddings(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    azure_deployment=AZURE_OPENAI_DEPLOYMENT,
    api_key=AZURE_OPENAI_API_KEY
)
```

| Parameter | Purpose |
|---|---|
| `azure_endpoint` | URL of your Azure OpenAI resource, not the deployment name. |
| `azure_deployment` | Name of the embedding model deployment in Azure. |
| `api_key` | Credential used to authenticate requests to the Azure OpenAI resource. |

- This creates a client configured to call the Azure service.
- It does **not** download the model for local execution. The embedding calculation happens in the Azure-hosted deployment.
- Depending on your Azure resource and library configuration, an API version may also need to be configured explicitly.
- Keep API keys in environment variables or a secret manager, not hard-coded into shared source files.

### Step 4: Define two input sentences

```python
text1 = "AI is transforming industries"
text2 = "Machine learning revolutionizes business processes"
```

- `text1` discusses AI changing industries.
- `text2` discusses machine learning changing business processes.
- The sentences use different words but express related ideas, making them useful for demonstrating **semantic similarity**.

### Step 5: Generate the first embedding

```python
vec1 = embeddings_model.embed_query(text1)
```

- Sends `text1` to the configured Azure embedding deployment.
- Azure processes the text and returns a list of floating-point numbers.
- `vec1` stores that numerical representation.
- The vector dimension depends on the deployed embedding model and its configuration.

### Step 6: Generate the second embedding

```python
vec2 = embeddings_model.embed_query(text2)
```

- Performs the same operation for `text2`.
- `vec2` contains the second sentence's embedding.
- Both vectors must have the same dimension to calculate cosine similarity.

### Step 7: Calculate cosine similarity

```python
similarity = np.dot(vec1, vec2) / (
    np.linalg.norm(vec1) * np.linalg.norm(vec2)
)
```

**Formula:**

\[
\operatorname{cosine\_similarity}(A,B) = \frac{A \cdot B}{\|A\|\,\|B\|}
\]

Breakdown:

1. `np.dot(vec1, vec2)` calculates the **dot product**: multiply corresponding vector elements and add the results.
2. `np.linalg.norm(vec1)` calculates the Euclidean length (magnitude) of the first vector.
3. `np.linalg.norm(vec2)` calculates the Euclidean length of the second vector.
4. Dividing the dot product by the product of the two lengths gives the **cosine of the angle** between the vectors.

**Interpretation:**

| Cosine similarity | Meaning |
|---|---|
| Close to `1` | Vectors point in nearly the same direction; generally strong similarity. |
| Close to `0` | Vectors are nearly perpendicular; weak directional similarity. |
| Close to `-1` | Vectors point in opposite directions. |

**Note:** Cosine similarity is mathematically between -1 and 1 for nonzero real vectors. Actual embedding scores depend on the model; a negative score does not automatically mean two sentences are semantic opposites. There is no universal threshold for “similar.”

### Step 8: Print the similarity score

```python
print(f"Similarity: {similarity:.4f}")
```

- The `f` creates a formatted string.
- `{similarity:.4f}` displays the computed score with **four digits after the decimal point**.
- For example, if the calculated value were `0.812345`, the output would be `Similarity: 0.8123`.
- This number is **illustrative, not the actual result** for the screenshot's sentences. The real value requires calling the configured Azure deployment.

## How Text Becomes an Embedding

1. **Input sentence:** `"AI is transforming industries"`.
2. **Tokenization:** The embedding model's tokenizer converts text into token IDs.
3. **Model processing:** The deployed model computes numerical representations from those tokens.
4. **Sentence embedding:** The service returns one fixed-length numerical vector for the input.
5. **Similarity comparison:** NumPy compares the two returned vectors using cosine similarity.

> The Azure embedding service handles the tokenization and model inference internally. `embed_query()` returns the final embedding, not the individual token IDs.

## Small Manual Cosine Similarity Example

Consider two *illustrative* 2-dimensional vectors (not real Azure embeddings):

- `A = [1, 2]`
- `B = [2, 1]`

Dot product: `(1 × 2) + (2 × 1) = 4`.

Vector lengths: `||A|| = √5` and `||B|| = √5`.

Cosine similarity: `4 / (√5 × √5) = 4/5 = 0.8`.

This shows how cosine similarity compares **vector directions**, rather than comparing the sentences word by word.

## Running the Example

Install dependencies:

```bash
pip install langchain-openai numpy
```

A practical configuration approach is to read secrets and deployment settings from environment variables:

```python
import os

AZURE_OPENAI_ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]
AZURE_OPENAI_DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]
AZURE_OPENAI_API_KEY = os.environ["AZURE_OPENAI_API_KEY"]
```

Add this configuration **before** constructing `AzureOpenAIEmbeddings`. Set the environment variables using your environment's secure configuration mechanism. If your deployment requires an explicit API version, configure `api_version` or the supported corresponding environment variable for your installed library version.

**Prerequisites:** An Azure OpenAI resource, an accessible deployed embedding model, valid credentials, and network access to the Azure endpoint. Calls may incur Azure usage charges.

## Example 1 vs. Example 2

| Feature | Example 1: Sentence Transformers | Example 2: Azure OpenAI |
|---|---|---|
| Model execution | Local after model download | Azure-hosted service |
| Main method | `model.encode(texts)` | `embeddings_model.embed_query(text)` |
| Output | Sentence embeddings | Sentence embeddings |
| Dimensions | 384 for `all-MiniLM-L6-v2` | Depends on Azure embedding model/configuration |
| Main demonstration | Embedding generation and token IDs | Embedding generation and semantic similarity |
| Additional library | `sentence-transformers` | `langchain-openai`, `numpy` |

## Key Takeaways

1. `AzureOpenAIEmbeddings` connects LangChain to an Azure-hosted embedding deployment.
2. `embed_query(text)` returns a numeric vector representing the input text.
3. `np.dot()` calculates the dot product between vectors.
4. `np.linalg.norm()` calculates vector magnitude.
5. Cosine similarity measures how closely the two embedding vectors align.
6. Semantically related sentences may have similar embeddings even when they share few exact words.
7. The actual similarity score cannot be known from the code alone; it depends on the deployed model's output.
