**Project Overview**
- **Description:** A self-contained Jupyter notebook chatbot that demonstrates two approaches: a seq2seq model prototype and a production-ready, confidence-aware retrieval chatbot built on a small curated dialogs dataset.

**Contents**
- **Notebook:** [chatbot.ipynb](chatbot.ipynb)
- **Dependencies:** [requirements.txt](requirements.txt)
- **Data:** [data/dialogs.txt](data/dialogs.txt)

**Quick Setup**
- **Python:** Use Python 3.9+ in a virtual environment.
- **Install:** `pip install -r requirements.txt`
- **Run:** Open [chatbot.ipynb](chatbot.ipynb) in Jupyter (or VS Code Notebook) and run cells top-to-bottom.

**Data Format**
- **Source:** `data/dialogs.txt` is a tab-separated list of `question \t answer` pairs. The notebook reads and deduplicates these pairs into the retrieval index.

**Notebook Flow (high level)**
- **1. Imports & setup:** loads TensorFlow, sklearn, pandas, TF/Keras helpers and plotting libs.
- **2. (Optional) Kaggle download:** the notebook contains a block that downloads `dialogs.txt` from a Kaggle dataset using a token. If you already have `data/dialogs.txt` you can skip this. (See Security note.)
- **3. Preprocessing:** lowercasing, whitespace and punctuation cleanup, drop empty/duplicate rows. Answers are wrapped with `<start>` / `<end>` tokens when preparing seq2seq data.
- **4. Tokenization & padding:** Tokenizers convert text to integer sequences; sequences are padded to capped lengths (max 50 tokens by default) and split into encoder/decoder inputs and decoder outputs.
- **5. Train/val/test split:** a 70/15/15 split is used to prepare data for model training and evaluation.
- **6. Seq2Seq prototype (optional):** a bidirectional LSTM encoder and LSTM decoder (with embeddings) are defined. This demonstrates how to train a generative model, but it is not used as the final production bot in the notebook.
- **7. Retrieval chatbot (final):** the notebook builds a retrieval index from unique normalized questions using TF-IDF (word and character n-grams) and optional TruncatedSVD latent components.
- **8. Candidate scoring & rerank:** candidates are scored using a weighted blend of word TF-IDF similarity, char n-gram similarity, latent similarity (if SVD used), token overlap, sequence similarity, length similarity, and question-style matching. A confidence score is computed for each candidate.
- **9. Fallback logic:** low-confidence answers or ambiguous follow-ups (like "What about you?") cause the bot to reply with a safe fallback message.
- **10. Benchmarks & tests:** the notebook includes a small curated `BENCHMARK_CASES` and a `run_benchmark()` routine that verifies expected behavior. An assertion at the end enforces that those cases pass.
- **11. Interactive chat:** a `chat()` loop is provided for simple interactive usage inside the notebook.

**Key Functions (where they live)**
- **Index build & text normalization:** in [chatbot.ipynb](chatbot.ipynb) cells titled "STEP 12: BUILD THE RETRIEVAL INDEX" and helpers `normalize_text()`, `canonicalize_text()`.
- **Scoring & response:** `score_candidates()`, `should_fallback()`, and `chatbot_response_enhanced()` are implemented in "STEP 13: DEFINE THE CHATBOT RESPONSE FUNCTIONS".
- **Benchmark & inspection:** `run_benchmark()`, `show_match_details()` and related tests are in later cells.

**How to use**
- Open [chatbot.ipynb](chatbot.ipynb) and run cells sequentially. After the index and functions are built, you can:
  - Call `chatbot_response_enhanced("Your question")` to get a reply (string).
  - Call `chatbot_response_enhanced("Your question", include_debug=True)` to get `(answer, debug_info)` with confidence and scoring breakdown.
  - Run `run_benchmark()` to see curated-case accuracy.
  - Run `chat()` in a notebook cell for an interactive loop.

**Security & Performance Notes**
- **Kaggle token:** The notebook currently sets `os.environ['KAGGLE_API_TOKEN']` with a hardcoded value. Do not commit secrets. Replace that block with a secure approach (use a local `kaggle.json` or set `KAGGLE_API_TOKEN` as an environment variable) or remove it if you already have `data/dialogs.txt`.
- **Training cost:** training the seq2seq model with TensorFlow can be slow on CPU and may need a GPU for reasonable speed. For this small dataset the retrieval approach is much faster and often more accurate.
- **Determinism:** some steps (SVD, model training) use randomness; set seeds if reproducible runs are required.

**Troubleshooting**
- If cells fail loading `dialogs.txt`, ensure `data/dialogs.txt` exists and the working directory is the project root.
- If the final assertion in the notebook fails (benchmark mismatch), use `show_match_details(prompt)` to inspect scoring and normalization for that case.

**Next steps / Improvements**
- Replace the hardcoded Kaggle auth with a secure credential flow.
- Expand the dialog dataset to cover more intents for broader coverage.
- Add persisted serialization for the TF-IDF vectorizers and SVD so the index can be loaded without rebuilding.
- Consider switching to a transformer-based bi-encoder for better semantic retrieval at scale.

If you'd like, I can (a) generate a lightweight script to serve the retrieval bot as an API, (b) save/serialize the index and vectorizers, or (c) remove/secure the Kaggle token in the notebook now.
