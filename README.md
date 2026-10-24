# Urdu News Generator | Python NLP & Streamlit

A Python project that explores Urdu text processing and statistical news generation through an interactive Streamlit application. It combines a collected news corpus, custom preprocessing, unigram/bigram/trigram language models, and notebook-based evaluation.

Built as an NLP coursework project, this repository demonstrates the complete path from collecting Urdu text to generating articles and headlines from a seed prompt. Models are implemented with Python counters and dictionaries rather than pretrained language-model libraries.

## Features

- **Urdu preprocessing:** Unicode normalization, diacritic removal, noise cleaning, number normalization, whitespace handling, and sentence segmentation.
- **Custom linguistic tools:** punctuation-aware tokenization, suffix-based stemming, and dictionary-based plural/gender normalization.
- **Statistical language models:** unigram, bigram, and trigram models with additive smoothing and generation backoff.
- **Interactive interface:** choose a model, enter an Urdu seed, generate articles or headlines, view word/sentence counts, and download the generated text.
- **Urdu presentation:** right-to-left rendering and a simulated streaming effect for article output.
- **Analysis notebook:** scraping, preprocessing, generation examples, perplexity calculations, and comparison charts.

## Project workflow

```mermaid
flowchart LR
    A[BBC Urdu articles] --> B[Selenium collection]
    B --> C[raw.txt + metadata]
    C --> D[Normalize and clean]
    D --> E[Tokenize, lemmatize, stem]
    E --> F[cleaned.txt]
    F --> G[Unigram / Bigram / Trigram counts]
    G --> H[Seed-based generation]
    H --> I[Streamlit Urdu interface]
    G --> J[Notebook perplexity analysis]
```

## Repository contents

| File | Purpose |
| --- | --- |
| `ui_app.py` | Streamlit application, language models, generation functions, and demo controls. |
| `i23-2634_Assignment1_DS-A.ipynb` | Original coursework notebook containing collection, preprocessing, modeling, outputs, and evaluation. |
| `raw.txt` | Collected Urdu article text, organized in numbered blocks. |
| `cleaned.txt` | Preprocessed training corpus with corresponding article numbers. |
| `metadata.json` | Article titles and publication dates keyed by article number. |
| `Report.pdf` | Original project report. |
| `requirements.txt` | Dependencies for running the application. |
| `requirements-notebook.txt` | Additional dependencies for the notebook and collection workflow. |

## Dataset

The bundled corpus was collected from BBC Urdu. Article identifiers connect the raw text, cleaned text, and metadata.

| Measurement | Bundled corpus |
| --- | ---: |
| Raw article blocks | 300 |
| Cleaned article blocks | 300 |
| Metadata records | 300 |
| Training sequences used by the app | 17,229 |
| Training tokens, including sentence boundary markers | 501,964 |
| Vocabulary, including boundary markers | 14,393 |

Training sequences are nonempty cleaned lines containing more than one whitespace-separated token, following the app's loading logic. The loader adds `[sos]` and `[eos]` around each sequence.

Text files use blocks beginning with `[1]`, `[2]`, and so on. Metadata records have this structure:

```json
{
  "1": {
    "title": "Article title in Urdu",
    "publish_date": "YYYY-MM-DD"
  }
}
```

The notebook writes metadata to `articles_metadata.json` when collection is rerun; the original submitted metadata file in this repository is named `metadata.json`. The collection workflow also produces `article_links.csv`, which is not included in the original submission.

## Run locally

Use Python 3.12 or newer. Python 3.12+ is needed for a nested f-string expression in the original notebook. Install application dependencies in a virtual environment.

### Windows PowerShell

From the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run ui_app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run ui_app.py
```

Open the local URL printed by Streamlit. Run the command from the repository root so the app can find `cleaned.txt`. Model counts are constructed from the bundled corpus when the script runs; no downloaded model weights or API key are required. Dependency ranges are provided for installation convenience and are not a lockfile for the original submission environment.

## Using the app

1. Select **Bigram** or **Trigram (with Backoff)** in the sidebar.
2. Choose **Article (Full Length)** or **Headline (Short)**.
3. Enter an Urdu seed. Articles require **5–8 whitespace-separated words**; headlines require at least **2**.
4. Click **Generate Text**.
5. Read the output and use **Download Generated Text** to save it.

Example article seeds:

```text
پاکستان میں موسم کی تبدیلی
حکومت نے نئی پالیسی کا
کراچی میں بارش کے بعد
```

Example headline seeds:

```text
پاکستان میں
حکومت نے
```

The app also includes quick-demo buttons for articles, headlines, and a short comparison of the two models. See the limitations below before relying on these demo paths.

## Notebook and preprocessing

Install the additional dependencies and launch JupyterLab:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Open `i23-2634_Assignment1_DS-A.ipynb`. The notebook is organized into:

1. **Collection:** Selenium browses six BBC Urdu feeds, collects up to 50 unique article links per feed, and extracts titles, publication dates, and article text.
2. **Normalization and cleaning:** normalize Unicode, remove diacritics, URLs, emails, emoji, and Latin letters; replace digit sequences with `<NUM>`; normalize whitespace and segment sentences.
3. **Linguistic preprocessing:** tokenize punctuation, apply a limited normalization dictionary, and strip selected Urdu suffixes.
4. **Modeling and generation:** build count-based language models and generate seeded Urdu articles and headlines.
5. **Evaluation:** calculate perplexity for raw and cleaned corpora and visualize the comparison.

Running all notebook cells starts live web collection and can overwrite local corpus files. To explore the existing data without collecting again, skip the initial Selenium collection cells and use the bundled files. Collection requires Chrome, a compatible WebDriver/Selenium setup, and internet access. Selectors are tied to the source website's layout and may require maintenance.

## Language modeling

The models estimate probabilities using counts with additive smoothing:

```text
P(w)       = (count(w) + k) / (total_tokens + k * V)
P(w2 | w1) = (count(w1, w2) + k) / (count(w1) + k * V)
P(w3 | w1, w2)
           = (count(w1, w2, w3) + k) / (count(w1, w2) + k * V)
```

`V` is the vocabulary size. `k = 1` corresponds to Laplace/add-one smoothing; the notebook's saved experiments use `k = 0.1`.

During trigram generation, unseen two-token contexts fall back to a bigram continuation when available, then to unigram sampling. The standalone bigram generator uses a random vocabulary token for an unseen context. Candidate sampling is restricted to observed continuations for known contexts, so the generation procedure is not sampling every vocabulary item from the full smoothed distribution.

Article generation continues until at least 200 internal tokens and five end markers have been encountered, or the loop reaches 250 internal tokens. Boundary markers are removed afterward, so the displayed word count may be lower. Headlines grow to at most 14 tokens or stop at an end marker. Output is stochastic and can vary between runs.

## Saved evaluation results

The original notebook contains these perplexity results at **k = 0.1**:

| Model | Raw corpus | Cleaned corpus |
| --- | ---: | ---: |
| Unigram | 1054.39 | 642.78 |
| Bigram | 298.89 | 187.80 |
| Trigram | 682.36 | 475.37 |

These are saved notebook outputs, not a fresh benchmark. Models are evaluated on their own training corpora rather than a held-out test set. The implementation also reuses the cleaned-corpus global vocabulary size for raw-model probability calculations, which limits interpretation of the raw/cleaned comparison. Results demonstrate the submitted experiment and do not establish generalization performance.

## Current limitations

This repository preserves the original submitted implementation.

- Short-context statistical generation can produce repetitive, ungrammatical, or factually incorrect text; outputs are generated samples rather than verified reporting.
- The app displays a smoothing slider, but generation calls currently use the functions' default `k = 1` instead of passing the slider value.
- The three-article and five-headline quick demos currently pass the main input value rather than each listed demo seed. The article demo therefore depends on the main seed satisfying the article word-count rules.
- One headline-output HTML string has a malformed `dir` attribute, which may affect right-to-left rendering in that path.
- The 250-token loop condition is reached before the separate 300-token hard-stop check; sentence and displayed-word targets are not guaranteed.
- Custom stemming and lemmatization are heuristic and limited in coverage. The Urdu-only filtering regex also needs review before treating cleaning as strict script filtering.
- Only the sentence/vocabulary loader is cached in the app; model objects are rebuilt on Streamlit script reruns.
- No automated duplication check prevents generated text from reproducing parts of the training corpus.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `cleaned.txt not found` | Launch Streamlit from the repository root with `cleaned.txt` present. |
| `No module named streamlit` | Install `requirements.txt` with the same Python environment used to run the app. |
| Article seed validation error | Provide 5–8 Urdu words separated by spaces. |
| First launch or rerun takes time | The application builds count tables from the local corpus. |
| Notebook browser collection fails | Check Chrome/WebDriver setup, internet access, and the source site's selectors. |
| Notebook f-string syntax error | Use Python 3.12+ and select that environment as the notebook kernel. |

## Source attribution

The news corpus originates from **BBC Urdu**. This is an independent educational project and is not affiliated with or endorsed by the BBC. Source articles and their processed versions remain subject to their respective rights. This repository does not grant a license to third-party news content; no project-wide license has been added.

## Future improvements

- Add a held-out train/validation/test split and model-specific vocabulary handling.
- Wire the smoothing slider through every generation path and correct demo seed forwarding.
- Improve generation termination, unknown-token handling, and reproducibility.
- Repair strict Urdu filtering and expand linguistic normalization coverage.
- Add model caching, corpus-overlap checks, and automated generation/preprocessing checks.
