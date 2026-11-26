# Persian Emotion Recognition Lab — ParsBERT v2

**Interactive research showcase** of a seven-class Persian emotion classifier, built from a new ParsBERT fine-tuning experiment and a human annotation audit. The original Persian NLP/speech work was completed collaboratively in a university group; this standalone showcase and analysis are a separate follow-up. Credit the original team in the published project description.

This is a **research prototype**, **not** a psychologically reliable classifier. Validation accuracy was approximately 28% (macro-F1 ≈ 0.267), and a single-annotator diagnostic review raised substantial label-quality questions. No claims of 75%+ Persian performance are made from other models' different datasets.

## Quickest path to a working local demo

1. Export the **fine-tuned ParsBERT v2 checkpoint** from Coder using `export_from_coder.py`. It finds `/workspace/Persian_NLP_Coder_Starter/outputs_parsbert_v2/model` and creates `Persian_Emotion_Model_Export.zip`. This does **not** retrain.
2. Download the export ZIP from Jupyter and **place it beside `start_windows.ps1`** in the app folder. The Windows launcher now automatically validates and extracts the checkpoint. No manual unpacking required.
3. On Windows, run `powershell -ExecutionPolicy Bypass -File .\start_windows.ps1` in VS Code PowerShell; or on Linux/macOS run `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`.
4. Visit `http://localhost:8501`; enter Persian text and click **Analyze text**. Run a batch by uploading a UTF-8 CSV with a `text` column.

Run code-only checks using `python -m unittest discover -s tests` (no checkpoint required). A **real end-to-end model smoke test** requires the exported weights and dependencies.

## Files

- `app.py`: text input, actual seven-way inference, batch CSV classification, and research presentation
- `inference.py`: same Persian normalization as the training notebook, tokenizer truncation at 128 subwords, strict checkpoint label mapping
- `export_from_coder.py`: bundle an existing fine-tuned checkpoint + aggregated reports; no training step
- `install_model.py`: validate and automatically install the model ZIP at launch; no manual extraction
- `research/annotation_findings.md`: audit methodology, limits, and preliminary results
- `model/`: model files, **locally only** by default; Git ignores weights

## Deployment / artifact hosting

The fine-tuned model files are hundreds of MB. **Do not commit them directly to standard GitHub Git** (GitHub's per-file limit is 100 MB). This repository's `.gitignore` excludes them. For third-party demos, host the fine-tuned model separately with appropriate licenses and set `PERSIAN_MODEL_ID` to a Hugging Face model repository ID. For a private model repository, configure `HF_TOKEN` as a secret in the deployment provider. You can also set `PERSIAN_MODEL_ID` to a local checkpoint folder.

A purchased domain only routes visitors to the website; a Python-compatible app host is required to serve inference. CPU inference should work but load time and memory needs vary by hosting provider; validate the host resources before sharing with reviewers.

## Model contract

- Input: Persian text, normalized Unicode NFC with Persian yeh/kaf and collapsed whitespace
- Model: `AutoModelForSequenceClassification`, fine-tuned from `HooshvareLab/bert-base-parsbert-uncased`
- Seven outputs: `happiness`, `sadness`, `surprise`, `anger`, `disgust`, `fear`, `neutral` (class index order verified against checkpoint config)
- Input length limit: 128 subword tokens; longer texts are truncated (the interface warns)
- Outputs: softmax scores are **not calibrated emotion probabilities**

## Research / limitations

Our validation audit of **105 deliberately class-balanced examples** found original-label agreement with a Persian-speaking human of **27/105 (25.7%)**, and ParsBERT/human agreement of **35/105 (33.3%)**. These are not independent test scores and do not show a statistically established advantage. Fragmentation was **not annotated**, so sentence-segmentation harm is still a hypothesis. The project should not be used for clinical, screening, employment, or other consequential judgments.

The application is text-only for this first release. Whisper transcription and translation components remain separate historical experiments and are **not** represented as working features of this app.

## Next steps (after shipping)

- Validate one live Persian prediction after extracting your model export
- Run a clean clone with permitted model hosting for an external reviewer
- Add this project to your personal portfolio with the audit and technical limitations linked
- Consider improvements only after these deliverables work
