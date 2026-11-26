# Local model folder (not committed)

Extract `Persian_Emotion_Model_Export.zip` into this project root so these paths exist:

- `model/config.json`
- `model/model.safetensors` (or `pytorch_model.bin`)
- `model/tokenizer.json` and tokenizer config files

Do not commit the model files to ordinary GitHub: pretrained weights exceed GitHub's 100 MB file limit. For hosting, use permitted model artifact hosting and set `PERSIAN_MODEL_ID` (and `HF_TOKEN` for a private HF repo). Verify redistributable rights first.
