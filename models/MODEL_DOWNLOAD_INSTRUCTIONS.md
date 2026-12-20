
# UPIShield MuRIL Model

The trained multilingual MuRIL model is stored in this shared Google Drive
folder because of its size. It contains `model.safetensors` (about 906 MB),
along with the configuration, tokenizer, and label mapping files.

Download:
https://drive.google.com/drive/folders/1zn5S58b6mlrSFeaS0h-kG387x_f3Jn9y?usp=drive_link

For local inference, download all files into
`models/multilingual_scam_model/`. The folder must contain `model.safetensors`,
`config.json`, and `tokenizer.json`.

The Render Docker build downloads this shared folder automatically and checks
the model weights' SHA-256 before building the image. The service uses CPU
inference and is configured for Render's `2c-4g` compute plan; update the
service plan in Render before deploying if it is still on the free plan.
