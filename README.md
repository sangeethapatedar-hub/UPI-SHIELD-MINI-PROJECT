---
annotations_creators:
- machine-generated
- expert-annotated
language:
- en
- hi
language_creators:
- crowdsourced,datasets
- machine-generated
license: mit
multilinguality:
- multilingual
size_categories:
- 10K<n<100K
task_categories:
- text-classification
task_ids:
- multi-class-classification
- multi-label-classification
pretty_name: "ScamShield: Multilingual Smishing & Social Engineering Corpus"
tags:
- cybersecurity
- scam-detection
- smishing
- social-engineering
- hinglish
- fraud-detection
---

# 🛡️ ScamShield: Multilingual Smishing & Social Engineering Corpus

A production-grade **86,000+ sample** multilingual dataset specifically crafted for detecting SMS phishing (smishing), scam intent, and psychological social engineering manipulation across **English, Hindi (Devanagari), and romanized Hinglish**.

This dataset powers the multi-task frozen model in the open-source **[ScamShield AI](https://github.com/Siddharthrane07/scamshield)** project.

---

## Linux deployment dependencies

The QR decoder uses the `pyzbar` Python package, which requires the native
ZBar shared library on Linux. Install ZBar before installing the Python
requirements:

```sh
sudo apt-get update
sudo apt-get install -y libzbar0
python -m pip install -r requirements.txt -r backend/requirements.txt
```

The root and backend requirements files can be installed together; packages
listed in both files are intentional so either file remains usable on its own.

## Render deployment

The Render service is built from the repository's `Dockerfile`. The image
includes the URLNet checkpoint and preprocessor used by the hybrid URL
classifier. After pushing changes to the connected branch, trigger or wait for
a Render deploy so the service is rebuilt with these assets.

