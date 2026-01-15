# FAQ Bot (Movie recommender)

This repository contains a Rasa chatbot and a small autoencoder-based recommender training script.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2. Train the recommender model (example):

```bash
python train_model.py --epochs 10 --latent-dim 100 --max-users 1000
```

3. Run the Rasa action server (from project root):

```bash
rasa run actions
```

If `rasa` is not found, ensure you activated the virtual environment.
