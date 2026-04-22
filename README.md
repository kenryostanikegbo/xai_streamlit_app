# Adversarial IDS Streamlit App

This repository is a self-contained Streamlit deployment package for the adversarial network intrusion detection demo. It includes the application code, trained models, preprocessing cache, runtime policy files, and the dataset used by the app for sample selection.

The app auto-discovers its local `models`, `cache`, `results`, and `data` folders, so it can run on Streamlit Community Cloud without any Google Drive path assumptions.

## Repository contents

- `streamlit_app.py`: default Streamlit Community Cloud entrypoint
- `app.py`: main application implementation
- `models/`: base, fallback, and proxy models
- `cache/`: prepared preprocessing objects
- `results/`: runtime policy and detection metadata
- `data/`: dataset used for interactive sample selection
- `.streamlit/config.toml`: Streamlit runtime configuration

## Streamlit Community Cloud deployment

1. Push this folder to a GitHub repository.
2. Open Streamlit Community Cloud and create a new app from that repository.
3. Use `streamlit_app.py` as the main file.
4. Leave the Python version at the value in `runtime.txt`.
5. Deploy.

## Local run

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Alternative container deployment

The included `Dockerfile` allows the same bundle to be deployed to Render, Railway, Fly.io, or any other container-capable host.
