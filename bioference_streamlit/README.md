# Bioference

A Streamlit application for translating observed physiological intervention effects into:

- sampling uncertainty;
- mean, SD, and joint noise-likeness;
- expected statistically significant replications;
- estimated population benefit at meaningful thresholds; and
- model-based performance translation.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy

Push the repository to GitHub, connect it to Streamlit Community Cloud, and select `streamlit_app.py` as the entrypoint.

## Scientific note

The current performance translation retains the Kipp cubic speed–oxygen-demand model from the original running-economy implementation. The broader uncertainty and population-benefit framework can be applied to other physiological measures, but performance translation must be adapted to the outcome and use case.
