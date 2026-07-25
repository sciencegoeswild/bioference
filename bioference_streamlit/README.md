# Bioference — desktop Streamlit dashboard

This version implements the fixed desktop dashboard shown in the supplied design while preserving the analytical calculations in `analysis_core.py`.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The dashboard is optimized for desktop widths of 1240 px and above.

## Files

- `streamlit_app.py` — dashboard layout, styling, controls, and visualizations
- `analysis_core.py` — statistical and performance-translation calculations
- `.streamlit/config.toml` — Streamlit theme
- `requirements.txt` — deployment dependencies

## Deployment

Set `streamlit_app.py` as the application entry point in Streamlit Community Cloud.
