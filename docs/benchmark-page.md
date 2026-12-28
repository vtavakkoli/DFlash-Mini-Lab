# Research dashboard

[Live dashboard](https://vtavakkoli.github.io/DFlash-Mini-Lab/)

The current site is a static, accessible overview of the V27.2 pilot, generated directly from `evidence/v27.2/pilot_summary.csv` and `pilot_profile.csv`. It separates controlled oracle measurements from actual EOS-aware inference, exposes audited data downloads, and links to the legacy LFM2.5 guides.

```bash
python scripts/check_evidence.py
python scripts/build_site.py --output _site
python -m http.server 8000 --directory _site
```

Pages deploys independently of GPU/CPU experiments. The legacy LFM2.5 workflow is manual-only; its report is downloadable from the workflow's artifacts and no longer overwrites the research dashboard.
