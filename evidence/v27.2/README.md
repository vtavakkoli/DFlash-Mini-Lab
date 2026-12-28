# V27.2 audited pilot evidence

Source: completed Qwen3.5-2B FP32 pilot, NVIDIA A30, Torch 2.10.0+cu128, Transformers 5.16.1, seed 2701. This is a single-hardware pilot, not independent confirmation. The archive pseudonymizes prompts and removes private paths while preserving the original output token IDs, timings, group labels and metrics needed by the audit.

| File | Content |
|---|---|
| `pilot_audit_inputs.zip` | Anonymized audit inputs; includes oracle, FastEval, generation, long-form and verification profiles |
| `audit_pilot.py` | Standard-library independent audit of IDs, EOS, accounting and intervals |
| `pilot_summary.csv` | Per-suite aggregate timings, speedups, accuracy and token accounting |
| `pilot_comparisons.csv` | Descriptive paired cluster bootstrap intervals |
| `pilot_sources.csv` | Proposal-source costs and acceptance |
| `pilot_profile.csv` | Profile coverage by route, width and context |

```bash
python evidence/v27.2/audit_pilot.py evidence/v27.2/pilot_audit_inputs.zip --out audit-reproduced/v27.2
python scripts/check_evidence.py
```

All 558 supported method/request pairs (including oracle) match sequential reference IDs; 2,010 profile rows pass. Actual requests comprise 50 FastEval, 10 generation, 4 long-form cases (7,191 reference IDs). The 15.818× perfect oracle and 7.613× partial checkpoint oracle are not actual proposal acceleration. Actual hybrid speedups are 1.048×, 1.058× and 1.105× vs raw cached greedy. Fixed-width lookup is faster on generation and long-form. Full independent confirmation and external engine comparisons remain pending. The archive is not the full original logs or checkpoint.
