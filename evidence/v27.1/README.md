# Earlier V27.1 development evidence

Separate EOS-disabled, fixed-length repetition-sensitive screen and oracle diagnostics. The 3.379× legacy hybrid speedup relative to raw greedy (3.102× vs HF greedy) is limited to this highly repetitive workload; do not aggregate it with V27.2 EOS-aware actual generation.

```bash
python evidence/v27.1/audit_results.py evidence/v27.1/legacy_audit_inputs.zip --out audit-reproduced/v27.1
```

The anonymized inputs preserve audited IDs/timing and grouping labels. The audit checks 526 supported method/request pairs. Original hardware runs are not repeated by this script.
