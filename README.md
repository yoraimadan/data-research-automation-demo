# When cleaning invoice references creates false matches

**Python · pandas · NumPy · SciPy** | Independent portfolio study by Daniela Reyes

A supplier writes `inv 0042` while the ledger records `INV-0042`. Ignoring spaces, case and hyphens can recover a valid link. But what if `INV0042` names a different invoice?

## Result at a glance

| Decision on 600 synthetic cases | Exact | Normalized |
|---|---:|---:|
| Correct link | 345 | 393 |
| Incorrect link | 0 | 12 |
| Route to review | 255 | 195 |

**Recommendation** — Use normalization to propose candidates for review. The gain of 48 correct links comes with 12 incorrect ones in this simulation. [Read the paired analysis](results.md).

## Reproduce

Tested on Python 3.12 with pinned scientific dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
diff results.md output/results.md
```

The script creates two inspectable CSV files and a Markdown summary in `output/`. The seed is 731. No downloads of research data or accounts are needed.

## Study design

- Generate one statement per fictional supplier. An invoice exists with probability 0.80. Independently, reformatted text occurs with probability 0.25 and a separate look-alike invoice with probability 0.12. Every supplier also has a distractor one cent higher.
- Hold supplier and amount fixed in both matching rules. Accept only a unique candidate. Store the known invoice ID separately for scoring and never feed it to the matching logic.
- Score one binary outcome per supplier, a correct automatic link. A wrong link and a referral both score zero, so they are also reported separately. A referral may be the safest action.
- Compare the paired outcomes with a two-sided exact McNemar test on discordant pairs. Resample whole supplier pairs 5,000 times for a percentile interval on the difference. The test addresses correct-link yield, not the cost of a mistake.

These assumptions are deliberately illustrative. The interval describes simulation variability under this model. It cannot predict accuracy or financial returns on customer records. Repeated observations per supplier would require a different sampling design.

Six tests cover reproducibility, supplier and amount boundaries, ambiguous keys, missing references, label leakage and known paired outcomes.

Built with Codex assistance. All data is generated locally. No proprietary code or real supplier information is included.
