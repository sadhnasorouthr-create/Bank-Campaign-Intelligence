# Review of the original internship notebook (`sadhna_bank.ipynb`)

The original notebook is kept **unchanged** in `notebooks/sadhna_bank.ipynb`.

## What the notebook did
- Loaded `bank.csv` (11,162 rows x 17 columns), checked shape, `info()`, `describe()`.
- 0 missing values, 0 duplicate rows. Target `deposit`: 5,873 no / 5,289 yes.
- EDA charts (target pie, job counts, balance by job, age histogram, marital, correlation heatmap).
- Dropped `duration`.
- `LabelEncoder` on all 10 object columns (including target).
- Trained Logistic Regression, Decision Tree, Random Forest; accuracy only.
- Reported accuracies: LR 0.632, DT 0.636, RF 0.725.

## Reused in Phase 1
| Original work | Phase 1 |
|---|---|
| Same dataset and target (`deposit`, no/yes -> 0/1) | Kept |
| Dropping `duration` | Kept (it is known only after the call, i.e. leakage) |
| Same three model families | Kept |
| Same 80/20 split ratio | Kept |
| Zero-missing / zero-duplicate checks | Automated in the data quality report |

## What changed, and why
| Original | Phase 1 | Reason |
|---|---|---|
| Different split (or none) per model: first LR had no `random_state`, DT used 32, RF used 24 | One stratified split, `random_state=42`, for all models | Fair comparison; reproducible |
| `LabelEncoder` fitted on the whole dataset before splitting | `OneHotEncoder` inside a `Pipeline`, fitted on training data only | No leakage; no fake ordering for nominal columns |
| LR trained on unscaled data (ConvergenceWarning) | `StandardScaler` on numeric columns, `max_iter=1000` | LR converges properly |
| Accuracy only | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix | As requested |
| Best model picked by looking at test accuracy | Picked by 5-fold CV F1 on the training split; test set only reports | Avoids selecting on the test set |
| Nothing saved | Pipeline + metadata + input schema saved with Joblib | Needed for later phases |

Note: the new numbers (RF test accuracy 0.724) are close to the notebook's 0.725, so the conclusion "Random Forest is best" still holds. Differences come from the different split and encoding, not from changing the models.
