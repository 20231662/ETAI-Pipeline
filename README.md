# Miguel Fernandes 20231662
# Week 2 - 
This week, we forked the baseline repository, set up an isolated Python virtual environment, and ran the initial predictive pipeline. We configured, executed, and troubleshooted two distinct models—Logistic Regression and a Decision Tree—saving their evaluation metrics and fairness tables to compare performance and analyze potential bias.

Accuracy & Overfitting: Logistic Regression (LR) is stable, with 0.679 train accuracy and 0.678 test accuracy. The Decision Tree (DT) overfits, scoring 0.829 on training but dropping to 0.626 on the test set.   
F1-Score: LR achieved a higher overall f1-score of 0.67, while DT only reached 0.61.   
Fairness & Data: Both models show the data needs cleaning, as the fairness tables list messy, duplicated race categories for e.g. "African-American" and "african-american". 

Logistic Regression is the better model right now. Although the Decision Tree performs better on the training data, it memorizes the data (overfitting) and performs worse on new, unseen data. Logistic Regression is much more stable and reliable for predictions.


# Week 3 - 
During Week 3, we completely overhauled our approach, moving away from a naive setup to build a robust, diagnostic-driven predictive pipeline. Our first major collaborative task was engineering an automated diagnostics module to systematically investigate the data before applying any transformations. We implemented statistical tests using Cramér's V to distinguish whether missing data occurred completely at random (MCAR) or followed a predictable pattern (MNAR). Alongside this, we enforced strict domain rules to detect hidden invalid values and built a two-way check to catch both exact row duplicates and repeated identifiers. Backing these automated checks with exploratory data analysis, we used variance inflation factors and correlation matrices to prove mathematical redundancies, allowing us to safely drop three overlapping columns without losing signal. 
To ensure this new logic scales and remains flexible, we centralized all variables, imputation strategies, and domain rules into our YAML configuration, eliminating brittle hardcoded values across our scripts. This configuration now directly feeds into our leak-safe preprocessing pipeline, where we completely discarded the destructive method of dropping nulls in favor of mechanism-aligned imputation. Crucially, for columns where data was missing not at random (MNAR), we preserved the predictive signal of that absence by generating explicit indicators to flag the missingness.

The transition from last week's iteration to the current results shows clear progress in data hygiene, yet it exposes structural flaws in the model's predictive fairness and minority class detection. Data cleaning was successfully implemented, consolidating the messy and duplicated race categories (e.g., "African-American" and "african-american") into a unified demographic format. Consequently, the test accuracy slightly decreased from 0.678 to 0.657, and the overall F1-score dropped from 0.67 to 0.65. This is a realistic reflection of the corrected data distribution rather than a failure. 

The Logistic Regression model remains stable, maintaining a narrow gap of +0.019 between training and test sets, confirming it is not overfitting. However, two critical issues persist: the model is failing to identify actual reoffenders, evidenced by a poor recall of 0.48 for class 1, and it exhibits severe racial bias. Even though our model's False Positive Rate is generally lower than the original COMPAS score, African-Americans still face double the risk of being falsely predicted to reoffend (FPR = 0.28) compared to Caucasians (FPR = 0.14).

# Week 4 -

Logistic Regression - By integrating robust scaling and a 5-fold stratified cross-validation, this model achieved a mean validation accuracy of 67.2%. Its most remarkable achievement is the near-zero train-validation gap of +0.003, proving exceptional stability and resistance to overfitting. Furthermore, it pushed the FPR for African-Americans down to 26%, making it a highly equitable and reliable asset for our pipeline.   

Decision Tree - This non-linear approach struggled significantly, dropping the mean validation accuracy to just 61.2% while expanding the train-validation gap to 0.083. The model heavily overfit the training data and reversed our previous fairness gains, pushing the FPR for African-Americans back up to a problematic 35%. It was ultimately refit on all 5771 development rows, but the out-of-fold metrics clearly indicate poor generalizability.   

Random Forest - While this complex ensemble model reached a high training accuracy of 73.3%, its validation accuracy fell to 64.8%, resulting in a severe gap of 0.085. This indicates that despite its capacity to learn complex data patterns, it fails to generalize well to unseen records. Additionally, it failed to resolve the ethical issues seen in the single tree, maintaining an unacceptable 35% FPR for African-Americans.   

The logistic regression model with cross-validation is the most robust choice. It offers the best collaborative baseline by combining extreme mathematical stability (gap of 0.003) with the most equitable real-world outcomes (26% African-American FPR). 

# Week 5/6 - 

Nested Cross-Validation & Hyperparameter TuningImplementing nested cross-validation with Optuna hyperparameter tuning successfully addressed the Random Forest model's previous failure to generalize. The tuning procedure evaluated 30 trials to find the optimal constraints, fundamentally shifting the model's performance profile.   
-Overfitting Resolved: The gap between training and validation accuracy shrank dramatically from 0.085 to just +0.009. The model achieved a mean training score of 0.690 and a validation score of 0.681.   
-Robust Generalization: The nested cross-validation design provided a highly honest estimate of performance, showing an optimism of only +0.001 between the inner tuning selection (0.682) and the outer validation folds (0.681).   
-Optimal Hyperparameters: The grid settled on a max_depth of 22, max_features of 0.5, and a strict min_samples_leaf of 42, successfully preventing the deep trees from memorizing outlier records.   Fairness & Recall Adjustments: The False Positive Rate (FPR) for African-Americans dropped from 35% to 30%. Simultaneously, the model improved its ability to detect actual reoffenders, raising class 1 recall to 0.57 and achieving a macro F1-score of 0.67.   

While this tuned Random Forest mathematically surpasses the previous iterations with a 68.1% validation accuracy, treating it as the definitive final model requires critical scrutiny. The Logistic Regression model from Week 4 still holds a superior fairness profile with a 26% African-American FPR, compared to this ensemble's 30%. The marginal accuracy gain of +0.9% over Logistic Regression does not necessarily justify the degradation in equity. The selection of the final production model must weigh this slight predictive edge against the concrete ethical cost of a higher false positive risk for minority demographics.

# Week 7/8
The run utilized an XGBoost classifier with a target encoder and a robust scaler for preprocessing, alongside feature selection via a VoteSelector. Before tuning, the model achieved a mean ROC-AUC of 0.721 across five stratified folds, exhibiting a train-validation gap of +0.027. After hyperparameter tuning using 30 Optuna trials in a nested CV setup, the model's honest ROC-AUC improved slightly to 0.725. More importantly, the train-validation gap shrank significantly to just +0.005, indicating that the tuning process successfully reduced overfitting. 

During this tuning phase, the select__min_votes threshold was optimized to 1. In the final refit on all 5,771 development rows, the model aggressively pruned the feature space, keeping only 2 out of 10 features: numeric__age and numeric__priors_count. Regarding fairness, the out-of-fold predictions still show a notable disparity in False Positive Rates (FPR) across racial groups, with an FPR of 0.31 for African-Americans compared to 0.17 for Caucasians and 0.18 for Hispanics. While this indicates a continuing racial bias, it is a substantial improvement over the original COMPAS score, which had an FPR of 0.45 for African-Americans and 0.23 for Caucasians.

# Week 9

For the "Beyond COMPAS" activity I chose Option A and ran the pipeline on the Adult income dataset (`python main.py config_adult.yaml`, while `python main.py` still runs COMPAS). The new problem has its own config, cleaning rules and output folder (`results_adult`), with `income_over_50k` as the target and `sex` as the audited attribute. Running it exposed three COMPAS-specific assumptions. First, `main.py` was hard-wired to `config.yaml`, so it now accepts the config as an argument. Second, the cleaning step only fixed the columns listed in `canonical_categories`, so the `?` placeholders stayed as text; it now checks every text column, and the cleaned data shows the expected 379, 381 and 86 missing values in `workclass`, `occupation` and `native_country`. Third, the fairness report depended on COMPAS's own `score_text` column, so it now compares against COMPAS only when that column exists.

The model utilized XGBoost with a target encoder, a robust scaler and the VoteSelector. Without tuning, it achieved a mean ROC-AUC of 0.913, an accuracy of 0.864 and an F1 of 0.686 across five stratified folds, well above the no-model floor (ROC-AUC of 0.500). After tuning with 30 Optuna trials in a nested CV setup, the honest scores were 0.910, 0.861 and 0.678, so all three target scores (0.90, 0.855 and 0.66) were reached in the same run. Tuning did not improve the result: the default hyperparameters were already close to the optimum, the best trials differed by about 0.001 while the fold standard deviation was 0.016, and the optimism check was -0.001, meaning the tuning score matched the honest one. The only effect was a smaller train-validation gap (+0.015 instead of +0.026).

Feature selection kept 8 of the 36 features: `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `marital_status`, `occupation` and `relationship`. None of the 25 anonymous `v` columns was kept, which suggests they carry no useful signal. Regarding fairness, the out-of-fold false positive rate was 0.02 for women and 0.09 for men. Even though `sex` is not a feature, `relationship` and `marital_status` may act as proxies for it, so the disparity cannot be attributed to the model alone. The hardest assumption to find was the silent one in the cleaning step, since the `?` values looked like a normal category and raised no error; only the missing-value count check revealed it.

# Week 10

This week the numeric imputer became a setting of the pipeline (`numeric_strategy` in `config.yaml`), with the options median, mean, KNN, iterative (MICE) and random forest (missForest). All of them learn from the features only, never from the target, so they run unchanged in cross-validation and on new data. The numeric columns are now scaled first and imputed afterwards, so distance-based imputers compare columns on one scale. With the median, the COMPAS run still reproduces the previous result (ROC-AUC 0.721 ± 0.013), which confirms the change did not break anything. I then compared the imputers with the same XGBoost model, the same folds and no tuning: KNN reached 0.717, MICE 0.721 and random forest 0.721. The corrected paired test found no significant difference against the median (p around 0.08 for KNN, 0.9 for MICE and 0.7 for random forest), and none of them won in more than two folds. This makes sense, since the five numeric columns say little about each other, so a model-based imputer has no extra information to use. I kept the median because it is the simplest and fastest option and performs just as well.

For deployment, `main.py` now saves the final fitted pipeline to `models/model.joblib` (the path is set in `output.model_path`, and the Adult config uses its own file so the two models do not overwrite each other). A new script, `predict.py`, loads it and predicts a CSV without training: `python predict.py data/compas_new_people.csv predictions.csv` (add `--config config_adult.yaml` for the Adult model). The script applies the same cleaning as in training but never drops duplicates, so every input row gets an answer. The output has one row per input row with the `id`, the probability of the positive class and the 0/1 prediction at 0.5: 20 rows for the COMPAS file and 2,000 for `adult_new.csv`. Unseen categories and placeholder values such as `"?"` do not break the prediction, because the encoders tolerate new categories and the saved imputer fills the gaps.

# Week 11

This week I added an `AnomalyScore` step to the pipeline, placed after the preprocessor and before feature selection. It fits an Isolation Forest or a Local Outlier Factor on the training rows of each fold and appends one column, `anomaly_score`, so it also scores new people at prediction time. It is switched on with the `anomaly` section of `config.yaml` (`none` by default).

I ran the pipeline three times with the same settings, changing only the anomaly method. Without the score the ROC-AUC was 0.721, with Isolation Forest 0.714 and with LOF 0.715. The score did not help: the differences are small and not significant (p around 0.27 for Isolation Forest and 0.09 for LOF), but both point in the same negative direction. The feature selection discarded `anomaly_score` in both runs and kept only `age` and `priors_count`, and the train-validation gap grew from +0.027 to +0.034 and +0.036, which suggests the extra column only added noise. A likely reason is that what makes someone unusual, many priors at a young age, is already captured by the two features the model uses. Predictions still return 20 rows for the COMPAS file, since the saved pipeline already contains the fitted detector.

# Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline
├── config.yaml             # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning + train/test split
│   ├── model.py             # model construction
│   ├── evaluate.py         # accuracy metrics + fairness check
│   └── results.py          # saves each run's report to disk
├── results/                # created automatically -- one file per run (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, loads and preprocesses the data, trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises. 
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.
