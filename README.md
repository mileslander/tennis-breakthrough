# Tennis Breakthrough Project Overview

This is an end-to-end supervised machine learning pipeline to predict the next tennis players who will break through into the ATP top 100. It uses a SQLite database to store match, tournament, player, and ranking data sourced from [JeffSackmann/tennis_atp](https://github.com/JeffSackmann/tennis_atp). Predictive variables, or features, are built with database queries and then read by a Python script. The script adds more features, selects the optimal feature set for a logistic regression and random forest model, tunes their hyperparameters, and measures each model's performance on a held-out test set. The results are Macro F1 metrics for logistic regression and random forest.

## Context

Every year, hundreds of players compete on the ATP Challenger and Futures tours hoping to break through onto the ATP tour, a collection of tournaments reserved for only the best of the tennis world. This project uses supervised machine learning to predict which players are most likely to break into the ATP's top 100 within the next year.

**The Challenge:** Only 8 of 3,354 eligible players (0.2%) reached the top 100 in the outcome year, and 94% made no meaningful progress. This is an extreme class imbalance problem requiring careful feature engineering and evaluation.

**The Approach:** This project engineered composite predictive variables from the following areas and used them in hyperparameter-tuned random forest and logistic regression models.

- **Competitive Volume:** Number of matches played, quality of opponent
- **Psychological Toughness:** Average win and loss match length
- **Ranking Trajectory:** Starting ranking, peak ranking, end-of-window ranking, ranking velocity

**Timeline:**

| Window | Dates | Used for |
| --- | --- | --- |
| Feature window | Jan 2011 – Dec 2015 | All features |
| Outcome window | Jan 2016 – Dec 2016 | Best ranking achieved → tier label |

The two windows do not overlap. Players ranked inside the top 150 at any point in the feature window are excluded, so every breakthrough is a genuine rise.

## Key Results

### Model Performance

| Model | Features | CV Macro F1 | Test Macro F1 |
| --- | --- | --- | --- |
| Logistic Regression | 38 | 0.483 | 0.416 |
| Random Forest | 2 | 0.556 | **0.636** |

**Baselines** (same 671-player test set):

| Approach | Test Macro F1 | Breakthrough Recall |
| --- | --- | --- |
| Predict everyone as No Progress | 0.242 | 0.00 |
| Random guess in class proportions (200 seeds) | 0.250 ± 0.014 | — |
| Persistence: predict the tier of the player's Dec-2015 rank (no training) | 0.530 | 0.00 |
| Depth-3 decision tree on Dec-2015 rank only | 0.587 | 1.00 |
| **Tuned Random Forest** | **0.636** | **1.00** |

The Random Forest clearly beats the trivial baselines and the no-training persistence rule (+0.11 Macro F1), and it identifies breakthrough players that persistence cannot. Its lead over a one-feature decision tree (+0.05) is within the noise of a 2-player breakthrough class. The 38-feature Logistic Regression (0.416) does not beat the persistence rule.

- Random Forest performed best, and RFE-CV selected only two features: **end-of-2015 ranking** and **peak 2011–2015 ranking**. Recent ranking alone was more predictive than any of the engineered composite features.
- Both models performed strongly on the No Progress tier (F1 0.97).
- Random Forest found both breakthrough players in the test set (recall 1.00) but with 3 false positives (precision 0.40).
- With only 2 breakthrough players in the test set, a single prediction moves the breakthrough F1, and therefore Macro F1, substantially. Test scores should be read as indicative, not precise.

**Logistic Regression Model Performance**:

| Tier | F1 | Precision | Recall | Sample Size |
| --- | --- | --- | --- | --- |
| No Progress (301+) | 0.97 | 1.00 | 0.95 | 631 |
| Challenger (201-300) | 0.38 | 0.31 | 0.48 | 25 |
| Rising (101-200) | 0.32 | 0.24 | 0.46 | 13 |
| Breakthrough (1-100) | 0.00 | 0.00 | 0.00 | 2 |

**Random Forest Model Performance**:

| Tier | F1 | Precision | Recall | Sample Size |
| --- | --- | --- | --- | --- |
| No Progress (301+) | 0.97 | 0.99 | 0.96 | 631 |
| Challenger (201-300) | 0.50 | 0.40 | 0.68 | 25 |
| Rising (101-200) | 0.50 | 0.47 | 0.54 | 13 |
| Breakthrough (1-100) | 0.57 | 0.40 | 1.00 | 2 |

### Data Leakage Audit

An earlier version of the pipeline reported 0.71 (LR) and 0.80 (RF) test Macro F1, with perfect precision and recall on the breakthrough class. An audit of the time windows found the cause: a `breakthrough` flag computed from **2016** matches (the outcome window) was being passed to the models as a feature. Removing it, along with these fixes, produced the honest scores above:

- The feature and outcome windows shared a boundary date (`BETWEEN` is inclusive), so date filters are now half-open (`>= start AND < end`).
- The "baseline" ranking was the player's best rank in the window rather than their starting rank, which made every ranking-velocity feature zero or negative.
- A median threshold was computed on the full dataset before the train/test split; it is now computed on the training set only.
- `TimeSeriesSplit` was applied to shuffled, non-time-ordered rows; it was replaced with `StratifiedKFold`.

## ETL Pipeline

The source data includes information about each tournament, weekly ranking updates, and the result and relevant statistics of each match played. The primary transformation in the pipeline splits each match into two copies, one from each player's point of view. This significantly simplifies queries for matches won and win rates.

| Table | Records |
| --- | --- |
| Matches (player-perspective) | 415,273 (207,637 matches, ATP + Challenger/qualifying + Futures, 2011–2017) |
| Rankings (weekly) | 915,533 |
| Players | 8,952 |
| Tournaments | 6,424 |

Ranking data was loaded using the source table structure. The full pipeline (`run_scripts.sh`) builds the schema, loads matches and rankings, generates the feature dataset, and trains the models, logging each step to `logs/`.

## Exploratory Data Analysis (EDA)

*The initial exploration below was performed on an earlier, smaller prototype using 2021 data, and motivated the design of the current pipeline.*

EDA found that the dataset had no missing values and the predictive window had a 3.1% breakthrough rate. The initial set of predictive variables, listed below, had a max of 37% and average 16% difference in mean between breakthrough and non-breakthrough players.

Initial predictive variables:

- Overall win rate
- Win rate and count against players ranked 25, 50, and 100 spots higher

These variables represent ceiling and floor skill levels. An unrestricted win rate represents a player's floor. Constrained win rates and counts represent a player's ceiling, for example in a match against a player ranked 100 spots higher.

Box plot analysis showed that each predictive variable had significant or complete overlap between the breakthrough and non-breakthrough players. While the range of the win counts differed slightly, the win rates spanned from 0.0 to 1.0 for non-breakthrough players, making breakthrough players very difficult to distinguish.

Correlation analysis showed 5/7 of these features had less than 0.1 correlation with breakthrough, and five pairs of the ceiling features had greater than 0.85 multicollinearity. This clearly suggested that improved predictive variables were needed, and that the binary breakthrough classification was restricting the features' correlation.

The project was reframed to a 4-tier multiclass system, with the following ranking-based tiers:

- No Progress (301+)
- Challenger (201 - 300)
- Rising (101 - 200)
- Breakthrough (1 - 100)

This better captures the gradient of player development, allowing a model to learn from players at different levels rather than only the very few who reach the top 100.

### Current Feature Set

Several rounds of feature engineering were performed using average match lengths of wins and losses, demographic data, ranking data, match volume, and other data, resulting in 58 candidate features. 26 features have over 0.30 correlation with tier.

On the current dataset, the target reframing and feature engineering together raised the top feature's correlation with the target from 0.08 to 0.59:

| | Binary target (top 100 or not) | 4-tier target |
| --- | --- | --- |
| Best raw feature (wins vs. players ranked 25+ spots higher) | 0.08 | 0.47 |
| Best engineered feature (`peak_performer`) | 0.13 | 0.59 | The feature set is documented in [features.md](./features.md).

## Feature Selection

To select features for a Random Forest (RF) and Logistic Regression (LR) model, recursive feature elimination with cross validation (RFE-CV) was used. This iteratively removes the weakest features, starting with every feature, to find the optimal feature set. Cross validation splits the training set into several smaller folds to train and test, which guards against overly optimistic accuracy due to overfitting. Macro F1 is used because it balances precision and recall and treats all classes equally. With an extreme class imbalance and the focus being on the smallest class, it is important to put equal weight on each class.

RFE-CV selected 38 features for LR and only 2 for RF. The RF result shows that, with this little breakthrough data, two ranking features carry most of the usable signal; the engineered features add little beyond what recent ranking already captures. LR, which can only model linear relationships, kept a much larger set of correlated features to approximate the same information and performed noticeably worse.

## Hyperparameter Tuning

Grid search with 5-fold stratified cross validation was used for both the LR and RF models to optimize the pre-training model settings. This step isn't strictly necessary, as it works best with significantly larger data sets, but it was done to learn the process for future use.

### LR Tuning

Hyperparameter optimization tested regularization strength (C), penalty type, solver, and iteration limit. The best configuration reached a 0.483 cross validation Macro F1, above the 0.416 test Macro F1, suggesting the model is slightly overfit to the training data.

- C: 100
- class weight: balanced
- penalty: l1
- solver: liblinear
- max iter: 1000

### RF Tuning

Hyperparameter optimization tested the following:

- n estimators, the number of decision trees built.
- max depth, the max depth of each tree.
- min samples split, the minimum number of samples a node must have to be split.
- min samples leaf, the minimum number of samples required in each leaf.
- max features, the maximum number of features considered at each split.

The best configuration reached a 0.556 cross validation Macro F1:

- class weight: balanced
- max depth: 20
- max features: sqrt
- min samples leaf: 2
- min samples split: 10
- n estimators: 200

The test Macro F1 (0.636) is higher than the CV score. This is most likely because the test set happens to contain only 2 breakthrough players, both of whom the model found, rather than a sign that the model generalizes better than cross validation suggests.

## Modeling

The limited number of breakthrough players makes this group very difficult to predict. A stratified 80:20 train/test split is used, giving 2,683 training players and 671 test players. Because the split is stratified, the test set mirrors the overall distribution and contains only 2 breakthrough players. Model performance can be measured reliably for the No Progress tier, which makes up the vast majority of the test set, but there is little statistical significance in the breakthrough results. This is an inherent issue with this problem.

Note that the train/test split is across players, not across time: train and test players share the same feature and outcome windows. A temporal holdout (training on earlier cohorts and testing on a later one) is listed under future work.

## Future Work

**Data Expansion**:

- The biggest limitation is the lack of breakthrough examples. Training on multiple rolling cohorts (for example 2011–13 → 2014, 2012–14 → 2015, 2013–15 → 2016) would multiply the number of breakthrough players and allow the most recent cohort to be held out as a true future test set. Changes in the game would have to be accounted for so as not to skew or confuse the model.
- This model only uses ATP (men's tour) data. The equivalent WTA (women's tour) data could easily be added to this model or used to build a separate model.

**Evaluation**:

- Use repeated stratified cross validation to report Macro F1 with a confidence interval rather than a single, noisy test score.

**Prediction Pipelines**:

- Make the training and prediction windows configurable from `run_scripts.sh`.
- Return a breakthrough prediction for a single player, a list of players, players of a certain nationality, or the whole predicted breakthrough class.

**Model Improvements**:

- Add recent-form features (e.g. win rate and ranking change over the last 6–12 months of the feature window) alongside whole-window aggregates.
- Engineer challenger-tier-specific features to improve accuracy near tier boundaries.
- Continue to engineer independent features, for example match stats over time such as 1st serve percentage.
