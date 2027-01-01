# Titanic Survival Prediction

InternCircle Project 04 (Data Science & AI): First Machine Learning Classifier.
See `project-4-guide.pdf` for the full brief.

## Goal
Predict whether a passenger survived from their class, sex, age and fare. `survived` is the target; `pclass`, `sex`, `age` and `fare` are the features.

## Method
- **Data:** public Titanic dataset, `sns.load_dataset("titanic")`
- **Preprocessing:** missing ages filled with the training-set median; female = 1, male = 0
- **Split:** stratified 80/20, `random_state=42`
- **Baseline:** always predict the most common outcome
- **Model:** `DecisionTreeClassifier(max_depth=4, random_state=42)`
- **Evaluation:** accuracy, precision, recall, F1-score, confusion matrix
- **Overfitting check:** training and test accuracy for `max_depth` 1 to 12

## How to run
Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_pipeline.py     # reproduce charts and metrics
streamlit run app.py           # interactive app
```

## Guide requirements and where to find them
| Guide step | Location |
|---|---|
| Data preparation and split | `src/data_preprocessing.py` |
| Baseline, training, depth test | `src/model_training.py` |
| Accuracy and confusion matrix | `src/model_evaluation.py`, Model Performance tab |
| Overfitting | Overfitting Analysis tab |
| Important features | Feature Importance tab |
| Full walkthrough | `notebooks/titanic_survival_prediction.ipynb` |

## Reading the confusion matrix
- **True negative:** did not survive, predicted did not survive
- **False positive:** did not survive, predicted survived
- **False negative:** survived, predicted did not survive
- **True positive:** survived, predicted survived

## Limitations
- The dataset is small, so the test result is noisy.
- Only four features are used.
- The model shows patterns in this data, not causes of survival.

## Submission
- Notebook: _add link_
- Results and limitations write-up: _add link or paste summary_
