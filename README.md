# Titanic Survival Analysis

Explores who survived the Titanic and predicts survival with scikit-learn. The analysis starts from a question: did first-class men help women and children less than men in other classes did?

## Results

| Model | Hold-out accuracy | 5-fold accuracy |
| --- | ---: | ---: |
| **XGBoost** | **0.855** | **0.837** |
| Random forest | 0.832 | 0.811 |
| Logistic regression | 0.816 | 0.797 |

My best Kaggle score is **0.779**. XGBoost did better in validation but did not improve that score, possibly because the dataset is so small.

## Approach

- **Exploration:** compares survival by class, age and sex, including men against women and children in first and third class.
- **Features:** class, age, sex, fare, and numbers of parents/children and siblings/spouses aboard.
- **Missing ages:** filled with the average age for each class, calculated from training rows only to avoid data leakage.
- **Final model:** XGBoost, trained on all the labelled passengers.

## Run it

```bash
git clone https://github.com/skyaax/TitanicDataset.git
cd TitanicDataset
python -m venv .venv
source .venv/bin/activate
pip install pandas scikit-learn xgboost matplotlib seaborn
python main.py
```

This prints all three models' scores and writes a Kaggle submission file.

## Files

- `Titanic.ipynb`: exploration and first models
- `titanic_analysis/`: data preparation, plots, models and submission code
- `main.py`: runs training and creates the submission
