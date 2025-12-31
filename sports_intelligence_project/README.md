# MLS Match Outcome Prediction

This project demonstrates how to build a simple machine‑learning pipeline for sports analytics using real match data from **Major League Soccer (MLS)**.  It is designed as a portfolio piece for a data‑science position with Teamworks Intelligence and highlights several skills mentioned in the job description: working with sports data, performing feature engineering and statistical modeling, building predictive models, and communicating insights.

## Project goals

* **Ingest and clean sports data** – Read multiple seasons of MLS match results from CSV files and parse the full‑time score into numeric goal counts.  Handle missing or malformed values and create a tidy DataFrame for modeling.
* **Feature engineering** – Encode categorical attributes such as team names and conference memberships.  Derive a target variable representing match outcomes (home win, draw, away win).
* **Predictive modeling** – Train a `RandomForestClassifier` to predict match results using scikit‑learn.  Split the data into training and test sets, evaluate the model’s accuracy and inspect a classification report.
* **Explain results and next steps** – Summarize the predictive performance and discuss how more sophisticated features (e.g. Elo ratings, recent form, player statistics) could improve accuracy.

## Dataset

The data comes from an open MLS results archive (e.g. [football.csv/MLS results](https://footballcsv.github.io/)).  Each season (1996–2016) is stored in its own directory and contains a `1‑mls.csv` file with the following columns:

| Column    | Description                               |
|-----------|-------------------------------------------|
| `Date`    | Match date                                |
| `Team 1`  | Home team                                 |
| `Team 2`  | Away team                                 |
| `Conf 1`  | Home team’s conference                    |
| `Conf 2`  | Away team’s conference                    |
| `FT`      | Full‑time score in the form `Home–Away`   |

This project reads all available seasons, producing a dataset of **4 ,995** matches.  After dropping rows with missing scores, **4 ,948** matches remain across **21** seasons.

## Methodology

1. **Load data:**  Iterate through each season folder and load `1‑mls.csv` into a single DataFrame.  Add a `season` column to track the year.
2. **Parse scores:**  Split the `FT` column on the hyphen to obtain `home_goals` and `away_goals`.  Remove rows with missing or unparsable scores.
3. **Define outcome:**  Create a categorical `outcome` variable:
   * `HomeWin` if `home_goals > away_goals`
   * `AwayWin` if `home_goals < away_goals`
   * `Draw` otherwise
4. **Encode features:**  Convert team names and conferences into integer labels using `LabelEncoder`.  (In a production setting you could add features like home‑advantage indicators, recent form, or player statistics.)
5. **Model training:**  Split the dataset into training (80%) and testing (20%) sets.  Fit a `RandomForestClassifier` with 200 estimators and evaluate it using accuracy and a detailed classification report.

### Results

Running `predict_mls_outcome.py` produces the following metrics on the test set:

```
Test accuracy: 0.421

Classification report:

              precision    recall  f1-score   support

     AwayWin       0.28      0.27      0.27       263
        Draw       0.27      0.23      0.25       214
     HomeWin       0.54      0.58      0.56       513

    accuracy                           0.42       990
   macro avg       0.36      0.36      0.36       990
weighted avg       0.41      0.42      0.42       990
```

The model correctly predicts about **42%** of match results.  Most of the signal comes from the large bias toward home wins, as evidenced by the higher precision and recall for `HomeWin`.  To improve performance you could:

* Incorporate additional features like team strengths, player statistics, recent match form, venue effects, or Elo ratings.
* Use time‑series cross‑validation to respect the chronological order of matches.
* Explore other algorithms (e.g. gradient boosting, neural networks) and compare their performance.

## How this aligns with Teamworks Intelligence

Teamworks’ Intelligence division uses advanced analytics and machine learning to deliver sport‑specific predictive models and transform raw data into actionable insights.  This mini‑project reflects many of the skills highlighted in the job description:

* **Building end‑to‑end data science solutions** – From ingesting raw CSV files and cleaning data to training and evaluating a predictive model.
* **Statistical modeling & machine learning** – Employing a RandomForest classifier and describing feature engineering choices.  The code could easily be extended to more complex models.
* **Sports domain knowledge** – Using MLS match data and acknowledging contextual factors like home advantage and conference alignment.
* **Communication of insights** – Presenting model accuracy and discussing next steps for improvement, similar to how you would communicate findings to coaches, performance staff, or stakeholders.

## Getting started

1. Clone the repository and install dependencies (requires Python 3.8+):

   ```bash
   pip install -r requirements.txt
   ```

2. Ensure the `MLS/major-league-soccer-master` directory is present in the project root.  You can download it from [football.csv](https://footballcsv.github.io/) if needed.

3. Run the script:

   ```bash
   python sports_intelligence_project/predict_mls_outcome.py
   ```

This will load the data, train the model, and print accuracy and a classification report.

## License

This project is provided for educational purposes and is not affiliated with Major League Soccer or Teamworks.  The MLS dataset is licensed according to the terms described on [footballcsv.github.io](https://footballcsv.github.io/).