# Healthcare Disease Prediction Using Apache Spark MLlib

Big Data Analytics, Assignment 3. PySpark 4.3.0 (needs Python 3.10+ and Java 17+).

## Files
- `data/diabetes.csv`: Pima Indians Diabetes dataset, 768 patients, 8 medical attributes and the `Outcome` label
- `src/diabetes_mllib.py`: the full pipeline (every task is a labelled section of the output)
- `output/output.txt`: complete program output
- `output/model_comparison.csv`: the performance comparison table; `output/test_predictions.csv`: each model's prediction for every test patient
- `screenshots/`: Spark UI (jobs, a training stage with its parallel tasks, evaluation DAG, pipeline query plan, executors)

## Dataset
Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases): female patients of Pima
Indian heritage, at least 21 years old. Original data on Kaggle (`uciml/pima-indians-diabetes-database`) and the UCI repository.
The copy used here was downloaded from https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv
(768 rows, 268 diabetic = 34.9%).

## How to run
    pip install -r requirements.txt
    python src/diabetes_mllib.py              # add --keep-ui to keep the Spark UI open at http://localhost:4040

## Task 3: preprocessing decisions
- **Missing values.** There are no empty cells, but five columns contain zeros that are physically impossible, so they mean
  "not recorded": Glucose 5, BloodPressure 35, BMI 11, SkinThickness 227 (29.6%), Insulin 374 (48.7%). Pregnancies = 0 is genuine and left alone.
- **Handling.** The zeros become NULL and are filled with the column **median** by a Spark `Imputer`. Median is used because Insulin is heavily
  skewed (median 29, maximum 846). Dropping the rows would have discarded about half the data.
- **No data leakage.** The Imputer and the StandardScaler sit inside the pipeline, so they learn medians, means and standard deviations from the
  **training rows only**, and the test rows are transformed with those values. Learning them from all rows is a common mistake that makes results look better than they are.
- **Features and target.** Inputs: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age. Target: `Outcome` (1 = diabetic).
- **MLlib format.** `VectorAssembler` combines the 8 columns into one vector column, which every MLlib classifier expects.

## Task 4-7: pipeline, models and split
Pipeline: `Imputer (median) -> VectorAssembler -> StandardScaler -> classifier`. Three classifiers: `LogisticRegression` (100 iterations),
`DecisionTreeClassifier` (depth 5) and `RandomForestClassifier` (100 trees, depth 5), all with a fixed seed. Split: **80/20 stratified**:
614 training and 154 testing patients, with the same diabetic share (about 35%) in both.

## Task 8: performance comparison (test set, 154 patients)
| Model | Accuracy | Precision | Recall | F1 | Prec (diabetic) | Rec (diabetic) | F1 (diabetic) | AUC | 5-fold CV F1 |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression **(best)** | 0.7338 | 0.7256 | 0.7338 | 0.7256 | 0.6512 | 0.5185 | 0.5773 | 0.8126 | 0.7647 |
| Decision Tree | 0.7013 | 0.7039 | 0.7013 | 0.7025 | 0.5714 | 0.5926 | 0.5818 | 0.769 | 0.7487 |
| Random Forest | 0.7273 | 0.7201 | 0.7273 | 0.7216 | 0.6304 | 0.537 | 0.58 | 0.7987 | 0.7547 |

Precision, Recall and F1 without a label are class-weighted averages, which is what Spark reports by default (so weighted recall equals accuracy).
The (diabetic) columns look at the diabetic class alone. AUC is the area under the ROC curve; 0.5 is guessing and 1.0 is perfect.
The last column is 5-fold cross-validation on the training data only, a second opinion that does not depend on one particular test split.

## Task 9: best model
**Logistic Regression** is best on both the test set (highest weighted F1) and in cross-validation. Treat the gaps as small: with only 154 test patients, one
or two patients change accuracy by about a percentage point, so the three models are close.

Interpretation:
- About **73% accuracy and AUC 0.8126** is typical for this dataset, which is small and noisy. This is not a flaw in the code.
- **Glucose is the strongest predictor** in all three models, followed by BMI, Age and Pregnancies (see the feature importance section of the output).
- **The weak point is recall for diabetic patients (0.5185 for the best model):** it misses roughly half of the people who are diabetic. For real screening
  that is the error that matters most; the threshold could be lowered to catch more, at the cost of more false alarms.
- This is a coursework model on 768 patients and must not be used to diagnose anyone.

## Task 10: predictions for new patients (Logistic Regression)
Five invented records (Insulin = 0 means not measured, so the pipeline fills it with the training median):

| Patient | Prediction | Probability of diabetes |
|---|---|---|
| A | Not diabetic | 0.039 |
| B | Diabetic | 0.898 |
| C | Not diabetic | 0.061 |
| D | Diabetic | 0.811 |
| E | Not diabetic | 0.287 |

## Task 11: how Spark MLlib supports distributed machine learning
1. **Data is split into partitions.** A DataFrame is divided into partitions that executors process in parallel. Here the training data has 4 partitions
   and a stage runs 4 tasks, as shown in `screenshots/2_random_forest_training_stage_tasks.png`. On a cluster the same code spreads over many machines.
2. **Algorithms are written to work on partitions.** Logistic regression computes the gradient on each partition and the partial results are combined with
   `treeAggregate`, then the driver updates the weights and repeats. Decision trees and forests compute split statistics (histograms of feature values per
   class) on each partition, combine them, and choose the best split. The UI shows these as `treeAggregate` and `collectAsMap at RandomForest.scala` jobs.
   Random forest trees are trained in parallel groups. Only small summaries travel, never the full data.
3. **Pipelines are fitted and applied the same way everywhere.** Transformers such as `VectorAssembler` run partition by partition; estimators such as
   `Imputer` and `StandardScaler` first compute their statistics with a distributed aggregation (the median, mean and standard deviation), then apply them.
   A fitted `PipelineModel` is reusable, so new patients get exactly the training-time preprocessing.
4. **Scalability.** Adding machines adds partitions that work at once, data too big for one computer can be processed, and failed tasks are re-run from lineage.
5. **In this project** the master is `local[4]`: one machine with 4 worker threads, so it demonstrates the mechanism, not a real multi-machine speed-up. The
   dataset (768 rows) is tiny, and on data this size a single-machine library such as scikit-learn would be as good or faster. Distribution pays off at millions of rows.

Note: MLlib's internal training jobs do not register their RDD steps with the Spark UI, so the UI shows "No DAG visualization information" for them. The stage
page (tasks running in parallel) and the DAG of the DataFrame evaluation jobs are included instead.
