import csv
import json
import sys

from pyspark.ml import Pipeline
from pyspark.ml.classification import DecisionTreeClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, Window, functions as F

CSV = "data/diabetes.csv"
SEED = 42
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
# In this dataset a 0 for these columns is physically impossible (a living patient has glucose > 0),
# so a 0 means "not recorded". Pregnancies = 0 and Outcome = 0 are genuine values.
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
LABEL = "Outcome"


def header(title):
    print(f"\n========== {title} ==========", flush=True)


spark = (SparkSession.builder.appName("DiabetesPredictionMLlib").master("local[4]")
         .config("spark.sql.shuffle.partitions", "8").getOrCreate())
sc = spark.sparkContext
sc.setLogLevel("WARN")
summary = {}


def step(desc):
    sc.setJobDescription(desc)


def mark_missing(df):
    """Turn impossible zeros into NULL. No statistics are learned here, so it is safe to apply before the split."""
    for c in ZERO_MEANS_MISSING:
        df = df.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c)))
    return df


# ------------------------------------------------------------------ Tasks 1-2
header("Tasks 1-2: load the Pima Indians Diabetes dataset into a DataFrame")
step("Load dataset")
raw = spark.read.option("header", True).option("inferSchema", True).csv(CSV)
df = raw.select(*[F.col(c).cast("double").alias(c) for c in FEATURES + [LABEL]])
df.printSchema()
n = df.count()
print(f"Rows: {n}   Columns: {len(df.columns)}")
df.show(5)

# ------------------------------------------------------------------ Task 3
header("Task 3a: missing or invalid values")
step("Data quality checks")
q = df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in df.columns],
           *[F.sum((F.col(c) == 0).cast("int")).alias(f"zero_{c}") for c in ZERO_MEANS_MISSING]).first().asDict()
print(f"Literal NULLs in the file: {sum(v for k, v in q.items() if k.startswith('null_'))}")
print("\nImpossible zeros (physically impossible, so they really mean 'not recorded'):")
for c in ZERO_MEANS_MISSING:
    print(f"  {c:<15}{q['zero_' + c]:>5}  ({q['zero_' + c] / n:.1%})")
print(f"\nDuplicate rows: {n - df.dropDuplicates().count()}")
print("\nSummary statistics before cleaning (look at the minimum of the columns above: it is 0):")
df.select(*ZERO_MEANS_MISSING).summary("min", "50%", "max").show()

header("Task 3b: handle missing values")
data = mark_missing(df).withColumn("id", F.monotonically_increasing_id())
print("Zeros replaced by NULL. They are filled with the MEDIAN of each column, using an Imputer stage inside")
print("the pipeline. The median is robust to outliers (Insulin is heavily skewed). Because the Imputer is part")
print("of the pipeline, it learns the medians from the TRAINING rows only, so no test information leaks in.")
step("Count missing after marking")
data.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in ZERO_MEANS_MISSING]).show()

header("Task 3c: input features and target class")
print("Input features (8):", ", ".join(FEATURES))
print(f"Target class: {LABEL}  (1 = diabetic, 0 = not diabetic)")
step("Class distribution")
dist = {int(r[LABEL]): r["count"] for r in data.groupBy(LABEL).count().collect()}
print(f"Class counts: not diabetic = {dist[0]}, diabetic = {dist[1]}  ({dist[1] / n:.1%} positive)")

# ------------------------------------------------------------------ Task 6
header("Task 6: split into training and testing subsets (80/20, stratified)")
print("Within each class the rows are shuffled with a fixed seed and the first 80% go to training, so both subsets")
print("keep the same diabetic/non-diabetic ratio and the split is exactly 80/20.")
ranked = (data.withColumn("rn", F.row_number().over(Window.partitionBy(LABEL).orderBy(F.rand(SEED))))
          .withColumn("cnt", F.count("*").over(Window.partitionBy(LABEL))))
train = ranked.filter(F.col("rn") <= F.round(F.col("cnt") * 0.8)).drop("rn", "cnt").repartition(4).cache()
step("Split sizes")
n_tr = train.count()
test = data.join(train.select("id"), "id", "left_anti").cache()
n_te = test.count()
tr_pos, te_pos = train.filter(F.col(LABEL) == 1).count(), test.filter(F.col(LABEL) == 1).count()
print(f"Training rows: {n_tr}  (diabetic {tr_pos / n_tr:.1%})")
print(f"Testing rows:  {n_te}  (diabetic {te_pos / n_te:.1%})")
print(f"Training partitions (units of parallel work): {train.rdd.getNumPartitions()}")
summary.update(rows=n, train_rows=n_tr, test_rows=n_te)

# ------------------------------------------------------------------ Tasks 3d, 4, 5
header("Tasks 3d, 4, 5: the machine learning pipeline and the three classifiers")
IMPUTED = [f + "_imp" if f in ZERO_MEANS_MISSING else f for f in FEATURES]


def make_pipeline(classifier):
    return Pipeline(stages=[
        Imputer(strategy="median", inputCols=ZERO_MEANS_MISSING, outputCols=[c + "_imp" for c in ZERO_MEANS_MISSING]),
        VectorAssembler(inputCols=IMPUTED, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
        classifier,
    ])


models = {
    "Logistic Regression": LogisticRegression(labelCol=LABEL, featuresCol="features", maxIter=100),
    "Decision Tree": DecisionTreeClassifier(labelCol=LABEL, featuresCol="features", maxDepth=5, seed=SEED),
    "Random Forest": RandomForestClassifier(labelCol=LABEL, featuresCol="features", numTrees=100, maxDepth=5, seed=SEED),
}
print("Pipeline stages:  Imputer (median)  ->  VectorAssembler  ->  StandardScaler  ->  classifier")
print("(Data loading and the zero-to-NULL step were done above, on the DataFrame.)")
for name, clf in models.items():
    print(f"  {name:<20}{type(clf).__name__}  {({p.name: v for p, v in clf.extractParamMap().items() if p.name in ('maxIter', 'maxDepth', 'numTrees')})}")


def evaluate(pred):
    out = {}
    for key, metric in [("accuracy", "accuracy"), ("precision", "weightedPrecision"), ("recall", "weightedRecall"), ("f1", "f1")]:
        out[key] = MulticlassClassificationEvaluator(labelCol=LABEL, metricName=metric).evaluate(pred)
    for key, metric in [("precision_pos", "precisionByLabel"), ("recall_pos", "recallByLabel"), ("f1_pos", "fMeasureByLabel")]:
        out[key] = MulticlassClassificationEvaluator(labelCol=LABEL, metricName=metric, metricLabel=1.0).evaluate(pred)
    # AUC is computed from the probability column. The default rawPrediction column of a decision tree holds raw leaf
    # class COUNTS, which rank patients by how many positives a leaf has rather than by the fraction, and understate trees.
    out["auc"] = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="probability", metricName="areaUnderROC").evaluate(pred)
    return out


# ------------------------------------------------------------------ Tasks 7, 8
header("Tasks 7-8: train and evaluate all three models on the test set")
results, fitted, preds = {}, {}, {}
for name, clf in models.items():
    step(f"Train {name} pipeline")
    pm = make_pipeline(clf).fit(train)
    step(f"Evaluate {name}")
    pred = pm.transform(test).cache()
    fitted[name], preds[name] = pm, pred
    results[name] = evaluate(pred)
    print(f"\n--- {name} ---   confusion matrix (rows = actual, columns = predicted):")
    pred.groupBy(LABEL).pivot("prediction", [0.0, 1.0]).count().na.fill(0).orderBy(LABEL).show()

print("5-fold cross-validation on the TRAINING data (weighted F1). This is a second opinion that does not")
print("depend on the one lucky or unlucky test split. The imputer and scaler are refit inside every fold.")
for name, clf in models.items():
    step(f"Cross-validate {name}")
    cv = CrossValidator(estimator=make_pipeline(clf), estimatorParamMaps=ParamGridBuilder().build(),
                        evaluator=MulticlassClassificationEvaluator(labelCol=LABEL, metricName="f1"),
                        numFolds=5, seed=SEED, parallelism=2).fit(train)
    results[name]["cv_f1"] = cv.avgMetrics[0]
    print(f"  {name:<20}{cv.avgMetrics[0]:.4f}")

# ------------------------------------------------------------------ Task 8 table
header("Task 8: performance comparison table (test set)")
cols = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
        ("precision_pos", "Prec(diab)"), ("recall_pos", "Rec(diab)"), ("f1_pos", "F1(diab)"), ("auc", "AUC"), ("cv_f1", "CV F1")]
print(f"{'Model':<21}" + "".join(f"{h:>11}" for _, h in cols))
for name, r in results.items():
    print(f"{name:<21}" + "".join(f"{r[k]:>11.4f}" for k, _ in cols))
print("\nPrecision, Recall and F1 are class-weighted averages (what Spark reports by default; weighted recall equals")
print("accuracy). The (diab) columns are for the diabetic class alone, which matters most in screening: recall")
print("is the share of truly diabetic patients that the model catches.")
with open("output/model_comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Model"] + [h for _, h in cols])
    for name, r in results.items():
        w.writerow([name] + [round(r[k], 4) for k, _ in cols])

# ------------------------------------------------------------------ Task 9
header("Task 9: best-performing model")
best_name = max(results, key=lambda m: (round(results[m]["f1"], 6), results[m]["auc"]))
print(f"Best on the test set (highest weighted F1, AUC as tie-break): {best_name}")
best_cv = max(results, key=lambda m: results[m]["cv_f1"])
print(f"Best by cross-validation:                                     {best_cv}")
if best_cv != best_name:
    print("The two views disagree, so the models are close: with only ~150 test patients a difference of a point or two")
    print("can be luck. Both are reported rather than hiding one.")
best = fitted[best_name]
summary.update(best_model=best_name, best_by_cv=best_cv, results=results)

header("What the models learned: feature importance")
lr = fitted["Logistic Regression"].stages[-1]
print("Logistic Regression coefficients (on standardized features; positive pushes towards 'diabetic'):")
for f, c in sorted(zip(FEATURES, lr.coefficients.toArray()), key=lambda x: -abs(x[1])):
    print(f"  {f:<26}{c:>8.3f}")
for name in ("Decision Tree", "Random Forest"):
    imp = fitted[name].stages[-1].featureImportances.toArray()
    print(f"\n{name} feature importance (share of the splitting power):")
    for f, v in sorted(zip(FEATURES, imp), key=lambda x: -x[1]):
        print(f"  {f:<26}{v:>8.3f}")

# ------------------------------------------------------------------ Task 10
header(f"Task 10: predict the diabetes status of new patients with the {best_name} pipeline")
new_rows = [  # invented records for demonstration; 0 = not measured
    ("A", 2, 92, 70, 22, 85, 24.5, 0.250, 26),
    ("B", 6, 168, 88, 35, 0, 38.2, 0.780, 52),
    ("C", 0, 105, 64, 20, 0, 27.0, 0.300, 23),
    ("D", 9, 150, 90, 30, 210, 34.1, 0.950, 58),
    ("E", 3, 125, 78, 28, 120, 31.0, 0.450, 40),
]
new_raw = spark.createDataFrame(
    [tuple(float(x) if i else x for i, x in enumerate(r)) for r in new_rows], ["Patient"] + FEATURES)
new_df = mark_missing(new_raw)
step("Task 10: predict new patients")
scored = (best.transform(new_df)
          .withColumn("P_diabetic", F.round(vector_to_array("probability")[1], 3))
          .withColumn("Prediction", F.when(F.col("prediction") == 1, "Diabetic").otherwise("Not diabetic"))
          .select("Patient", "Prediction", "P_diabetic"))
out = new_raw.join(scored, "Patient").orderBy("Patient")
out.show(truncate=False)
print("These five records are invented for the demonstration. Insulin = 0 for B and C means 'not measured';")
print("the pipeline fills it with the training median, exactly as it did for the training data.")
summary["new_patients"] = [[r.Patient, r.Prediction, r.P_diabetic] for r in out.collect()]

# ------------------------------------------------------------------ export for independent checking
with open("output/split_train_ids.csv", "w") as f:
    f.write("id\n" + "\n".join(str(r["id"]) for r in train.select("id").orderBy("id").collect()) + "\n")
rows = {}
for name, pred in preds.items():
    for r in pred.select("id", LABEL, "prediction", vector_to_array("probability")[1].alias("p1")).collect():
        rows.setdefault(r["id"], {"id": r["id"], "Outcome": int(r[LABEL])})[name] = (int(r["prediction"]), r["p1"])
with open("output/test_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "Outcome"] + [f"{m}_{s}" for m in models for s in ("pred", "prob")])
    for i in sorted(rows):
        w.writerow([i, rows[i]["Outcome"]] + [x for m in models for x in (rows[i][m][0], round(rows[i][m][1], 6))])
json.dump(summary, open("output/summary.json", "w"), indent=1)

if "--keep-ui" in sys.argv:
    print(f"\nSpark UI: {sc.uiWebUrl}  (press Enter to exit)", flush=True)
    try:
        input()
    except EOFError:
        pass
spark.stop()
