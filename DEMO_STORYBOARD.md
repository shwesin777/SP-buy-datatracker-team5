# SP-buy Fraud Detection — 10-Minute Presentation & Live Demo Storyboard (Team 5)

**Total Time Budget:** Strictly ≤ 10 minutes (Slides: ~5.5 mins | Live Demo: ~4.0 mins | Buffer: 0.5 mins)

---

## Part 1: Slide Presentation (~5 mins 30 secs)

| Slide | Topic | Speaker | Target Time | Key Points to Cover |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Title, Problem & Team Contributions** | **Shwe Sin** | 0:30 | SP-buy manual fraud rule limitations; team contribution split (e.g., 33% / 33% / 34%). |
| **2** | **EDA Findings & Automated Cleaning** | **Jaime** | 1:15 | Data issues found in `customers`, `orders`, `labels` (missing values, dtype mismatches, class imbalance) & `clean_data.py` fixes. |
| **3** | **Feature Engineering & Model Iteration** | **Ernest** | 1:30 | Engineered features (refund/cancel ratios, 50-day spend velocity); v1 → v2 comparison across Random Forest (Champion), Extra Trees, and HistGradientBoosting. |
| **4** | **AWS Cloud & MLflow Architecture** | **Shwe Sin** | 1:15 | AWS RDS MySQL (`spbuy`), S3 artifact bucket (`spbuy-mlflow-artifacts-team5`), Elastic Beanstalk MLflow server, S3 bucket versioning, `.env` configuration management and temporary AWS credentials. |
| **5** | **End-to-End Automated ETL Pipeline** | **Jaime** | 1:00 | How `batch_pipeline.py` ingests dynamic URLs, validates and cleans data, performs MySQL upsert, combines sampled historical and incoming records, retrains all 3 models, and logs results to AWS MLflow in **63.6 seconds** during supplementary dataset testing (< 3 min limit). |

---

## Part 2: Live Demonstration Walkthrough (~4 mins)

### Scene 1: Live MLflow Dashboard & Champion Model (1:00) — *Lead: Ernest*

1. Open the live AWS MLflow tracking dashboard in the browser (do **not** use screenshots).

   MLflow URL:
   http://spbuy-mlflow-env.eba-yspwy5bb.us-east-1.elasticbeanstalk.com/

2. Filter experiment runs to show v1 vs. v2 model comparisons (F1-score, PR-AUC, ROC-AUC, Precision and Recall).

3. Navigate to the **Model Registry** tab and open `spbuy-fraud-detector`.

4. Show the two registered model versions and the assigned **Champion** alias. Explain the model selection based on evaluation results.

### Scene 2: On-the-Spot Batch ETL & Retraining Execution (2:30) — *Lead: Shwe Sin*

1. Receive the 3 new `*_XXX.csv` batch URLs (`customers_XXX.csv`, `orders_XXX.csv`, `labels_XXX.csv`) from the module tutor during the interview.

2. Run the automated pipeline from the PowerShell terminal:

   ```powershell
   python .\batch_pipeline.py `
     --customers-url "<customers CSV URL>" `
     --orders-url "<orders CSV URL>" `
     --labels-url "<labels CSV URL>" `
     --load-rds `
     --retrain `
     --batch-tag interview
   ```

3. Explain the automated pipeline stages while the pipeline is running:

   - **Extract:** Dynamically download the three CSV files from the provided URLs.
   - **Validate:** Check the expected schema, data types and data integrity.
   - **Transform:** Clean and merge the datasets and generate derived features.
   - **Load:** Insert new records and update existing records in AWS RDS using MySQL upsert.
   - **Retrain:** Combine 10,000 sampled historical records from RDS with incoming batch records, remove duplicate orders and standardise data types before retraining all three models.
   - **Track:** Log updated model parameters and evaluation metrics to AWS MLflow.

4. Explain that historical sampling reduces database transfer and model training overhead while incorporating both historical and incoming data. The entire historical dataset is not used during batch retraining.

5. Show the final execution time displayed in the terminal:

   `Pipeline finished in ...s.`

6. Highlight the verified end-to-end benchmark of **63.6 seconds (1 minute 3.6 seconds)** using the lecturer's supplementary datasets.

   The benchmark includes AWS RDS ingestion, automated model retraining and AWS MLflow experiment logging.

### Scene 3: Verification of Updated MLflow Experiments (0:30) — *Lead: Shwe Sin*

1. Refresh the AWS MLflow dashboard.
2. Show the newly generated experiment runs with the `interview` batch tag.
3. Confirm that the updated evaluation metrics are recorded for all three models.
4. Conclude that the ETL pipeline automatically processes incoming data and retrains the models without manual source code modifications.

---

## Pre-Demonstration Checklist

Complete these checks before the presentation begins:

- [ ] AWS Academy Learner Lab is active.
- [ ] AWS RDS instance (`spbuy`) is Available.
- [ ] AWS-hosted MLflow dashboard is accessible.
- [ ] Latest GitHub `main` branch has been pulled.
- [ ] Local `.env` contains the correct RDS connection settings.
- [ ] MLflow tracking URI points to the AWS Elastic Beanstalk server.
- [ ] Temporary AWS credentials are configured in the PowerShell terminal.
- [ ] All required Python dependencies are installed.
- [ ] MLflow experiments and registered model versions are accessible.
- [ ] PowerShell execution command is prepared for the tutor's new CSV URLs.

---

## Verified ETL Performance Benchmark

| Test | Execution Time |
| :--- | :--- |
| Historical sample retrieval and retraining | 43.7 seconds |
| ETL testing with local MLflow, excluding RDS writes | 31.0 seconds |
| **Complete ETL with AWS RDS and AWS MLflow** | **63.6 seconds** |
| Required maximum execution time | 180 seconds |

The complete AWS-connected pipeline successfully met the three-minute execution requirement on the supplementary test dataset. Execution time may vary depending on the size of the incoming dataset and network conditions.

---

## Time Allocation Summary

| Component | Duration |
| :--- | :--- |
| Slide presentation | 5:30 |
| Live MLflow dashboard and champion model | 1:00 |
| Automated ETL and retraining demonstration | 2:30 |
| Verification of updated MLflow experiments | 0:30 |
| Buffer | 0:30 |
| **Total** | **10:00** |