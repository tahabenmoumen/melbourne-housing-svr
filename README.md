# Melbourne Housing — K-Means and Support Vector Regression

A Python data science project comparing a global Support Vector Regression (SVR) model with SVR models trained separately on K-Means housing clusters.

## Methodology

- Exploratory data analysis and preprocessing.
- Grouped train/test split by property address to avoid overlap.
- SVR hyperparameter tuning via grouped cross-validation.
- K-Means segmentation and cluster-specific SVR models.

## Setup

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Obtain the Melbourne housing dataset separately from the [public source file](https://github.com/erkansirin78/datasets/blob/master/Melbourne_housing_FULL.csv). Save it as `data/raw/Melbourne_housing_FULL.csv` (create the folder if necessary). The dataset and generated outputs are not included.

Run the scripts from the repository root in this order:

```bash
python src/data_analysis.py
python src/cleaning.py
python src/preprocessing.py
python src/svr_global.py
python src/svr_optimisation.py
python src/kmeans.py
python src/svr_clusters.py
python src/evaluation.py
```

Close each displayed figure to continue execution. Grid search and silhouette scoring may take some time.

For the additional local SVR tuning experiment:

```bash
python experience_svr_local/svr_optimisation_locale.py --sortie experience_svr_local/resultats.json --emplois 2
```

## Results

The grouped split contains 21,809 training observations and 5,438 test observations, with no shared property addresses. The best observed held-out test R² was 0.7516 for locally tuned SVRs; the improvement over the optimized global SVR was marginal.
