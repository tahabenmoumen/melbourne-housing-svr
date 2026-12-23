import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR


NUM = ["Rooms", "Distance", "Bedroom2", "Bathroom", "Car", "Lattitude",
       "Longtitude", "Propertycount"]
CAT = ["Type", "Regionname"]
COLS_KMEANS = [0, 1, 3, 4, 8]
COMMUN = {"C": 500000, "gamma": 0.1, "epsilon": 100000}
GRILLE = ParameterGrid({"C": [50000, 100000, 500000],
                       "gamma": [0.01, 0.1, "scale"],
                       "epsilon": [25000, 50000, 100000]})


def preparer(train, validation):
    preparation = ColumnTransformer([
        ("numeriques", Pipeline([
            ("imputation", SimpleImputer(strategy="median")),
            ("standardisation", StandardScaler())]), NUM),
        ("terrain", Pipeline([
            ("imputation", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p)),
            ("standardisation", StandardScaler())]), ["Landsize"]),
        ("categories", Pipeline([
            ("imputation", SimpleImputer(strategy="most_frequent")),
            ("encodage", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)
    ])
    x = preparation.fit_transform(train)
    xv = preparation.transform(validation)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    groupes = kmeans.fit_predict(x[:, COLS_KMEANS])
    groupes_v = kmeans.predict(xv[:, COLS_KMEANS])

    # L'identifiant de K-Means est arbitraire : on classe les centres par nombre de pieces.
    ordre = np.argsort(kmeans.cluster_centers_[:, 0])
    correspondance = np.argsort(ordre)
    assert np.all(np.diff(kmeans.cluster_centers_[ordre, 0]) > 0)
    return x, xv, correspondance[groupes], correspondance[groupes_v], kmeans.cluster_centers_[ordre]


def rmse(y, y_pred):
    return float(np.sqrt(mean_squared_error(y, y_pred)))


def maj_score(t, v, yt, yv, params):
    modele = SVR(kernel="rbf", cache_size=256, **params)
    modele.fit(t, yt)
    return rmse(yv, modele.predict(v))


def mettre_a_jour(y, pred):
    return {"R2": float(r2_score(y, pred)), "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": rmse(y, pred), "MAPE": float(mean_absolute_percentage_error(y, pred)*100)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--projet", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--emplois", type=int, default=3)
    args = parser.parse_args()
    data = pd.read_csv(args.projet / "data/raw/Melbourne_housing_FULL.csv")
    data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    data = data.drop_duplicates(ignore_index=True).dropna(subset=["Price"])
    groupes = (data["Suburb"].str.strip().str.lower() + " | " +
               data["Address"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True))
    data.loc[data["Landsize"] < 0, "Landsize"] = np.nan

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    it, iv = next(split.split(data, groups=groupes))
    train, test = data.iloc[it], data.iloc[iv]
    groupes_train = groupes.iloc[it]
    y = train["Price"].to_numpy()
    assert len(train) == 21809 and len(test) == 5438
    assert not set(groupes_train).intersection(groupes.iloc[iv])
    ref = pd.read_csv(args.projet / "data/processed/y_train.csv")["Price"].to_numpy()
    assert np.array_equal(y, ref)

    plans = []
    for no, (i, j) in enumerate(GroupKFold(n_splits=3).split(train, y, groupes_train), 1):
        assert not set(groupes_train.iloc[i]).intersection(groupes_train.iloc[j])
        x, xv, c, cv, centres = preparer(train.iloc[i], train.iloc[j])
        print(f"Pli {no}: train {np.bincount(c)}, validation {np.bincount(cv)}", flush=True)
        assert set(c) == set(cv) == {0, 1, 2}
        for k in range(3):
            plans.append((no, k, x[c == k], xv[cv == k], y[i][c == k], y[j][cv == k]))

    scores = np.empty((3, 3, len(GRILLE)))
    with Parallel(n_jobs=args.emplois, prefer="threads", batch_size=1) as parallel:
        for no, k, x, xv, yt, yv in sorted(plans, key=lambda p: (p[1], p[0])):
            scores[no - 1, k] = parallel(delayed(maj_score)(x, xv, yt, yv, g) for g in GRILLE)
            print(f"CV terminee : cluster {k}, pli {no}, {len(GRILLE)} reglages", flush=True)
    moyennes = scores.mean(axis=0)
    solutions = []
    idx_commun = list(GRILLE).index(COMMUN)
    for k in range(3):
        idx = int(moyennes[k].argmin())
        solutions.append({"cluster": k, "parametres": GRILLE[idx],
                          "RMSE_CV": float(moyennes[k, idx]),
                          "RMSE_CV_reglages_communs": float(moyennes[k, idx_commun])})

    x, xv, c, cv, centres = preparer(train, test.drop(columns="Price"))
    # Les reglages sont figes avant le calcul des erreurs sur le Test.
    y_reference_test = pd.read_csv(args.projet / "data/processed/y_test.csv")["Price"].to_numpy()
    yv = test["Price"].to_numpy()
    assert np.array_equal(yv, y_reference_test)
    print("Reglages figes. Evaluation finale exploratoire.", flush=True)
    pd_global = SVR(kernel="rbf", cache_size=256, **COMMUN).fit(x, y).predict(xv)
    pd_commun = np.full(len(yv), np.nan)
    pd_local = np.full(len(yv), np.nan)
    for k in range(3):
        masque_train = c == k
        masque_test = cv == k
        assert masque_train.any() and masque_test.any()
        pd_commun[masque_test] = SVR(kernel="rbf", cache_size=256, **COMMUN).fit(
            x[masque_train], y[masque_train]).predict(xv[masque_test])
        pd_local[masque_test] = SVR(kernel="rbf", cache_size=256, **solutions[k]["parametres"]).fit(
            x[masque_train], y[masque_train]).predict(xv[masque_test])
        solutions[k]["n_train"] = int(masque_train.sum())
        solutions[k]["n_test"] = int(masque_test.sum())

    assert np.isfinite(pd_local).all() and np.isfinite(pd_commun).all()
    resultat = {"groupes": solutions, "test": {
        "SVR global optimise": mettre_a_jour(yv, pd_global),
        "K-Means + SVR reglages communs": mettre_a_jour(yv, pd_commun),
        "K-Means + SVR optimises localement": mettre_a_jour(yv, pd_local)
    }}
    assert abs(resultat["test"]["SVR global optimise"]["RMSE"] - 306360.01) < 0.05
    assert abs(resultat["test"]["K-Means + SVR reglages communs"]["RMSE"] - 307517.37) < 0.05
    args.sortie.write_text(json.dumps(resultat, indent=2), encoding="utf-8")
    print(json.dumps(resultat, indent=2), flush=True)


if __name__ == "__main__":
    main()
