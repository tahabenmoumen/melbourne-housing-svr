from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR


def main():
    dossier = Path(__file__).resolve().parents[1]
    data = pd.read_csv(dossier / "data/raw/Melbourne_housing_FULL.csv")
    data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    data = data.drop_duplicates(ignore_index=True).dropna(subset=["Price"])

    groupes = (data["Suburb"].str.strip().str.lower() + " | "
               + data["Address"].str.strip().str.lower()
               .str.replace(r"\s+", " ", regex=True))

    data.loc[data["Landsize"] < 0, "Landsize"] = np.nan
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    indices_train, indices_test = next(split.split(data, groups=groupes))
    train = data.iloc[indices_train]
    groupes_train = groupes.iloc[indices_train]
    y_train = train["Price"]

    prix_reference = pd.read_csv(dossier / "data/processed/y_train.csv")["Price"]
    if len(train) != 21809 or not np.array_equal(y_train, prix_reference):
        raise ValueError("Le Train ne correspond pas au split deja valide.")
    if set(groupes_train) & set(groupes.iloc[indices_test]):
        raise ValueError("Le split partage des adresses entre Train et Test.")

    numeriques = ["Rooms", "Distance", "Bedroom2", "Bathroom", "Car",
                  "Lattitude", "Longtitude", "Propertycount"]
    categories = ["Type", "Regionname"]
    X_train = train[numeriques + ["Landsize"] + categories]

    preparation = ColumnTransformer([
        ("numeriques", Pipeline([
            ("imputation", SimpleImputer(strategy="median")),
            ("standardisation", StandardScaler())
        ]), numeriques),
        ("terrain", Pipeline([
            ("imputation", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p)),
            ("standardisation", StandardScaler())
        ]), ["Landsize"]),
        ("categories", Pipeline([
            ("imputation", SimpleImputer(strategy="most_frequent")),
            ("encodage", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), categories)
    ])

    pipeline = Pipeline([
        ("preparation", preparation),
        ("svr", SVR(kernel="rbf", cache_size=400))
    ])
    parametres = {
        "svr__C": [50000, 100000, 500000],
        "svr__gamma": [0.01, 0.1, "scale"],
        "svr__epsilon": [25000, 50000, 100000]
    }

    cv = GroupKFold(n_splits=3)
    for pli, (apprentissage, validation) in enumerate(
        cv.split(X_train, y_train, groupes_train), start=1
    ):
        communs = (set(groupes_train.iloc[apprentissage])
                   & set(groupes_train.iloc[validation]))
        if communs:
            raise ValueError("Des adresses sont partagees dans un pli.")
        print(f"Pli {pli} : {len(apprentissage)} train, {len(validation)} validation, "
              f"{len(communs)} adresse commune.", flush=True)

    recherche = GridSearchCV(
        pipeline, parametres, cv=cv, scoring="neg_root_mean_squared_error",
        n_jobs=2, pre_dispatch=2, verbose=1, error_score="raise"
    )
    recherche.fit(X_train, y_train, groups=groupes_train)

    initial = {"svr__C": 100000, "svr__gamma": "scale", "svr__epsilon": 50000}
    resultats = recherche.cv_results_
    indice_initial = resultats["params"].index(initial)
    rmse_initial = -resultats["mean_test_score"][indice_initial]
    rmse_optimise = -recherche.best_score_
    meilleur = recherche.best_params_

    print("\nResultats de validation croisee sur le Train")
    print(f"Train : {len(train)} biens")
    print(f"Combinaisons testees : {len(resultats['params'])}")
    print(f"C = {meilleur['svr__C']}")
    print(f"Gamma = {meilleur['svr__gamma']}")
    print(f"Epsilon = {meilleur['svr__epsilon']} AUD")
    print(f"RMSE moyen initial : {rmse_initial:.2f} AUD")
    print(f"RMSE moyen optimise : {rmse_optimise:.2f} AUD")
    print(f"Ecart de RMSE : {rmse_initial - rmse_optimise:.2f} AUD")
    print("Le jeu de test n'a pas ete evalue.")


if __name__ == "__main__":
    main()
