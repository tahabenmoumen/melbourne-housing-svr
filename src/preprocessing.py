import pandas as pd

from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

print("\n1. Chargement des donnees")

print("Train :", train.shape)
print("Test :", test.shape)

print("\n2. Selection des variables")

variables_numeriques = [
    "Rooms", "Distance", "Bedroom2",
    "Bathroom", "Car", "Landsize",
    "Lattitude", "Longtitude", "Propertycount"
]

variables_categorielles = ["Type", "Regionname"]

variables_kmeans = [
    "Rooms", "Distance", "Bathroom",
    "Car", "Landsize"
]

variables_svr = variables_numeriques + variables_categorielles

print("Variables SVR :", variables_svr)
print("Variables K-Means :", variables_kmeans)

print("\n3. Separation de X et y")

X_train = train[variables_svr].copy()
X_test = test[variables_svr].copy()

y_train = train["Price"]
y_test = test["Price"]

print("X_train :", X_train.shape)
print("X_test :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test :", y_test.shape)

print("\n4. Encodage des variables categorielles")

encodeur = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

train_encode = encodeur.fit_transform(
    X_train[variables_categorielles]
)

test_encode = encodeur.transform(
    X_test[variables_categorielles]
)

colonnes_encodees = encodeur.get_feature_names_out(
    variables_categorielles
)

train_encode = pd.DataFrame(
    train_encode,
    columns=colonnes_encodees,
    index=X_train.index
)

test_encode = pd.DataFrame(
    test_encode,
    columns=colonnes_encodees,
    index=X_test.index
)

print("Categories avant encodage :")
print(X_train[variables_categorielles].head())

print("Colonnes apres encodage :")
print(colonnes_encodees)

print(train_encode.head().to_string(index=False))

print("\n5. Standardisation des variables numeriques")

print("Avant standardisation :")
print(X_train[variables_numeriques].describe().round(2))

scaler = StandardScaler()

X_train[variables_numeriques] = scaler.fit_transform(
    X_train[variables_numeriques]
)

X_test[variables_numeriques] = scaler.transform(
    X_test[variables_numeriques]
)

print("Apres standardisation :")
print(X_train[variables_numeriques].describe().round(2))

print("Moyennes :")
print(X_train[variables_numeriques].mean().round(4))

print("Ecarts-types :")
print(X_train[variables_numeriques].std(ddof=0).round(4))

print("\n6. Preparation des donnees SVR")

X_train = pd.concat(
    [X_train[variables_numeriques], train_encode],
    axis=1
)

X_test = pd.concat(
    [X_test[variables_numeriques], test_encode],
    axis=1
)

print("X_train SVR :", X_train.shape)
print("X_test SVR :", X_test.shape)

print(X_train.head().round(2).to_string(index=False))

print("\n7. Preparation des donnees K-Means")

X_train_kmeans = X_train[variables_kmeans].copy()
X_test_kmeans = X_test[variables_kmeans].copy()

print("X_train K-Means :", X_train_kmeans.shape)
print("X_test K-Means :", X_test_kmeans.shape)

print(X_train_kmeans.head().round(2))

print("\n8. Verification finale")

print("Manquants SVR train :", X_train.isna().sum().sum())
print("Manquants SVR test :", X_test.isna().sum().sum())

print("Manquants K-Means train :",
      X_train_kmeans.isna().sum().sum())

print("Manquants K-Means test :",
      X_test_kmeans.isna().sum().sum())

print("Memes colonnes SVR :",
      X_train.columns.equals(X_test.columns))

print("Memes colonnes K-Means :",
      X_train_kmeans.columns.equals(X_test_kmeans.columns))

print("Price dans SVR :", "Price" in X_train.columns)
print("Price dans K-Means :", "Price" in X_train_kmeans.columns)

print("\n9. Enregistrement des donnees")

X_train.to_csv("data/processed/X_train_svr.csv", index=False)
X_test.to_csv("data/processed/X_test_svr.csv", index=False)

X_train_kmeans.to_csv(
    "data/processed/X_train_kmeans.csv", index=False
)

X_test_kmeans.to_csv(
    "data/processed/X_test_kmeans.csv", index=False
)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("Preparation terminee.")
