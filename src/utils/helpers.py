from sklearn.model_selection import cross_val_score, KFold
from sklearn.neighbors import KNeighborsClassifier


# Functie ce antreneaza si evaluaza un model KNN pentru un numar dat de vecini.
# Utilizeaza validarea incrucisata, cu 10 impartiri pentru a afla acuratetea medie a
# modelului si rata de eroare corespunzatoare.
# Drept parametrii functiei avem: numarul de vecini, obiectul DataFrame cu caracteristici
# si obiectul Series cu coloana ce dorim sa o prezicem
def compute_knn(no_neighbors, features_df, target):
    model = KNeighborsClassifier(n_neighbors=no_neighbors)
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    cv_results = cross_val_score(model, features_df, target, cv=kf, scoring="accuracy")
    cv_score = cv_results.mean()
    error_rate = 1 - cv_score

    return {"k": no_neighbors, "cv_score": cv_score, "error_rate": error_rate}


# Functie ce testeaza si returneaza performantele knn pentru o lista de valori pentru k
def get_knn_results_for_k_range(features_df, target, k_range=range(3, 60, 2)):
    k_evaluation_dicts = []

    for n in k_range:
        output_dict = compute_knn(n, features_df, target)
        k_evaluation_dicts.append(output_dict)

    return k_evaluation_dicts
