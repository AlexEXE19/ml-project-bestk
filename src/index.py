import time
import math

import pandas as pd
import numpy as np 
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler 
import matplotlib.pyplot as plt

from .utils.helpers import compute_knn, get_knn_results_for_k_range


# Datasetul este incarcat din directorul root al proiectului
df = pd.read_csv("winequality-red.csv")
# print(df["quality"].value_counts())

# Creeaza o noua coloana ce va stoca valori binare, 0 pentru calitatea vinului mai mica decat 6 iar 1 pentru restul
df["quality_binary"] = np.where(df["quality"] < 6, 0, 1)

print(df["quality_binary"].value_counts())

# Selecteaza si stocheaza in doua DataFrame-uri diferite, valorile pentru 0 respectiv 1 in functie de numarul acestora
majority_class = df["quality_binary"].value_counts().idxmax()
minority_class = df["quality_binary"].value_counts().idxmin()

majority_df = df[df["quality_binary"] == majority_class]
minority_df = df[df["quality_binary"] == minority_class]

# Elimina un numar de randuri din DataFrame-ul majoritar pentru a deveni egal ca numar de randuri cu cel anterior minoritar
majority_downsampled_df = resample(
    majority_df, replace=False, n_samples=len(minority_df), random_state=42
)

# Concateneaza cele doua DataFrame-uri, amesteca randurile si le reseteaza indexul
balanced_df = (
    pd.concat([majority_downsampled_df, minority_df])
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

# Separa caracteristicile de coloana care va fi prezisa, stocheaza in noi obiecte DataFrame rezultatele
# si scaleaza caracteristicile pentru a avea acelasi impact in procesul de predictie
features_df = balanced_df.drop(["quality", "quality_binary"], axis=1)
scaler = StandardScaler()
features_df = scaler.fit_transform(features_df)
target = balanced_df["quality_binary"]

# Contorizeaza timpul de executie al metodei "Elbow"
start = time.time()

k_evaluation_dicts = get_knn_results_for_k_range(features_df, target)
error_rates = [errts["error_rate"] for errts in k_evaluation_dicts]

# Valoarea pentru k in punctul in care eroarea incepe sa se stabilizeze
# conform observatiei vizuale pe grafic
val_obs = 17
output_dict = compute_knn(val_obs, features_df, target)

# Ploteaza rezultatul
plt.figure(figsize=(10, 6))
plt.plot(range(3, 60, 2), error_rates, marker="o", linestyle="--", color="red")
plt.scatter(val_obs, output_dict["error_rate"], color="green", s=100, label="Elbow k")
plt.xlabel("Numarul de vecini (k)")
plt.ylabel("Rate de eroare")
plt.title("Ratele de eroare raportate la numarul de vecini (Fig4)")

plt.legend()
plt.grid(True)

end = time.time()

# Opreste contorizarea deoarece nu vrem sa luam in calcul timpul petrecut pentru a vizualiza graficul
time1 = end - start

plt.show()

# Porneste o a doua contorizare
start = time.time()

# Afiseaza rezultatele
print("\nUtilizand metoda 'Elbow' am aflat urmatoarele: ")

print(f"K-ul pentru care eroarea se stabilizeaza este: {val_obs}")
print(f"Avand o precizie de: {output_dict['cv_score']*100:.4f}%")

end = time.time()

time2 = end - start

print(f"Implementarea metodei 'Elbow' a durat {time1 + time2:.6f} secunde.")

# Incepe contorizarea timpului de executie pentru metoda 'Diferentei Minime de Eroare'
start = time.time()

k_evaluation_dicts = get_knn_results_for_k_range(features_df, target)

# Preia din lista de dictionare scorurile si erorile
cv_scores = [ked["cv_score"] for ked in k_evaluation_dicts]
error_rates = [errts["error_rate"] for errts in k_evaluation_dicts]

# Stocheaza k-ul cu scorul cel mai mare
best_cv_score = max(k_evaluation_dicts, key=lambda d: d["cv_score"])

best_k = best_cv_score["k"]
smallest_error = best_cv_score["error_rate"]
best_score = best_cv_score["cv_score"]

print("\nUtilizand metoda 'Diferentei Minime de Eroare' am aflat urmatoarele: ")

print(f"K-ul cu scorul cel mai mare este: {best_k}")
print(f"Avand o precizie de: {best_score*100:.4f}%")

# Utilizeaza o anumita toleranta astfel incat se alege k-ul cel mai mic pentru care
# diferenta de eroare fata de k-ul cu scorul cel mai mare este neglijabila
tolerance = 0.005
performant_k = min(
    [
        ked["k"]
        for ked in k_evaluation_dicts
        if ked["error_rate"] < smallest_error + tolerance
    ]
)


print(f"K-ul cel mai performant este: {performant_k}")
output_dict = compute_knn(performant_k, features_df, target)
print(f"Avand o precizie de: {output_dict['cv_score']*100:.4f}%")

end = time.time()

# Opreste si ce de-a doua contorizare si afiseaza timpul total 
time_spent = end - start

print(f"Implementarea metodei 'Diferentei Minime de Eroare' a durat {time_spent:.6f} secunde.")

# Contorizeaza timpul de executie prin metoda euristicii radacinii patrate
start = time.time()

print("\nUtilizand metoda euristicii radacinii patrate am aflat urmatoarele: ")

k = round(math.sqrt(balanced_df.shape[0]))
k -= 1 if k % 2 == 0 else 0

output_dict = compute_knn(k, features_df, target)

print(f"K-ul determinat este: {k}")
print(f"Acand o precizie de: {output_dict['cv_score']*100:.4f}%")

end = time.time()

time_spent = end - start

print(f"Implementarea euristicii radacinii patrate {time_spent:.6f} secunde.")
