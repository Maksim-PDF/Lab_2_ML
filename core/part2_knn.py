# Часть 2. kNN классификация
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

# Функция kNN
def kNN(X_train, y_train, X_test, k=5, weights='exponential', q=0.5, p=2):
    
    X_train = np.asarray(X_train, dtype=float) #X_train — матрица (n_train, n_features), например (1089, 31)
    X_test  = np.asarray(X_test,  dtype=float) #Главное отличие np.asarray от стандартной функции np.array() заключается в поведении с памятью
    y_train = np.asarray(y_train)

    y_pred = np.zeros(len(X_test), dtype=int)

    for i, x in enumerate(X_test):
        d = (np.abs(X_train - x) ** p).sum(axis=1) ** (1.0 / p) # Вычитаем растояние по формуле 

        # Берём k ближайших
        idx = np.argsort(d)[:k] # индексы k = 5 ближайших (по возрастанию расстояния). argsort(d) возвращает индексы так, что d[idx] отсортирован по возрастанию
        d_k = d[idx]  # их расстояния
        y_k = y_train[idx] # их классы

        # веса соседей
        if weights == 'uniform':
            w = np.ones(k)
        elif weights == 'distance':
            d_safe = np.where(d_k > 0, d_k, 1.0)  # избегаем 1/0
            w = np.where(d_k > 0, 1.0 / d_safe, 1e12)
        elif weights == 'linear':
            w = (k + 1 - np.arange(1, k + 1)) / k
        elif weights == 'exponential':
            w = q ** (np.arange(1, k + 1) - 1) #arange - возвращает неизменяемый итерируемый объект, целых чисел в заданном диапазоне. от 1 до k + 1

        #взвешенное голосование 
        y_pred[i] = 1 if w[y_k == 1].sum() >= w[y_k == 0].sum() else 0
    return y_pred

# LOO-подбор k
def loo_knn(X, y, k_max=18, weights='exponential', q=0.5, p=2):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n = len(X)

    #Полная матрица растояний n*n
    diff = np.abs(X[:, None, :] - X[None, :, :])
    D = (diff ** p).sum(axis=2) ** (1.0 / p)
    np.fill_diagonal(D, np.inf) # Убираем диагональ

    accs = np.zeros(k_max)
    for k in range(1, k_max + 1):
        correct = 0
        for i in range(n):
            d_i = D[i]                    # расстояния от объекта i до всех
            idx = np.argsort(d_i)[:k]     # k ближайших
            d_k = d_i[idx]
            y_k = y[idx]

            # веса соседей
            if weights == 'uniform':
                w = np.ones(k)
            elif weights == 'distance':
                d_safe = np.where(d_k > 0, d_k, 1.0)  # избегаем 1/0
                w = np.where(d_k > 0, 1.0 / d_safe, 1e12)
            elif weights == 'linear':
                w = (k + 1 - np.arange(1, k + 1)) / k
            elif weights == 'exponential':
                w = q ** (np.arange(1, k + 1) - 1)

            pred = 1 if w[y_k == 1].sum() >= w[y_k == 0].sum() else 0
            if pred == y[i]:
                correct += 1
        accs[k - 1] = correct / n
    return accs  

if __name__ == "__main__":
    import json
    import pandas as pd
    from part1_data import X_train, y_train, X_val, y_val

    # Поиск лучшего k
    loo_accs = loo_knn(X_train.values, y_train, k_max=18, weights='uniform', q=0.5)

    best_k = int(np.argmax(loo_accs) + 1)
    print("\nLOO accuracy по k = 1..18:")
    for k in range(1, 19):
        print(f"  k={k:2d}: {loo_accs[k-1]:.4f}")
    print(f"Лучшее k = {best_k}, LOO-accuracy = {loo_accs[best_k-1]:.4f}")

    #Оценка на на валидационной выборке
    print("\nВалидация (k =", best_k, "):")
    val_res = {}
    for w_type in ['exponential', 'uniform', 'distance']:
        y_pred = kNN(X_train.values, y_train, X_val.values, k=best_k, weights=w_type, q=0.5)
        val_res[w_type] = (accuracy_score(y_val, y_pred), f1_score(y_val, y_pred))
        print(f"  [{w_type:11s}] acc={val_res[w_type][0]:.4f}, "f"f1={val_res[w_type][1]:.4f}")

    # Сравнение с sklearn
    sk_uni = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean', weights='uniform')
    sk_uni.fit(X_train, y_train)
    sk_acc = accuracy_score(y_val, sk_uni.predict(X_val))
    sk_f1 = f1_score(y_val, sk_uni.predict(X_val))
    print(f"sklearn uniform:     acc={sk_acc:.4f}, "
          f"f1={sk_f1:.4f}")

    # сохраняем результаты для отчёта
    with open("results/part2_results.json", "w") as f:
        json.dump({
            "loo_accs": loo_accs.tolist(),
            "best_k": best_k,
            "val": val_res,
            "sklearn": {"acc": sk_acc, "f1": sk_f1},
        }, f, indent=2)
    print("\nРезультаты сохранены в results/part2_results.json")
