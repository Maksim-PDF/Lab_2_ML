# Часть 5. Метод потенциальных функций
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from part3_parzen import KERNELS  # те же ядра, что и в окне Парзена

# 1. potential_classify с фиксированным h
def potential_classify(X_train, y_train, X_test, h, kernel='epanechnikov', charges=None):
    """
    Метод потенциальных функций (potential functions / parzen windows with charges).
    X_train — (n_train, d), y_train — (n_train,), X_test — (n_test, d),
    h — фиксированная ширина, kernel — имя ядра, charges — «заряды» объектов
    (по умолчанию все равны 1).
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test,  dtype=float)
    y_train = np.asarray(y_train)
    if charges is None:
        charges = np.ones(len(X_train))
    K = KERNELS[kernel]

    y_pred = np.zeros(len(X_test), dtype=int)
    for i, x in enumerate(X_test):
        d = np.sqrt(((X_train - x)**2).sum(axis=1))
        w = charges * K(d / h)
        s1 = w[y_train == 1].sum()  # суммарный потенциал класса 1
        s0 = w[y_train == 0].sum()  # суммарный потенциал класса 0
        y_pred[i] = 1 if s1 >= s0 else 0
    return y_pred


# 2. LOO-подбор ширины окна h (аналогично loo_parzen_fixed из части 3)
def loo_potential(X, y, h_grid, kernel='epanechnikov'):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :])**2).sum(axis=2))
    np.fill_diagonal(D, np.inf)  # исключаем «сам себя» (LOO)
    K = KERNELS[kernel]
    accs = np.zeros(len(h_grid))
    for hi, h in enumerate(h_grid):
        correct = 0
        for i in range(n):
            w = K(D[i] / h)  # все заряды равны 1
            pred = 1 if w[y == 1].sum() >= w[y == 0].sum() else 0
            if pred == y[i]:
                correct += 1
        accs[hi] = correct / n
    return accs


if __name__ == "__main__":
    import json
    import matplotlib.pyplot as plt
    from part1_data import X_train, y_train, X_val, y_val
    from part2_knn import kNN
    from part3_parzen import parzen_classify

    # (A) LOO-подбор фиксированного h для метода потенциальных функций
    h_grid = np.linspace(0.05, 1.3, 20)  # диапазон из варианта: 0.05..h_max=1.3
    acc_h = loo_potential(X_train.values, y_train, h_grid, kernel='epanechnikov')
    best_h_pot = h_grid[np.argmax(acc_h)]
    print(f"[potential] Лучшее h = {best_h_pot:.3f}, LOO-acc = {acc_h.max():.4f}")

    # (B) Сравнение с kNN (k=15, distance) и aNN (k=14) на валидационной выборке
    y_pred_pot = potential_classify(X_train.values, y_train, X_val.values, h=best_h_pot, kernel='epanechnikov')
    pot_acc = accuracy_score(y_val, y_pred_pot)
    pot_f1 = f1_score(y_val, y_pred_pot)

    # эталоны для kNN/aNN — гиперпараметры из частей 2 и 3
    y_pred_knn = kNN(X_train.values, y_train, X_val.values, k=15, weights='distance', q=0.5)
    y_pred_ann = parzen_classify(X_train.values, y_train, X_val.values, mode='variable', k=14)

    print(f"[potential h={best_h_pot:.2f}] acc={pot_acc:.4f}, f1={pot_f1:.4f}")
    print(f"[kNN k=15 distance]  acc={accuracy_score(y_val, y_pred_knn):.4f}, f1={f1_score(y_val, y_pred_knn):.4f}")
    print(f"[aNN k=14]           acc={accuracy_score(y_val, y_pred_ann):.4f}, f1={f1_score(y_val, y_pred_ann):.4f}")

    # (C) Оценка влияния h на качество: accuracy и f1 на валидации по сетке h
    val_accs, val_f1s = [], []
    for h in h_grid:
        yp = potential_classify(X_train.values, y_train, X_val.values, h=h, kernel='epanechnikov')
        val_accs.append(accuracy_score(y_val, yp))
        val_f1s.append(f1_score(y_val, yp))
    val_accs = np.array(val_accs); val_f1s = np.array(val_f1s)

    plt.figure(figsize=(8, 4))
    plt.plot(h_grid, val_accs, marker='o', label='accuracy (val)')
    plt.plot(h_grid, val_f1s, marker='s', label='f1 (val)')
    plt.axvline(best_h_pot, color='red', linestyle='--', label=f'best h = {best_h_pot:.2f}')
    plt.title('Метод потенциальных функций: влияние ширины окна h (ядро epanechnikov)')
    plt.xlabel('Ширина окна h')
    plt.ylabel('Метрика качества')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/potential_h.png", dpi=120)
    plt.close()

    with open("results/part5_results.json", "w") as f:
        json.dump({
            "h_grid": h_grid.tolist(),
            "loo_acc_h": acc_h.tolist(),
            "best_h": float(best_h_pot),
            "val_acc_curve": val_accs.tolist(),
            "val_f1_curve": val_f1s.tolist(),
            "potential": {"acc": pot_acc, "f1": pot_f1},
            "knn": {"acc": accuracy_score(y_val, y_pred_knn), "f1": f1_score(y_val, y_pred_knn)},
            "ann": {"acc": accuracy_score(y_val, y_pred_ann), "f1": f1_score(y_val, y_pred_ann)},
        }, f, indent=2)
    print("\nГрафик: figures/potential_h.png")
    print("Результаты сохранены в results/part5_results.json")
