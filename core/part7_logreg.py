# Часть 7. Сравнение с линейными моделями
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from part1_data import X_train, y_train, X_val, y_val


def loo_logreg(X, y, gamma_grid, seed=4):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n = len(X)
    accs = np.zeros(len(gamma_grid))
    for gi, gamma in enumerate(gamma_grid):
        C = 1.0 / gamma
        correct = 0
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False  # исключаем объект i
            clf = LogisticRegression(C=C, penalty='l2', solver='lbfgs', max_iter=1000, random_state=seed)
            clf.fit(X[mask], y[mask])
            pred = clf.predict(X[i:i + 1])[0]
            if pred == y[i]:
                correct += 1
        accs[gi] = correct / n
    return accs


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    Xtr = X_train.values
    Xv = X_val.values

    # сетка gamma: от слабой к сильной регуляризации (C от 1000 до 0.001)
    gamma_grid = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    loo_accs = loo_logreg(Xtr, y_train, gamma_grid, seed=4)
    best_gamma = gamma_grid[np.argmax(loo_accs)]
    print("LOO accuracy по gamma:")
    for g, a in zip(gamma_grid, loo_accs):
        print(f"  gamma={g:8.3f} (C={1/g:9.3f}): LOO-acc={a:.4f}")
    print(f"Лучшее gamma = {best_gamma}")

    # обучение с лучшим gamma и оценка на валидации
    clf = LogisticRegression(C=1.0 / best_gamma, penalty='l2', solver='lbfgs', max_iter=1000, random_state=4)
    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xv)
    lr_acc = accuracy_score(y_val, y_pred)
    lr_f1 = f1_score(y_val, y_pred)
    print(f"\n[LogReg L2, gamma={best_gamma}] acc={lr_acc:.4f}, f1={lr_f1:.4f}")

    # вклад признаков: коэффициенты модели
    coefs = clf.coef_[0]
    top_pos = np.argsort(coefs)[-5:][::-1]
    top_neg = np.argsort(coefs)[:5]
    print("\nТоп-5 признаков с положительным вкладом (живучесть):")
    for i in top_pos:
        print(f"   {X_train.columns[i]:25s} w={coefs[i]:+.3f}")
    print("Топ-5 признаков с отрицательным вкладом (смертность):")
    for i in top_neg:
        print(f"   {X_train.columns[i]:25s} w={coefs[i]:+.3f}")

    # график LOO по gamma
    plt.figure(figsize=(8, 4))
    plt.semilogx(gamma_grid, loo_accs, marker='o')
    plt.axvline(best_gamma, color='red', linestyle='--', label=f'best gamma = {best_gamma:g}')
    plt.xlabel('gamma (сила L2-регуляризации)')
    plt.ylabel('LOO accuracy')
    plt.title('Подбор силы L2-регуляризации (gamma) по LOO, LogisticRegression')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/logreg_loo.png", dpi=120)
    plt.close()

    with open("results/part7_results.json", "w") as f:
        json.dump({
            "gamma_grid": gamma_grid.tolist(),
            "loo_accs": loo_accs.tolist(),
            "best_gamma": float(best_gamma),
            "val": {"acc": lr_acc, "f1": lr_f1},
            "top_positive": [(X_train.columns[i], float(coefs[i])) for i in top_pos],
            "top_negative": [(X_train.columns[i], float(coefs[i])) for i in top_neg],
        }, f, indent=2, ensure_ascii=False)
    print("\nГрафик: figures/logreg_loo.png")
    print("Результаты сохранены в results/part7_results.json")
