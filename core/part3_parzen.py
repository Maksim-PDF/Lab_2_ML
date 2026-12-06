# Часть 3. aNN (окно Парзена)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

# Ядра
def _epa(r): #r — массив нормированных расстояний (например, (1089,) — расстояния от тестовой точки до всех трейновых).
    return np.where(np.abs(r) <= 1, 1 - r**2, 0.0) # np.where возвращает массив той же формы, где вместо «слишком далёких» (|r| > 0) стоит 0, а вместо близких (|r| ≤ 1) — 1−r²

KERNELS = {
    'epanechnikov': _epa,
    'gaussian':     lambda r: np.exp(-2 * r**2), # lambda r: — это «одноразовая» функция без имени. Эквивалент: def gaussian(r):                                                                                                                     # return np.exp(-2 * r**2)
    'rectangular':  lambda r: (np.abs(r) <= 1).astype(float),
    'triangular':   lambda r: np.where(np.abs(r) <= 1, 1 - np.abs(r), 0.0),
    'quartic':      lambda r: np.where(np.abs(r) <= 1, (1 - r**2)**2, 0.0),
}

# Parzen-классификатор два режима
def parzen_classify(X_train, y_train, X_test, h=None, kernel='epanechnikov', mode='fixed', k=5): # X_train — (1089, 31), X_test — (n, 31), y_train — (1089,)
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test,  dtype=float)
    y_train = np.asarray(y_train)
    K = KERNELS[kernel] # достаём функцию ядра из словаря по имени
    y_pred = np.zeros(len(X_test), dtype=int) # вектор предсказаний, изначально нули

    for i, x in enumerate(X_test): # Цикл по тестовым объектам.
        d = np.sqrt(((X_train - x)**2).sum(axis=1)) # Считаем расстояние от текущего тестового x до всех 1089 трейновых. Результат — массив (1089,). Точь-в-точь как в kNN.

        if mode == 'fixed': # Если фиксированное просто берём заданное окно
            h_i = h
        else:  # 'variable' = aNN
            d_sorted = np.sort(d) # сортируем расстояния по возрастанию
            h_i = d_sorted[k-1] if k <= len(d) else d_sorted[-1]
            h_i = max(h_i, 1e-6)  # защита от нуля
        # То есть для каждой тестовой точки своё окно. В плотной области d_sorted[k-1] маленькое → окно узкое. В разреженной — большое.
        w = K(d / h_i)
        s1 = w[y_train == 1].sum() # булев массив: [False, True, False, True, ...], где True для класса 1. .sum() — суммарный вес всех объектов класса 1.
        s0 = w[y_train == 0].sum() # Тоже самое для 0
        y_pred[i] = 1 if s1 >= s0 else 0
    return y_pred

# LOO для фиксированного h
def loo_parzen_fixed(X, y, h_grid, kernel='epanechnikov'):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :])**2).sum(axis=2))
    np.fill_diagonal(D, np.inf) # исключаем «сам себя» (для LOO)
    K = KERNELS[kernel]
    accs = np.zeros(len(h_grid))
    for hi, h in enumerate(h_grid): # перебираем сетку значений h: 0.05, 0.11, 0.18, ..., 1.3. hi — индекс (0, 1, 2, ...), h — само значение
        correct = 0
        for i in range(n): 
            w = K(D[i] / h) # веса всех объектов относительно объекта i
            pred = 1 if w[y == 1].sum() >= w[y == 0].sum() else 0 # pred — предсказание для объекта i по всем остальным.
            if pred == y[i]: correct += 1 # счётчик правильных.
        accs[hi] = correct / n # accuracy для этого h
    return accs

# LOO для aNN (перебор k)
def loo_parzen_ann(X, y, k_grid, kernel='epanechnikov'):
    X = np.asarray(X, dtype=float); y = np.asarray(y)
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :])**2).sum(axis=2))
    np.fill_diagonal(D, np.inf) # исключаем «сам себя» (для LOO)
    D_sorted = np.sort(D, axis=1)   # D_sorted[i, j] = (j+1)-й сосед i !!!!!!
    K = KERNELS[kernel]
    accs = np.zeros(len(k_grid))
    for ki, k in enumerate(k_grid):
        h_i = D_sorted[:, k-1]      # для каждой точки своё h
        h_i = np.maximum(h_i, 1e-6)
        correct = 0
        for i in range(n):
            w = K(D[i] / h_i[i]) # D[i] / h_i[i] — обычное деление массива на число
            pred = 1 if w[y == 1].sum() >= w[y == 0].sum() else 0
            if pred == y[i]: correct += 1
        accs[ki] = correct / n
    return accs

if __name__ == "__main__":
    import json
    from part1_data import X_train, y_train, X_val, y_val
    from sklearn.metrics import accuracy_score, f1_score

    # Проверка
    # (A) фиксированное h, диапазон 0.05..1.3
    h_grid = np.linspace(0.05, 1.3, 20)
    acc_h = loo_parzen_fixed(X_train.values, y_train, h_grid, kernel='epanechnikov') #массив из 20 accuracy, по одной на каждое h
    best_h = h_grid[np.argmax(acc_h)] #best_h = h_grid[np.argmax(acc_h)]
    print(f"[fixed h] Лучшее h = {best_h:.3f}, LOO-acc = {acc_h.max():.4f}")

    # (B) aNN, перебор k
    k_grid = np.arange(1, 19)
    acc_k = loo_parzen_ann(X_train.values, y_train, k_grid, kernel='epanechnikov')
    best_k_ann = int(k_grid[np.argmax(acc_k)])
    print(f"[aNN]     Лучшее k = {best_k_ann}, LOO-acc = {acc_k.max():.4f}")

    # (C) валидация
    val_res = {}
    for tag, y_pred in [
        ('fixed h', parzen_classify(X_train.values, y_train, X_val.values, h=best_h, mode='fixed')),
        ('aNN',     parzen_classify(X_train.values, y_train, X_val.values, mode='variable', k=best_k_ann)),
    ]:
        val_res[tag] = (accuracy_score(y_val, y_pred), f1_score(y_val, y_pred))
        print(f"[{tag:8s}] acc={val_res[tag][0]:.4f}, "f"f1={val_res[tag][1]:.4f}")

    # (D) визуализация на make_moons, 3 значения h
    X_m, y_m = make_moons(n_samples=300, noise=0.2, random_state=4)
    xx, yy = np.meshgrid(np.linspace(X_m[:,0].min()-0.5, X_m[:,0].max()+0.5, 80), np.linspace(X_m[:,1].min()-0.5, X_m[:,1].max()+0.5, 80))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, h in zip(axes, [0.1, 0.3, 0.6]):
        pred = parzen_classify(X_m, y_m, grid, h=h, mode='fixed')
        Z = pred.reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
        ax.scatter(X_m[y_m==0,0], X_m[y_m==0,1], c='red',  edgecolor='k', label='class 0')
        ax.scatter(X_m[y_m==1,0], X_m[y_m==1,1], c='blue', edgecolor='k', label='class 1')
        ax.set_title(f'h = {h}')
        ax.legend()
    plt.tight_layout()
    plt.savefig("figures/parzen_moons.png", dpi=120)
    plt.close()

    # график LOO-accuracy для фиксированного h и для aNN (k)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h_grid, acc_h, marker='o', color='tab:blue')
    axes[0].set_title('LOO accuracy для фиксированного окна h (ядро epanechnikov)')
    axes[0].set_xlabel('Ширина окна h')
    axes[0].set_ylabel('LOO accuracy')
    axes[0].grid(True)
    axes[0].axvline(best_h, color='red', linestyle='--', label=f'best h = {best_h:.2f}')
    axes[0].legend()
    axes[1].plot(k_grid, acc_k, marker='o', color='tab:green')
    axes[1].set_title('LOO accuracy для aNN (переменное окно)')
    axes[1].set_xlabel('Число соседей k (окно = расстояние до k-го соседа)')
    axes[1].set_ylabel('LOO accuracy')
    axes[1].grid(True)
    axes[1].axvline(best_k_ann, color='red', linestyle='--', label=f'best k = {best_k_ann}')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("figures/parzen_loo.png", dpi=120)
    plt.close()

    with open("results/part3_results.json", "w") as f:
        json.dump({
            "h_grid": h_grid.tolist(),
            "acc_h": acc_h.tolist(),
            "best_h": float(best_h),
            "k_grid": k_grid.tolist(),
            "acc_k": acc_k.tolist(),
            "best_k_ann": best_k_ann,
            "val": val_res,
        }, f, indent=2)
    print("\nГрафики: figures/parzen_moons.png, figures/parzen_loo.png")
    print("Результаты сохранены в results/part3_results.json")
