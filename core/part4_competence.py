# Часть 4. Профиль компактности и отбор эталонных объектов
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

#1. Профиль компактности
def compactness_profile(X, y, m_max=20): 
    X = np.asarray(X, dtype=float)#X — матрица признаков (1089, 31)
    y = np.asarray(y) #y — метки (1089,)
    n = len(X) #n = 1089

    # Матрица расстояний
    D = np.sqrt(((X[:, None, :] - X[None, :, :])**2).sum(axis=2))
    np.fill_diagonal(D, np.inf) #на диагонали ставим бесконечность. Это чтобы объект не считал сам себя соседом. (В LOO мы исключаем сам объект.)  
    idx = np.argsort(D, axis=1) # Сортируем индексы расстояний. Cортируем каждую строку по возрастанию расстояний. idx[i, 0] = индекс ближайшего соседа персонажа i, idx[i, 1] = второго, и т.д.
    
    pi = np.zeros(m_max)
    for m in range(1, m_max + 1):
        correct = 0
        for i in range(n):
            # Берем m ближайших соседей для объекта i
            neighbors = idx[i, :m]
            # Голосование большинством
            pred = 1 if y[neighbors].sum() > m / 2 else 0
            if pred == y[i]:
                correct += 1
        pi[m - 1] = correct / n
    return pi #массив pi из 20 чисел. pi[0] = точность при m=1, pi[19] = точность при m=20.

#2. Жадное удаление
def greedy_removal_1nn(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n = len(X)
    
    # Матрица расстояний
    D = np.sqrt(((X[:, None, :] - X[None, :, :])**2).sum(axis=2))
    np.fill_diagonal(D, np.inf)
    
    # Изначально все объекты активны
    active = np.ones(n, dtype=bool)
    removed_count = 0
    
    # Считаем начальную LOO accuracy для 1NN
    def calc_loo_acc(active_mask):
        correct = 0
        for i in range(n):
            if not active_mask[i]:
                continue
            # Ищем ближайшего активного соседа
            d_i = D[i].copy()
            d_i[~active_mask] = np.inf # игнорируем удаленные
            nn_idx = np.argmin(d_i)
            if y[nn_idx] == y[i]:
                correct += 1
        return correct / active_mask.sum()

    current_acc = calc_loo_acc(active)
    print(f"Стартовая 1NN LOO accuracy: {current_acc:.4f}, объектов: {n}")
    
# Реализация жадного удаления
    max_remove = int(n * 0.3)
    
    for _ in range(max_remove):
        best_to_remove = -1 # индекс лучшего кандидата на удаление
        best_acc = -1 # лучшее качество после удаления
        
        candidates = np.random.choice(np.where(active)[0], size=min(50, active.sum()), replace=False)
        
        for i in candidates:
            active[i] = False # временно удаляем 
            acc = calc_loo_acc(active) # считаем качество без него
            if acc >= best_acc:
                best_acc = acc # если это лучший вариант, запоминаем
                best_to_remove = i
            active[i] = True # возвращаем то что удалили обратно
            
        # Если удаление не сильно портит, удаляем
        if best_acc >= current_acc - 0.005: # допускаем падение на 0.5%
            active[best_to_remove] = False # удаляем навсегда
            current_acc = best_acc # обновляем текущее качество
            removed_count += 1 # счётчик
        else:
            break # Дальше будет только хуже
    
    print(f"Удалено объектов: {removed_count}, осталось (Omega): {n - removed_count}")
    print(f"Новая 1NN LOO accuracy: {current_acc:.4f}")
    
    return active

if __name__ == "__main__":
    import json
    from part1_data import X_train, y_train

    np.random.seed(4)  # seed варианта для воспроизводимости жадного удаления

    # Считаем и рисуем
    pi = compactness_profile(X_train.values, y_train, m_max=20)
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, 21), pi, marker='o', linestyle='-', color='b')
    plt.title('Профиль компактности Pi(m) для тренировочной выборки')
    plt.xlabel('Число соседей m')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("figures/compactness_profile.png", dpi=120)
    plt.close()
    print("Профиль компактности (первые 5):", pi[:5])

    # Запуск жадного удаления
    active_mask = greedy_removal_1nn(X_train.values, y_train)

    # Сжимаем 31 признак до 2 для рисования
    pca = PCA(n_components=2, random_state=4)
    X_pca = pca.fit_transform(X_train.values)

    plt.figure(figsize=(12, 5))

    # График 1: До удаления
    plt.subplot(1, 2, 1)
    plt.scatter(X_pca[y_train==0, 0], X_pca[y_train==0, 1], c='red', alpha=0.5, label='Мёртвые (0)')
    plt.scatter(X_pca[y_train==1, 0], X_pca[y_train==1, 1], c='blue', alpha=0.5, label='Живые (1)')
    plt.title('Все объекты (n = 1089)')
    plt.xlabel('PCA 1'); plt.ylabel('PCA 2')
    plt.legend()

    # График 2: После удаления (только эталоны)
    plt.subplot(1, 2, 2)
    plt.scatter(X_pca[active_mask & (y_train==0), 0], X_pca[active_mask & (y_train==0), 1], c='red', alpha=0.8, label='Мёртвые (0)')
    plt.scatter(X_pca[active_mask & (y_train==1), 0], X_pca[active_mask & (y_train==1), 1], c='blue', alpha=0.8, label='Живые (1)')
    plt.title(f'После отбора (Осталось: {active_mask.sum()})')
    plt.xlabel('PCA 1'); plt.ylabel('PCA 2')
    plt.legend()

    plt.tight_layout()
    plt.savefig("figures/compactness_pca.png", dpi=120)
    plt.close()

    np.save("results/omega_mask.npy", active_mask)
    with open("results/part4_results.json", "w") as f:
        json.dump({
            "profile": pi.tolist(),
        }, f, indent=2)
    print("\nГрафики: figures/compactness_profile.png, figures/compactness_pca.png")
    print("Маска эталонов сохранена в results/omega_mask.npy")
