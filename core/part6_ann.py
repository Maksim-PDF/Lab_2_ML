# Часть 6. ANN — приближённый поиск ближайших соседей

import numpy as np
import time
import json
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score
from annoy import AnnoyIndex as Annoy

from part1_data import X_train, y_train, X_val, y_val, df_train


def build_annoy_index(X, n_trees=8, seed=4, metric='euclidean'):
    """Строит AnnoyIndex на строках матрицы X (float64 -> float32 для annoy)."""
    X = np.asarray(X, dtype=np.float32)
    f = X.shape[1]
    index = Annoy(f, metric)  # евклидова метрика из варианта
    for i, row in enumerate(X):
        index.add_item(i, row.tolist())
    index.build(n_trees, n_jobs=-1)  # n_trees из варианта (8)
    return index


def ann_neighbors(index, query_vec, k):
    """Возвращает (индексы, расстояния) k ближайших соседей из AnnoyIndex."""
    query_vec = np.asarray(query_vec, dtype=np.float32)
    idxs, dists = index.get_nns_by_vector(query_vec.tolist(), k, include_distances=True)
    return np.array(idxs), np.array(dists)


def exact_neighbors(X, query_vec, k):
    """Точный поиск соседей (sklearn NearestNeighbors, brute-force)."""
    X = np.asarray(X, dtype=float)
    nn = NearestNeighbors(n_neighbors=k, metric='euclidean', algorithm='brute')
    nn.fit(X)
    dists, idxs = nn.kneighbors([query_vec], n_neighbors=k, return_distance=True)
    return idxs[0], dists[0]


def knn_vote(y_train, idxs, weights='uniform'):
    """Голосование k соседей по их классам (для оценки f1 при ANN-классификации)."""
    y_k = y_train[idxs]
    return 1 if y_k.sum() > len(y_k) / 2 else 0


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    Xtr = X_train.values.astype(float)
    ytr = y_train

    # 1. Индекс и запрос для заданного персонажа
    query_name = "Arya Stark"
    names_train = df_train.loc[df_train.index, 'name'].values
    q_pos = list(df_train['name'].values).index(query_name)
    q_row_in_X = X_train.index.get_loc(df_train.index[q_pos])
    query_vec = Xtr[q_row_in_X]
    print(f"query_character: {query_name} (строка X_train #{q_row_in_X})")

    mask_no_q = np.ones(len(Xtr), dtype=bool)
    mask_no_q[q_row_in_X] = False
    X_index = Xtr[mask_no_q]
    y_index = ytr[mask_no_q]

    n_neighbors_ann = 8  # из варианта

    # 2. AnnoyIndex с n_trees=8-
    t0 = time.perf_counter()
    index = build_annoy_index(X_index, n_trees=8, seed=4, metric='euclidean')
    build_time = time.perf_counter() - t0
    print(f"Индекс построен (n_trees=8): {build_time:.4f} c")

    # 3. n_neighbors_ann ближайших соседей через Annoy
    t0 = time.perf_counter()
    ann_idx, ann_dist = ann_neighbors(index, query_vec, n_neighbors_ann)
    ann_search_time = time.perf_counter() - t0
    ann_rows = np.where(mask_no_q)[0][ann_idx]
    print(f"Annoy соседи {query_name} ({ann_search_time*1000:.3f} мс):")
    for r, d in zip(ann_rows, ann_dist):
        nm = df_train['name'].iloc[df_train.index.get_loc(X_train.index[r])]
        print(f"   {nm:25s} d={d:.3f} isAlive={ytr[r]}")

    # 4. Сравнение с точным поиском
    t0 = time.perf_counter()
    ex_idx, ex_dist = exact_neighbors(X_index, query_vec, n_neighbors_ann)
    exact_search_time = time.perf_counter() - t0
    print(f"\nТочный поиск соседи ({exact_search_time*1000:.3f} мс):")
    X_index_rows = np.where(mask_no_q)[0] 
    for r, d in zip(ex_idx, ex_dist):
        nm = df_train['name'].iloc[df_train.index.get_loc(X_train.index[X_index_rows[r]])]
        print(f"   {nm:25s} d={d:.3f} isAlive={y_index[r]}")

    # 5. recall@k, время
    recall = len(set(ann_idx.tolist()) & set(ex_idx.tolist())) / n_neighbors_ann
    print(f"\nrecall@{n_neighbors_ann} = {recall:.3f}")
    print(f"Время ANN-поиска: {ann_search_time*1000:.3f} мс, точного: {exact_search_time*1000:.3f} мс")

    # 6. Влияние n_trees на скорость, точность, f1_score
    def ann_classify_val(n_trees):
        index = build_annoy_index(Xtr, n_trees=n_trees, seed=4, metric='euclidean')
        y_pred = np.zeros(len(X_val), dtype=int)
        for i in range(len(X_val)):
            idxs, _ = ann_neighbors(index, X_val.values[i], n_neighbors_ann)
            y_pred[i] = knn_vote(ytr, idxs)
        return y_pred, index

    trees_list = [1, 2, 4, 8, 16, 32, 64]
    recalls, times_query, build_times, accs, f1s = [], [], [], [], []
    nn_exact = NearestNeighbors(n_neighbors=n_neighbors_ann, metric='euclidean', algorithm='brute')
    nn_exact.fit(Xtr)
    ex_val_idx = nn_exact.kneighbors(X_val.values, n_neighbors=n_neighbors_ann, return_distance=False)

    print("\nn_trees | recall@8 (val) | время поиска, мс | acc | f1")
    for t in trees_list:
        t0 = time.perf_counter()
        idx_ann = build_annoy_index(Xtr, n_trees=t, seed=4, metric='euclidean')
        build_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        ann_val_idx = np.zeros_like(ex_val_idx)
        for i in range(len(X_val)):
            idxs, _ = ann_neighbors(idx_ann, X_val.values[i], n_neighbors_ann)
            ann_val_idx[i] = idxs
        times_query.append(time.perf_counter() - t0)
        rec = np.mean([len(set(a) & set(e)) / n_neighbors_ann
                       for a, e in zip(ann_val_idx, ex_val_idx)])
        recalls.append(rec)

        y_pred = np.array([knn_vote(ytr, idxs) for idxs in ann_val_idx])
        accs.append(accuracy_score(y_val, y_pred))
        f1s.append(f1_score(y_val, y_pred))
        print(f"{t:7d} | {rec:.4f}         | {times_query[-1]*1000:8.2f}          | {accs[-1]:.4f} | {f1s[-1]:.4f}")

    # графики влияния n_trees
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(trees_list, recalls, marker='o', label='recall@8')
    axes[0].set_xscale('log', base=2)
    axes[0].set_xlabel('n_trees (log)'); axes[0].set_ylabel('recall@8')
    axes[0].set_title('Точность ANN: recall@8 vs n_trees')
    axes[0].grid(True); axes[0].legend()
    ax2 = axes[0].twinx()
    ax2.plot(trees_list, np.array(times_query)*1000, marker='s', color='tab:red', label='время поиска, мс')
    ax2.set_ylabel('время поиска 234 запросов, мс', color='tab:red')
    ax2.legend(loc='lower right')

    axes[1].plot(trees_list, accs, marker='o', label='accuracy (val)')
    axes[1].plot(trees_list, f1s, marker='s', label='f1 (val)')
    axes[1].set_xscale('log', base=2)
    axes[1].set_xlabel('n_trees (log)'); axes[1].set_ylabel('метрика')
    axes[1].set_title('Качество классификации (ANN-голосование) vs n_trees')
    axes[1].grid(True); axes[1].legend()
    plt.tight_layout()
    plt.savefig("figures/ann_trees.png", dpi=120)
    plt.close()

    with open("results/part6_results.json", "w") as f:
        json.dump({
            "query_character": query_name,
            "n_neighbors_ann": n_neighbors_ann,
            "ann_neighbors_rows": ann_rows.tolist(),
            "ann_neighbor_names": [df_train['name'].iloc[df_train.index.get_loc(X_train.index[r])] for r in ann_rows],
            "exact_neighbor_names": [df_train['name'].iloc[df_train.index.get_loc(X_train.index[X_index_rows[r]])] for r in ex_idx],
            "recall_query": recall,
            "ann_search_ms": ann_search_time * 1000,
            "exact_search_ms": exact_search_time * 1000,
            "build_time_s_n8": build_time,
            "trees_list": trees_list,
            "recalls": recalls,
            "query_times_ms": [t*1000 for t in times_query],
            "build_times_s": build_times,
            "accs": accs,
            "f1s": f1s,
        }, f, indent=2, ensure_ascii=False)
    print("\nГрафик: figures/ann_trees.png")
    print("Результаты сохранены в results/part6_results.json")
