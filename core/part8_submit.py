# Часть 8. Формирование ответа
import numpy as np
import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from part1_data import X_train, y_train, X_val, y_val, X_holdout, y_holdout, X_submit, df_test

BEST_GAMMA = 0.001  # лучший gamma из части 7 (LOO)
K_BEST = 15          # лучший k для kNN из части 2

if __name__ == "__main__":

    clf = LogisticRegression(C=1.0 / BEST_GAMMA, penalty='l2', solver='lbfgs', max_iter=1000, random_state=4)
    clf.fit(X_train.values, y_train)

    y_pred_holdout = clf.predict(X_holdout.values)
    print(f"[LogReg L2] holdout: acc={accuracy_score(y_holdout, y_pred_holdout):.4f}, "
          f"f1={f1_score(y_holdout, y_pred_holdout):.4f}")

    y_pred_test = clf.predict(X_submit.values)
    print(f"Тестовых персонажей: {len(y_pred_test)}, предсказано живых: {y_pred_test.sum()} "
          f"({y_pred_test.mean()*100:.1f}%)")

    submission = pd.DataFrame({
        'S.No': df_test['S.No'],
        'isAlive': y_pred_test.astype(int),
    })
    submission.to_csv("submission.csv", index=False)
    print("Файл submission.csv сохранён")
    print(submission.head())

    # сравнение распределения с трейном
    with open("results/part8_results.json", "w") as f:
        json.dump({
            "model": "LogisticRegression L2, gamma=0.001",
            "holdout": {"acc": accuracy_score(y_holdout, y_pred_holdout),
                        "f1": f1_score(y_holdout, y_pred_holdout)},
            "n_test": int(len(y_pred_test)),
            "n_alive_predicted": int(y_pred_test.sum()),
            "alive_share": float(y_pred_test.mean()),
            "train_alive_share": float(y_train.mean()),
        }, f, indent=2)
    print("Результаты сохранены в results/part8_results.json")
