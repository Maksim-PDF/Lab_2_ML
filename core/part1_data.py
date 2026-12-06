# Часть 1. Подготовка данных
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

df_train = pd.read_csv("https://raw.githubusercontent.com/EvADarya/Data_processing-DLS-/refs/heads/main/game_of_thrones_train.csv")
df_test = pd.read_csv("https://raw.githubusercontent.com/EvADarya/Data_processing-DLS-/refs/heads/main/game_of_thrones_test.csv")


cultures_grouped = {
    'Old Nations': ['valyrian', 'first men', 'andal', 'andals', 'rhoynar'],
    'the North': ['northmen', 'northern mountain clans', 'crannogmen'],
    'the Iron Islands': ['ironborn', 'ironborn', 'ironmen'],
    'the Mountain and the Vale': ['valemen', 'vale', 'vale mountain clans', 'sistermen'],
    'the Isles and Rivers': ['riverlands', 'rivermen'],
    'the Rock': ['westerman', 'westermen', 'westerlands'],
    'the Stormlands': ['stormlander', 'stormlands'],
    'the Reach': ['reach', 'reachmen', 'the reach'],
    'Dorne': ['dornish', 'dornishmen', 'dorne'],
    'Essos Nations': ['astapor', 'astapori', 'braavosi', 'braavos', 'tyroshi', 'lysene', 'lyseni',
                      'myrish', 'pentoshi', 'qartheen', 'qarth', 'dothraki',
                      'lhazarene', 'lhazareen','meereen', 'meereenese',
                      'norvoshi', 'qohor', 'summer isles', 'summer islands',
                      'summer islander', 'asshai', "asshai'i", 'norvos', 'ghiscari',
                      'ghiscaricari'],
    'Other Nations': ['ibbenese', 'westeros', 'free folk', 'wildling', 'wildlings', 'naathi']}

d_inverted = {}
for k in cultures_grouped.keys():  # проходит по ключам: сначала k = 'A', потом k = 'B'
    for v in cultures_grouped[k]:  # проходит по списку, который лежит под этим ключом:
        d_inverted.update({v:k}) # добавляет в новый словарь пару мелкое_название → группа. То есть делает d_inverted['a1'] = 'A'

print(d_inverted)

# Чиним две битые строки в тестовых данных 
def fix_test_corruptions(df_test: pd.DataFrame) -> pd.DataFrame:
    df_test = df_test.copy()
    if 1685 in df_test.index:
        df_test.loc[1685, 'dateOfBirth'] = 278.
        df_test.loc[1685, 'age'] = 0.
    if 1869 in df_test.index:
        df_test.loc[1869, 'dateOfBirth'] = 299.
        df_test.loc[1869, 'age'] = 0.
    return df_test  
    
# Проведение предобработки данных
def preprocess(df: pd.DataFrame, scaler=None, house_enc=None, fit=False):
    df = df.copy()

    # popularity: вариант 4, M=100
    df['popularity'] = np.log10(df['popularity'] * 100 + 1)

    # numDeadRelations -> bool
    df['boolDeadRelations'] = (df['numDeadRelations'] > 0).astype(int)

    # age / dateOfBirth
    df['age_no_data'] = df['age'].isna().astype(int)
    df['age_value']   = df['age'].fillna(0)
    df['dateOfBirth'] = df['dateOfBirth'].fillna(df['dateOfBirth'].median() if not fit else df['dateOfBirth'].median())

    # culture: полная группировка
    df['culture_grouped'] = (df['culture'].str.lower().map(d_inverted).fillna('culture_no_data'))

    # house: LabelEncoder (вариант 4)
    df['house'] = df['house'].fillna('house_no_data')
    if fit:
        house_enc = LabelEncoder().fit(list(df['house']) + ['house_unknown'])
    known = set(house_enc.classes_)
    df['house'] = df['house'].where(df['house'].isin(known), 'house_unknown')
    df['house_enc'] = house_enc.transform(df['house'])

    # бинарные isAliveMother/... : NaN -> отдельное значение -1
    for col in ['isAliveMother', 'isAliveFather', 'isAliveHeir', 'isAliveSpouse']:
        df[col] = df[col].fillna(-1).astype(int)

    # title: факт наличия
    df['has_title'] = df['title'].notna().astype(int)

    # финальный список признаков
    feat_cols = [
        'male', 'book1', 'book2', 'book3', 'book4', 'book5',
        'isMarried', 'isNoble',
        'isAliveMother', 'isAliveFather', 'isAliveHeir', 'isAliveSpouse',
        'boolDeadRelations', 'popularity',
        'age_value', 'age_no_data', 'dateOfBirth',
        'has_title',
        'house_enc',
    ]
    X = pd.get_dummies(df[feat_cols + ['culture_grouped']], columns=['culture_grouped'], drop_first=False).astype(float)

    if fit:
        scaler = StandardScaler().fit(X)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    return X_scaled, scaler, house_enc


# разделение 
y = df_train['isAlive'].values
X_all, scaler, house_enc = preprocess(df_train.drop(columns=['isAlive']), fit=True)

# 70 / 15 / 15, seed=4
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X_all, y, test_size=0.30, random_state=4, stratify=y
)

X_val, X_holdout, y_val, y_holdout = train_test_split(
    X_tmp, y_tmp, test_size=0.50, random_state=4, stratify=y_tmp
)

# тест прогоняем через тот же пайплайн
df_test = fix_test_corruptions(df_test)
X_submit, _, _ = preprocess(df_test, scaler=scaler, house_enc=house_enc, fit=False)
X_submit = X_submit.reindex(columns=X_all.columns, fill_value=0.0)

print("train:", X_train.shape, "val:", X_val.shape, "holdout:", X_holdout.shape, "submit:", X_submit.shape)
print("balance:", y_train.mean(), y_val.mean(), y_holdout.mean())
