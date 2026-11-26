import random

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split


def get_model_and_testset(seed = None):

    if seed:
        random.seed(seed)
        np.random.seed(seed)

    df = pd.read_csv('data.csv', sep=';')
    df.columns = df.columns.str.strip()

    df['Excluded'] = (df['Target'] == 'Dropout').astype(int)


    X = df.drop(columns=['Target', 'Excluded'])
    y = df['Excluded']

    X = X.astype(np.float16)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'class_weight': [None, 'balanced']
    }

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    return model, X_train, X_test, y_train, y_test