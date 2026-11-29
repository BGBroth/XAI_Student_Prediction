"""
    Stage 3   after the 2nd semester (all features)           36 features
    Stage 2   after the 1st semester (without Semester 2)     30 features
    Stage 1B  at enrollment, (without Semester 1)             24 features
    Stage 1A  at enrollment, without tuition/debt status      22 features
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent.parent / "data.csv"
RANDOM_STATE = 42

SEM1_FEATURES = [
    'Curricular units 1st sem (credited)',
    'Curricular units 1st sem (enrolled)',
    'Curricular units 1st sem (evaluations)',
    'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)',
    'Curricular units 1st sem (without evaluations)',
]
SEM2_FEATURES = [f.replace('1st sem', '2nd sem') for f in SEM1_FEATURES]
TUITION_FEATURES = ['Tuition fees up to date', 'Debtor']

STAGES = {
    '1a': ('Stage 1A: Enrollment (no tuition)', SEM1_FEATURES + SEM2_FEATURES + TUITION_FEATURES),
    '1b': ('Stage 1B: Enrollment (with tuition)', SEM1_FEATURES + SEM2_FEATURES),
    '2': ('Stage 2: After 1st semester', SEM2_FEATURES),
    '3': ('Stage 3: After 2nd semester', []),
}

# Nominal features stored as high integer codes with many labels, so we turn them into one hot encodings
DEFAULT_ONEHOT_FEATURES = [
    'Marital status',
    'Application mode',
    'Course',
    'Previous qualification',
    'Nacionality',
    "Mother's occupation",
    "Father's occupation",
]

DEFAULT_PARAM_GRID = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'class_weight': [None, 'balanced'],
}


def load_data(path=DATA_PATH):
    """Return X (all 36 features) and y (1 = Dropout, 0 = Graduate/Enrolled)."""
    df = pd.read_csv(path, sep=';')
    df.columns = df.columns.str.strip()
    y = (df['Target'] == 'Dropout').astype(int).rename('Excluded')
    return df.drop(columns=['Target']), y


def stage_features(stage, X):
    """Columns the model of `stage` may use."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}, choose from {list(STAGES)}")
    drop = STAGES[stage][1]
    return [c for c in X.columns if c not in drop]


def apply_onehot(frame, encoder):
    """Encode raw rows exactly like the training data (columns in the same order).
    Useful for methods that perturb the *original* features, e.g. CIU or grouped PFI."""
    features = list(encoder.feature_names_in_)
    encoded = pd.DataFrame(encoder.transform(frame[features].astype(int)),
                           columns=encoder.get_feature_names_out(features),  # e.g. "Course_9254"
                           index=frame.index)
    return pd.concat([frame.drop(columns=features), encoded], axis=1)


def _onehot(X_train, X_test, features):
    """Fit a one-hot encoder on train only, apply to both. Unknown test categories -> all zeros."""
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=int)
    encoder.fit(X_train[features])
    return apply_onehot(X_train, encoder), apply_onehot(X_test, encoder), encoder


def get_stage_model_and_testset(stage='1a', seed=42, onehot_features=DEFAULT_ONEHOT_FEATURES,
                                verbose=True, return_encoder=False):
    """Grid-search a RandomForest on the features available at `stage`.

    Parameters
    ----------
    stage : '1a', '1b', '2' or '3'
    onehot_features : list of str, optional
        Encode these columns instead of the defaults (implies onehot=True).
    return_encoder : bool
        Also return the fitted OneHotEncoder (None when not encoding).

    Returns
    -------
    model, X_train, X_test, y_train, y_test (, encoder)
        X_train / X_test are exactly what the model was trained on, so they
        can go straight into SHAP.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    X, y = load_data()
    X = X[stage_features(stage, X)]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    encoder = None
    if onehot_features:
        features = [c for c in (onehot_features) if c in X.columns]
        X_train, X_test, encoder = _onehot(X_train, X_test, features)

    grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid=DEFAULT_PARAM_GRID,
        cv=5,
        scoring='f1',
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    if verbose:
        print(f"{STAGES[stage][0]} - {X_train.shape[1]} features")
        print("Best parameters:", grid.best_params_)

    out = (model, X_train, X_test, y_train, y_test)
    return (*out, encoder) if return_encoder else out


def evaluate(model, X_test, y_test):
    """Test-set metrics as a dict."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob),
    }


def cross_validate_stage(model, stage, onehot=False, onehot_features=None, n_splits=5, n_repeats=3,
                         scoring=('roc_auc', 'f1', 'balanced_accuracy')):
    """Repeated stratified CV on the whole dataset with the hyper-parameters of `model`.

    A single test split of 885 students is noisy; this shows whether a
    difference between two models is bigger than that noise. One-hot encoding
    is fitted inside each fold (no leakage). Returns a DataFrame: mean and std
    per metric.
    """
    from sklearn.compose import make_column_transformer
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
    from sklearn.pipeline import make_pipeline

    X, y = load_data()
    X = X[stage_features(stage, X)]
    params = {k: model.get_params()[k] for k in DEFAULT_PARAM_GRID}
    est = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if onehot or onehot_features:
        features = [c for c in (onehot_features or DEFAULT_ONEHOT_FEATURES) if c in X.columns]
        encoder = make_column_transformer((OneHotEncoder(handle_unknown='ignore'), features),
                                          remainder='passthrough')
        est = make_pipeline(encoder, est)

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0)
    scores = cross_validate(est, X, y, cv=cv, scoring=list(scoring))
    return pd.DataFrame({m: [scores[f'test_{m}'].mean(), scores[f'test_{m}'].std()] for m in scoring},
                        index=['mean', 'std'])


def compare_stages(stages=('1a', '1b', '2', '3'), plot=True, **kwargs):
    """Train one model per stage and compare them (table + ROC curves).

    kwargs go to get_stage_model_and_testset (seed, onehot, param_grid, ...).

    Returns
    -------
    results : DataFrame, one row per stage
    runs : dict stage -> {'model', 'X_train', 'X_test', 'y_train', 'y_test'}
        Keep this to explain the models without retraining.
    """
    rows, runs = [], {}
    for stage in stages:
        model, X_train, X_test, y_train, y_test = get_stage_model_and_testset(stage, **kwargs)
        runs[stage] = dict(model=model, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
        rows.append({'Stage': STAGES[stage][0], 'Features': X_train.shape[1],
                     **{k: round(v, 4) for k, v in evaluate(model, X_test, y_test).items()}})
    results = pd.DataFrame(rows)

    if plot:
        fig, ax = plt.subplots(figsize=(7, 5))
        for stage, r in runs.items():
            RocCurveDisplay.from_predictions(r['y_test'], r['model'].predict_proba(r['X_test'])[:, 1],
                                             name=STAGES[stage][0], ax=ax)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax.set_title('ROC curves across stages')
        plt.tight_layout()
        plt.show()

    return results, runs
