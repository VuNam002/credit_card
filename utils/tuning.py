from sklearn.model_selection import GridSearchCV, ParameterGrid
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib


def grid_search(pipeline, param_grid, x_train, y_train, cv=4, scoring="average_precision"):
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    total_fits = len(ParameterGrid(param_grid)) * cv

    with tqdm_joblib(tqdm(desc="Grid search", total=total_fits)):
        grid.fit(x_train, y_train)

    return grid