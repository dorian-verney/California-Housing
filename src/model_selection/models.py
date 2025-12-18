
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, ElasticNet, SGDRegressor

from model_selection.model_selector import Model
from model_selection.tuning_strat import GridSearchTuning
from preprocessing.pipeline_builder import create_full_pipeline

NUM = "preprocessing__num"
CAT = "preprocessing__cat"



def simple_rd_forest():
    preprocessing_pipeline = create_full_pipeline(include_feature_engineering=True)
    full_pipeline = Pipeline([
        ("preprocessing", preprocessing_pipeline),
        ("random_forest", RandomForestRegressor(random_state=42)),
    ])

    param_grid = [
        {f'{NUM}__geo__n_clusters': [5, 10],
        'random_forest__max_features': [4, 8]},
        {f'{NUM}__geo__n_clusters': [10, 15],
        'random_forest__max_features': [6, 10]},
    ]

    search = GridSearchTuning(scoring='neg_root_mean_squared_error', cv=2)

    model = Model(name="simple_rd_forest",
                  preprocessing_pipeline=preprocessing_pipeline,
                  estimator=full_pipeline,
                  tuning_type=search,
                  search_params=param_grid)

    return model


def simple_lin_reg():
    preprocessing_pipeline = create_full_pipeline(include_feature_engineering=True)
    full_pipeline = Pipeline([
        ("preprocessing", preprocessing_pipeline),
        ("lin_reg", LinearRegression()),
    ])

    param_grid = [
        {f'{NUM}__geo__n_clusters': [5, 10, 15]},
    ]

    search = GridSearchTuning(scoring='neg_root_mean_squared_error', cv=2)

    model = Model(name="simple_lin_reg",
                  preprocessing_pipeline=preprocessing_pipeline,
                  estimator=full_pipeline,
                  tuning_type=search,
                  search_params=param_grid)

    return model

def simple_elastic_net():
    preprocessing_pipeline = create_full_pipeline(include_feature_engineering=True)
    full_pipeline = Pipeline([
        ("preprocessing", preprocessing_pipeline),
        ("elastic_net", ElasticNet(random_state=42)),
    ])

    param_grid = [
        {f'{NUM}__geo__n_clusters': [10, 15],
            'elastic_net__alpha': [0.3, 0.7],
            'elastic_net__l1_ratio': [0.3, 0.5, 0.7]},
        ]

    search = GridSearchTuning(scoring='neg_root_mean_squared_error', cv=2)

    model = Model(name="simple_elastic_net",
                  preprocessing_pipeline=preprocessing_pipeline,
                  estimator=full_pipeline,
                  tuning_type=search,
                  search_params=param_grid)

    return model


def simple_SGDRegressor():
    preprocessing_pipeline = create_full_pipeline(include_feature_engineering=True)
    full_pipeline = Pipeline([
        ("preprocessing", preprocessing_pipeline),
        ("sgd_reg", SGDRegressor(penalty=None,
                        n_iter_no_change=100, random_state=42))
    ])

    param_grid = [
        {f'{NUM}__geo__n_clusters': [15, 20],
            'sgd_reg__max_iter': [1000, 10000],
            'sgd_reg__tol': [1e-3, 1e-4, 1e-5], 
            'sgd_reg__eta0': [0.1, 0.01, 0.001]},
        ]

    search = GridSearchTuning(scoring='neg_root_mean_squared_error', cv=2)

    model = Model(name="simple_SGDRegressor",
                  preprocessing_pipeline=preprocessing_pipeline,
                  estimator=full_pipeline,
                  tuning_type=search,
                  search_params=param_grid)

    return model


# ########################################################
# PolynomialFeatures(degree=2, include_bias=False)

