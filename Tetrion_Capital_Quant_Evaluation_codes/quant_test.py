import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV, train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone
import warnings
import time
from functools import partial
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

class FinancialModelPredictor:
    def __init__(self, random_state=42, n_jobs=-1):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.scaler = None
        self.best_model = None
        self.best_model_name = None
        self.results = {}
        self.feature_importance = {}
        
    def load_and_prepare_data(self, file_path, test_size=0.2):
        """Load data and prepare train/test split"""
        print("Loading and preparing data...")
        data = pd.read_csv(file_path)
        
        # Check for missing values
        if data.isnull().sum().sum() > 0:
            print(f"Warning: Found {data.isnull().sum().sum()} missing values. Removing them.")
            data = data.dropna()
        
        X = data[['x']].values
        y = data['y'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        
        print(f"Data loaded: {len(data)} samples")
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        return X_train, X_test, y_train, y_test
    
    def get_advanced_models(self):
        """Get an expanded set of models with better defaults"""
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(random_state=self.random_state),
            'Lasso Regression': Lasso(random_state=self.random_state),
            'ElasticNet': ElasticNet(random_state=self.random_state),
            'Polynomial (deg=2)': Pipeline([
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('linear', LinearRegression())
            ]),
            'Polynomial (deg=3)': Pipeline([
                ('poly', PolynomialFeatures(degree=3, include_bias=False)),
                ('linear', LinearRegression())
            ]),
            'Random Forest': RandomForestRegressor(
                n_estimators=100, 
                max_depth=10, 
                min_samples_split=5,
                random_state=self.random_state,
                n_jobs=self.n_jobs
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=self.random_state
            ),
            'Extra Trees': ExtraTreesRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=self.n_jobs
            ),
            'SVR (RBF)': SVR(kernel='rbf'),
            'Neural Network': MLPRegressor(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=self.random_state
            )
        }
        return models
    
    def get_optimized_param_grids(self):
        """Optimized hyperparameter grids for faster search"""
        param_grids = {
            'Linear Regression': {},
            'Ridge Regression': {'alpha': [0.01, 0.1, 1, 10, 100]},
            'Lasso Regression': {'alpha': [0.001, 0.01, 0.1, 1, 10]},
            'ElasticNet': {
                'alpha': [0.001, 0.01, 0.1, 1],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            },
            'Polynomial (deg=2)': {},
            'Polynomial (deg=3)': {},
            'Random Forest': {
                'n_estimators': [50, 100],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            'Extra Trees': {
                'n_estimators': [50, 100],
                'max_depth': [5, 10, None]
            },
            'SVR (RBF)': {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            },
            'Neural Network': {
                'hidden_layer_sizes': [(50,), (100,), (50, 25)],
                'alpha': [0.0001, 0.001, 0.01]
            }
        }
        return param_grids
    
    def apply_feature_engineering(self, X):
        """Apply advanced feature engineering"""
        features = []
        
        # Original features
        features.append(X)
        
        # Polynomial features
        features.append(X ** 2)
        features.append(X ** 3)
        
        # Trigonometric features
        features.append(np.sin(X))
        features.append(np.cos(X))
        
        # Exponential features
        features.append(np.exp(-np.abs(X)))
        
        # Combine all features
        X_engineered = np.hstack(features)
        
        # Remove any infinite values
        X_engineered = np.nan_to_num(X_engineered, nan=0.0, posinf=0.0, neginf=0.0)
        
        return X_engineered
    
    def evaluate_models(self, X, y, models, cv=5):
        """Enhanced model evaluation with multiple metrics"""
        print("Evaluating models...")
        results = {}
        
        # Use stratified K-fold for regression
        kf = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        for model_name, model in models.items():
            print(f"Evaluating {model_name}...")
            
            # Cross-validation scores
            r2_scores = cross_val_score(model, X, y, cv=kf, scoring='r2', n_jobs=self.n_jobs)
            mse_scores = cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error', n_jobs=self.n_jobs)
            mae_scores = cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error', n_jobs=self.n_jobs)
            
            results[model_name] = {
                'R2_mean': r2_scores.mean(),
                'R2_std': r2_scores.std(),
                'MSE_mean': -mse_scores.mean(),
                'MSE_std': mse_scores.std(),
                'MAE_mean': -mae_scores.mean(),
                'MAE_std': mae_scores.std()
            }
        
        return results
    
    def tune_hyperparameters(self, X, y, models, param_grids, cv=3):
        """Optimized hyperparameter tuning"""
        print("Tuning hyperparameters...")
        best_models = {}
        
        for model_name, model in models.items():
            if param_grids[model_name]:  # Only tune if parameters exist
                print(f"Tuning {model_name}...")
                grid_search = GridSearchCV(
                    model, 
                    param_grids[model_name], 
                    cv=cv, 
                    scoring='r2',
                    n_jobs=self.n_jobs,
                    verbose=0
                )
                grid_search.fit(X, y)
                best_models[model_name] = grid_search.best_estimator_
                print(f"Best {model_name} score: {grid_search.best_score_:.4f}")
            else:
                best_models[model_name] = clone(model)
        
        return best_models
    
    def create_ensemble(self, X, y, models, method='voting'):
        """Create ensemble predictions"""
        if method == 'voting':
            # Simple voting (average)
            trained_models = [clone(model).fit(X, y) for model in models.values()]
            
            def predict(X):
                preds = [model.predict(X) for model in trained_models]
                return np.mean(preds, axis=0)
            
            return predict
        
        elif method == 'stacking':
            # Stacking with meta-learner
            from sklearn.linear_model import LinearRegression
            
            # Get cross-validation predictions for meta-features
            meta_features = np.zeros((len(X), len(models)))
            
            for i, (name, model) in enumerate(models.items()):
                cv_preds = cross_val_score(model, X, y, cv=3, scoring='r2')
                meta_features[:, i] = cv_preds
            
            # Train meta-learner
            meta_learner = LinearRegression()
            meta_learner.fit(meta_features, y)
            
            # Train base models
            trained_models = [clone(model).fit(X, y) for model in models.values()]
            
            def predict(X):
                meta_features_test = np.zeros((len(X), len(models)))
                for i, model in enumerate(trained_models):
                    meta_features_test[:, i] = model.predict(X)
                return meta_learner.predict(meta_features_test)
            
            return predict
    
    def plot_results(self, results):
        """Plot model comparison results"""
        plt.figure(figsize=(12, 8))
        
        # R2 scores
        plt.subplot(2, 2, 1)
        model_names = list(results.keys())
        r2_means = [results[name]['R2_mean'] for name in model_names]
        r2_stds = [results[name]['R2_std'] for name in model_names]
        
        plt.bar(range(len(model_names)), r2_means, yerr=r2_stds, capsize=5)
        plt.title('Model R² Scores')
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
        plt.ylabel('R² Score')
        
        # MSE scores
        plt.subplot(2, 2, 2)
        mse_means = [results[name]['MSE_mean'] for name in model_names]
        plt.bar(range(len(model_names)), mse_means)
        plt.title('Model MSE Scores')
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
        plt.ylabel('MSE')
        
        # Feature importance for tree-based models
        if hasattr(self.best_model, 'feature_importances_'):
            plt.subplot(2, 2, 3)
            importances = self.best_model.feature_importances_
            plt.bar(range(len(importances)), importances)
            plt.title(f'Feature Importance - {self.best_model_name}')
            plt.xlabel('Feature Index')
            plt.ylabel('Importance')
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath):
        """Save the best model"""
        if self.best_model is not None:
            joblib.dump(self.best_model, filepath)
            print(f"Model saved to {filepath}")
        else:
            print("No model to save. Train a model first.")
    
    def main(self, file_path):
        """Main execution function"""
        start_time = time.time()
        
        # Load and prepare data
        X_train, X_test, y_train, y_test = self.load_and_prepare_data(file_path)
        
        # Feature engineering
        print("Applying feature engineering...")
        X_train_engineered = self.apply_feature_engineering(X_train)
        X_test_engineered = self.apply_feature_engineering(X_test)
        
        # Scaling
        print("Scaling features...")
        self.scaler = RobustScaler()
        X_train_scaled = self.scaler.fit_transform(X_train_engineered)
        X_test_scaled = self.scaler.transform(X_test_engineered)
        
        # Get models and parameters
        models = self.get_advanced_models()
        param_grids = self.get_optimized_param_grids()
        
        # Hyperparameter tuning
        best_models = self.tune_hyperparameters(X_train_scaled, y_train, models, param_grids)
        
        # Evaluate models
        self.results = self.evaluate_models(X_train_scaled, y_train, best_models)
        
        # Find best model
        self.best_model_name = max(self.results, key=lambda x: self.results[x]['R2_mean'])
        self.best_model = best_models[self.best_model_name]
        
        # Final evaluation on test set
        self.best_model.fit(X_train_scaled, y_train)
        y_pred = self.best_model.predict(X_test_scaled)
        
        test_r2 = r2_score(y_test, y_pred)
        test_mse = mean_squared_error(y_test, y_pred)
        test_mae = mean_absolute_error(y_test, y_pred)
        
        # Print results
        print("\n" + "="*50)
        print("FINAL RESULTS")
        print("="*50)
        print(f"Best Model: {self.best_model_name}")
        print(f"Test R² Score: {test_r2:.4f}")
        print(f"Test MSE: {test_mse:.4f}")
        print(f"Test MAE: {test_mae:.4f}")
        print(f"Total Time: {time.time() - start_time:.2f} seconds")
        
        # Print all model results
        print("\nAll Model Results:")
        for model_name, result in self.results.items():
            print(f"{model_name}: R² = {result['R2_mean']:.4f} ± {result['R2_std']:.4f}")
        
        # Create ensemble
        ensemble_predict = self.create_ensemble(X_train_scaled, y_train, best_models)
        
        # Plot results
        self.plot_results(self.results)
        
        return self.best_model, ensemble_predict, self.results

if __name__ == '__main__':
    # Initialize predictor
    predictor = FinancialModelPredictor(random_state=42, n_jobs=-1)
    
    # Run analysis
    best_model, ensemble_predict, results = predictor.main('/Users/sarah/Downloads/quant_test_matrix.csv')
    
