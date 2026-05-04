import numpy as np
import os
import matplotlib.pyplot as plt
import joblib

# Paths
data_dir = r'd:\Projects\All Algorithems\Regression_from_Scratch\data\splits'
model_dir = r'd:\Projects\All Algorithems\Regression_from_Scratch\models'

if not os.path.exists(model_dir):
    os.makedirs(model_dir)

class LinearRegressionFromScratch:
    def __init__(self, learning_rate=0.01, epochs=1000, lambda_reg=0.01):
        self.lr = learning_rate
        self.epochs = epochs
        self.lambda_reg = lambda_reg # L2 Regularization parameter
        self.weights = None
        self.bias = 0
        self.cost_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # Initialize weights with small random values instead of zeros
        self.weights = np.random.randn(n_features, 1) * 0.01
        self.bias = 0
        
        print(f"Training on {n_samples} samples with {n_features} features...")
        
        for i in range(self.epochs):
            # 1. Forward Pass (Prediction)
            y_pred = np.dot(X, self.weights) + self.bias
            
            # 2. Compute Cost (MSE + L2 Regularization)
            error = y_pred - y
            cost = (1 / (2 * n_samples)) * np.sum(error**2) + (self.lambda_reg / (2 * n_samples)) * np.sum(self.weights**2)
            self.cost_history.append(cost)
            
            # 3. Backward Pass (Compute Gradients)
            # Gradient of MSE + Gradient of L2 Regularization
            dw = (1 / n_samples) * np.dot(X.T, error) + (self.lambda_reg / n_samples) * self.weights
            db = (1 / n_samples) * np.sum(error)
            
            # 4. Update Parameters (Gradient Descent)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
            if i % 100 == 0:
                print(f"Epoch {i:4}: Cost {cost:.6f}")

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

    def score(self, X, y):
        """Calculates R2 Score."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r2 = 1 - (ss_res / ss_tot)
        return r2

def main():
    # Load the split data
    print("Loading data...")
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy')).reshape(-1, 1)
    y_test = np.load(os.path.join(data_dir, 'y_test.npy')).reshape(-1, 1)

    # Initialize and Train Model
    # Using a higher learning rate since features are scaled
    model = LinearRegressionFromScratch(learning_rate=0.1, epochs=2000, lambda_reg=0.1)
    model.fit(X_train, y_train)

    # Evaluation
    train_r2 = model.score(X_train, y_train)
    test_r2 = model.score(X_test, y_test)
    
    print("\n" + "="*30)
    print(f"Train R2 Score: {train_r2:.4f}")
    print(f"Test R2 Score:  {test_r2:.4f}")
    print("="*30)

    # Save the model parameters
    model_params = {
        'weights': model.weights,
        'bias': model.bias,
        'feature_names': joblib.load(os.path.join(data_dir, 'feature_names.joblib'))
    }
    joblib.dump(model_params, os.path.join(model_dir, 'linear_model.joblib'))
    print(f"Model saved to: {os.path.join(model_dir, 'linear_model.joblib')}")

    # Plot Cost History
    plt.figure(figsize=(10, 6))
    plt.plot(model.cost_history)
    plt.title('Cost Function (MSE) over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Cost')
    plt.grid(True)
    plt.savefig(os.path.join(model_dir, 'learning_curve.png'))
    print("Learning curve saved as 'learning_curve.png' in the models directory.")

if __name__ == "__main__":
    main()