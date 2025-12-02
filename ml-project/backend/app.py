from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, confusion_matrix
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)
CORS(app)

# Global variables to store data and model
dataset = None
model = None
scaler = StandardScaler()
label_encoders = {}
feature_columns = []
target_column = None
problem_type = None

@app.route('/upload', methods=['POST'])
def upload_dataset():
    global dataset, feature_columns, target_column

    try:
        file = request.files['file']
        dataset = pd.read_csv(file)

        # Basic dataset info
        info = {
            'shape': list(dataset.shape),
            'columns': dataset.columns.tolist(),
            'dtypes': dataset.dtypes.astype(str).to_dict(),
            'missing_values': dataset.isnull().sum().to_dict(),
            'head': dataset.head(10).to_dict('records'),
            'statistics': dataset.describe().to_dict()
        }

        return jsonify({'status': 'success', 'data': info})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/visualizations', methods=['POST'])
def generate_visualizations():
    global dataset

    try:
        if dataset is None:
            return jsonify({'status': 'error', 'message': 'No dataset uploaded yet.'})

        data = request.get_json() or {}
        target = data.get('target')

        visualizations = {}

        # 1. Correlation Heatmap
        numeric_cols = dataset.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 8))
            correlation = dataset[numeric_cols].corr()
            sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, fmt='.2f')
            plt.title('Correlation Heatmap')
            plt.tight_layout()
            visualizations['correlation'] = fig_to_base64()

        # 2. Distribution plots for numeric features
        if len(numeric_cols) > 0:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.ravel()
            for idx, col in enumerate(numeric_cols[:6]):
                dataset[col].hist(bins=30, ax=axes[idx], edgecolor='black')
                axes[idx].set_title(f'Distribution of {col}')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Frequency')
            plt.tight_layout()
            visualizations['distributions'] = fig_to_base64()

        # 3. Box plots for outlier detection
        if len(numeric_cols) > 0:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.ravel()
            for idx, col in enumerate(numeric_cols[:6]):
                dataset.boxplot(column=col, ax=axes[idx])
                axes[idx].set_title(f'Box Plot - {col}')
            plt.tight_layout()
            visualizations['boxplots'] = fig_to_base64()

        # 4. Target variable analysis
        if target and target in dataset.columns:
            plt.figure(figsize=(10, 6))
            if dataset[target].dtype == 'object' or dataset[target].nunique() < 20:
                dataset[target].value_counts().plot(kind='bar', color='skyblue', edgecolor='black')
                plt.title(f'Distribution of Target Variable: {target}')
                plt.xlabel(target)
                plt.ylabel('Count')
                plt.xticks(rotation=45)
            else:
                dataset[target].hist(bins=30, color='lightcoral', edgecolor='black')
                plt.title(f'Distribution of Target Variable: {target}')
                plt.xlabel(target)
                plt.ylabel('Frequency')
            plt.tight_layout()
            visualizations['target_distribution'] = fig_to_base64()

        # 5. Feature importance plot (if numeric target and features exist)
        if target and len(numeric_cols) > 1:
            feature_cols = [col for col in numeric_cols if col != target]
            if len(feature_cols) > 0 and target in numeric_cols:
                correlations = dataset[feature_cols + [target]].corr()[target].drop(target).sort_values(ascending=False)
                plt.figure(figsize=(10, 6))
                correlations.plot(kind='barh')
                plt.title(f'Feature Correlation with {target}')
                plt.xlabel('Correlation Coefficient')
                plt.tight_layout()
                visualizations['feature_importance'] = fig_to_base64()

        return jsonify({'status': 'success', 'visualizations': visualizations})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/train', methods=['POST'])
def train_model():
    global dataset, model, scaler, label_encoders, feature_columns, target_column, problem_type

    try:
        if dataset is None:
            return jsonify({'status': 'error', 'message': 'No dataset uploaded.'})

        data = request.get_json()
        target_column = data.get('target')
        model_type = data.get('model_type', 'random_forest')

        if not target_column or target_column not in dataset.columns:
            return jsonify({'status': 'error', 'message': 'Invalid or missing target column.'})

        # Prepare data
        X = dataset.drop(columns=[target_column])
        y = dataset[target_column]

        # Encode categorical variables
        label_encoders.clear()
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le

        feature_columns[:] = X.columns.tolist()

        # Determine problem type
        if y.dtype == 'object' or y.nunique() < 20:
            problem_type = 'classification'
            if y.dtype == 'object':
                le = LabelEncoder()
                y = le.fit_transform(y)
                label_encoders['target'] = le
        else:
            problem_type = 'regression'

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Scale features
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train model
        if problem_type == 'classification':
            if model_type == 'random_forest':
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = LogisticRegression(max_iter=1000, random_state=42)

            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            accuracy = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)

            # Plot confusion matrix
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('Actual')
            plt.xlabel('Predicted')
            plt.tight_layout()
            cm_plot = fig_to_base64()

            results = {
                'accuracy': float(accuracy),
                'confusion_matrix': cm.tolist(),
                'confusion_matrix_plot': cm_plot,
                'problem_type': problem_type
            }
        else:
            if model_type == 'random_forest':
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            else:
                model = LinearRegression()

            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            # Plot actual vs predicted
            plt.figure(figsize=(10, 6))
            plt.scatter(y_test, y_pred, alpha=0.5)
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            plt.xlabel('Actual Values')
            plt.ylabel('Predicted Values')
            plt.title('Actual vs Predicted Values')
            plt.tight_layout()
            pred_plot = fig_to_base64()

            results = {
                'mse': float(mse),
                'rmse': float(np.sqrt(mse)),
                'r2_score': float(r2),
                'prediction_plot': pred_plot,
                'problem_type': problem_type
            }

        return jsonify({'status': 'success', 'results': results})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/predict', methods=['POST'])
def predict():
    global model, scaler, label_encoders, feature_columns

    try:
        if model is None:
            return jsonify({'status': 'error', 'message': 'No trained model available.'})

        data = request.get_json()
        input_data = data.get('input')
        if input_data is None:
            return jsonify({'status': 'error', 'message': 'No input provided.'})

        # Create dataframe with feature columns
        df = pd.DataFrame([input_data], columns=feature_columns)

        # Encode categorical variables
        for col in df.columns:
            if col in label_encoders:
                df[col] = label_encoders[col].transform(df[col].astype(str))

        # Scale and predict
        scaled_data = scaler.transform(df)
        prediction = model.predict(scaled_data)

        # Decode if classification
        if 'target' in label_encoders:
            try:
                decoded = label_encoders['target'].inverse_transform(prediction.astype(int))
                out = decoded[0]
            except Exception:
                out = prediction[0].tolist() if isinstance(prediction[0], (np.ndarray, list)) else float(prediction[0])
        else:
            out = prediction[0].tolist() if isinstance(prediction[0], (np.ndarray, list)) else float(prediction[0])

        return jsonify({'status': 'success', 'prediction': out})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

def fig_to_base64():
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return f"data:image/png;base64,{img_base64}"

if __name__ == '__main__':
    app.run(debug=True, port=5000)