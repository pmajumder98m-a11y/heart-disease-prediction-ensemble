import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

print("Loading dataset...")
df = pd.read_csv('cleaned_merged_heart_dataset.csv')
X = df.drop('target', axis=1)
y = df['target']

print("Training models...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42).fit(X, y)
lr_model = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)

# Save all three models into one pickle file
models = {
    'rf': rf_model,
    'gb': gb_model,
    'lr': lr_model
}

with open('ensemble_models.pkl', 'wb') as f:
    pickle.dump(models, f)

print("Models successfully saved to 'ensemble_models.pkl'!")