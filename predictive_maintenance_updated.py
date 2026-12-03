
from ucimlrepo import fetch_ucirepo

# Load predictive maintenance dataset
dataset = fetch_ucirepo(id=601)

# Separate inputs and targets
X = dataset.data.features
y = dataset.data.targets["Machine failure"]

# Examine dataset
print("Dataset shape:", X.shape)
print("\nInput features:")
print(X.columns.tolist())

print("\nMachine failure distribution:")
print(y.value_counts())

print("\nMissing values:")
print(X.isnull().sum())



from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Identify feature types
categorical_features = ["Type"]

numerical_features = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]

# Prepare the data for machine learning
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Display results
print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\nTraining failure distribution:")
print(y_train.value_counts())

print("\nTesting failure distribution:")
print(y_test.value_counts())

print("\nProcessed training data shape:",
      X_train_processed.shape)


# -----------------------------------------
# MODEL 1: LOGISTIC REGRESSION
# -----------------------------------------

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Create the Logistic Regression model
log_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Train the model using training data
log_model.fit(X_train_processed, y_train)

# Predict machine failures using testing data
log_predictions = log_model.predict(X_test_processed)

# Evaluate model performance
log_accuracy = accuracy_score(y_test, log_predictions)
log_precision = precision_score(y_test, log_predictions,
                                zero_division=0)
log_recall = recall_score(y_test, log_predictions,
                          zero_division=0)
log_f1 = f1_score(y_test, log_predictions,
                  zero_division=0)

# Display results
print("\n--- LOGISTIC REGRESSION RESULTS ---")
print("Accuracy:", round(log_accuracy, 4))
print("Precision:", round(log_precision, 4))
print("Recall:", round(log_recall, 4))
print("F1 Score:", round(log_f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, log_predictions))

print("\nClassification Report:")
print(classification_report(y_test, log_predictions,
                            zero_division=0))


# -----------------------------------------
# MODEL 2: DECISION TREE
# -----------------------------------------

from sklearn.tree import DecisionTreeClassifier

# Create Decision Tree model
tree_model = DecisionTreeClassifier(
    max_depth=5,
    class_weight="balanced",
    random_state=42
)

# Train Decision Tree
tree_model.fit(X_train_processed, y_train)

# Predict failures
tree_predictions = tree_model.predict(X_test_processed)

# Evaluate model
tree_accuracy = accuracy_score(y_test, tree_predictions)
tree_precision = precision_score(
    y_test, tree_predictions, zero_division=0
)
tree_recall = recall_score(
    y_test, tree_predictions, zero_division=0
)
tree_f1 = f1_score(
    y_test, tree_predictions, zero_division=0
)

# Display results
print("\n--- DECISION TREE RESULTS ---")
print("Accuracy:", round(tree_accuracy, 4))
print("Precision:", round(tree_precision, 4))
print("Recall:", round(tree_recall, 4))
print("F1 Score:", round(tree_f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, tree_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test, tree_predictions, zero_division=0
))


# -----------------------------------------
# MODEL 3: NEURAL NETWORK
# -----------------------------------------

from sklearn.neural_network import MLPClassifier

# Create Neural Network model
nn_model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    max_iter=500,
    early_stopping=True,
    random_state=42
)

# Train Neural Network
nn_model.fit(X_train_processed, y_train)

# Predict failures
nn_predictions = nn_model.predict(X_test_processed)

# Evaluate model
nn_accuracy = accuracy_score(y_test, nn_predictions)
nn_precision = precision_score(
    y_test, nn_predictions, zero_division=0
)
nn_recall = recall_score(
    y_test, nn_predictions, zero_division=0
)
nn_f1 = f1_score(
    y_test, nn_predictions, zero_division=0
)

# Display results
print("\n--- NEURAL NETWORK RESULTS ---")
print("Accuracy:", round(nn_accuracy, 4))
print("Precision:", round(nn_precision, 4))
print("Recall:", round(nn_recall, 4))
print("F1 Score:", round(nn_f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, nn_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test, nn_predictions, zero_division=0
))




# PARTS 6–13: Additional experiments and report outputs
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_sample_weight

OUT = Path('results')
OUT.mkdir(exist_ok=True)
models = {'Logistic regression': log_model, 'Decision tree': tree_model, 'Neural network': nn_model}

def metrics(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y_true,pred), precision=precision_score(y_true,pred,zero_division=0), recall=recall_score(y_true,pred,zero_division=0), f1=f1_score(y_true,pred,zero_division=0), TN=tn, FP=fp, FN=fn, TP=tp)

def save_table(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (name+'.csv'), index=False)
    print('\n--- '+name+' ---\n', df.to_string(index=False))
    return df

def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / (name+'.png'), dpi=200, bbox_inches='tight')
    plt.close()

# 6. Original held-out results and majority baseline
baseline = DummyClassifier(strategy='most_frequent').fit(X_train_processed,y_train)
all_models = {'Majority baseline': baseline, **models}
results = save_table('test_results', [dict(model=name, **metrics(y_test,m.predict(X_test_processed))) for name,m in all_models.items()])

# 7. Validation experiments: preprocessing is fitted separately in each fold.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
from sklearn.metrics import make_scorer
scoring = {'accuracy':'accuracy', 'precision':make_scorer(precision_score,zero_division=0), 'recall':make_scorer(recall_score,zero_division=0), 'f1':make_scorer(f1_score,zero_division=0)}
def pipeline(model, prep=preprocessor):
    return Pipeline([('preprocess',clone(prep)),('model',clone(model))])

def cv_row(name, model, data=X_train, prep=preprocessor):
    scores = cross_validate(pipeline(model,prep),data,y_train,cv=cv,scoring=scoring,error_score='raise')
    return dict(setting=name, **{k:np.mean(scores['test_'+k]) for k in scoring}, f1_std=np.std(scores['test_f1'],ddof=1))

depths = save_table('tree_depth_validation',[cv_row(str(d),clone(tree_model).set_params(max_depth=d)) for d in [2,3,5,10,None]])

# 8. Class balancing: MLP sample weights require scikit-learn >= 1.7.
# Disable early stopping for BOTH MLP variants to isolate weighting and avoid
# accuracy-based early stopping obscuring the comparison.
rows=[]
for name,m in [('Logistic regression',log_model),('Decision tree',tree_model)]:
    for weight in [None,'balanced']:
        rows.append(cv_row(name+' / '+str(weight),clone(m).set_params(class_weight=weight)))
for balanced in [False,True]:
    fold_metrics=[]
    for tr,va in cv.split(X_train,y_train):
        p=clone(preprocessor)
        a=p.fit_transform(X_train.iloc[tr]); b=p.transform(X_train.iloc[va])
        yt=y_train.iloc[tr]
        m=clone(nn_model).set_params(early_stopping=False)
        kwargs={'sample_weight':compute_sample_weight('balanced',yt)} if balanced else {}
        m.fit(a,yt,**kwargs)
        fold_metrics.append(metrics(y_train.iloc[va],m.predict(b)))
    rows.append(dict(setting='MLP / '+('balanced weights' if balanced else 'unweighted'),**{k:np.mean([r[k] for r in fold_metrics]) for k in scoring},f1_std=np.std([r['f1'] for r in fold_metrics],ddof=1)))
balance=save_table('class_balance_validation',rows)

# 9. Importance of features in the original fitted tree
importance=save_table('tree_feature_importance',[dict(feature=f,importance=v) for f,v in zip(preprocessor.get_feature_names_out(),tree_model.feature_importances_)])
importance.sort_values('importance').plot.barh(x='feature',y='importance',legend=False)
plt.xlabel('Impurity-based importance'); save_plot('feature_importance')

# 10. Engineering features: compare original and expanded inputs on same folds.
def engineering_features(data):
    data=data.copy()
    data['Mechanical power']=data['Torque']*data['Rotational speed']*2*np.pi/60
    data['Temperature difference']=data['Process temperature']-data['Air temperature']
    return data
X_eng=engineering_features(X_train)
eng_prep=ColumnTransformer([('num',StandardScaler(),numerical_features+['Mechanical power','Temperature difference']),('cat',OneHotEncoder(handle_unknown='ignore'),categorical_features)])
rows=[]
for name,m in models.items():
    rows.append(cv_row(name+' / original',m))
    rows.append(cv_row(name+' / engineered',m,X_eng,eng_prep))
features=save_table('feature_engineering_validation',rows)

# 11. Out-of-fold probabilities for threshold and precision-recall analysis.
# These are training-set validation predictions, not test-set tuning.
rows=[]
fig,ax=plt.subplots()
for name,m in models.items():
    prob=cross_val_predict(pipeline(m),X_train,y_train,cv=cv,method='predict_proba')[:,1]
    ap=average_precision_score(y_train,prob)
    PrecisionRecallDisplay.from_predictions(y_train,prob,name=name,ax=ax)
    for threshold in [0.1,0.2,0.3,0.4,0.5]:
        rows.append(dict(model=name,threshold=threshold,average_precision=ap,**metrics(y_train,(prob>=threshold).astype(int))))
ax.axhline(y_train.mean(),linestyle='--',color='gray',label='Failure prevalence'); ax.legend(); save_plot('precision_recall_validation')
thresholds=save_table('threshold_validation',rows)

# 12. Hypothetical maintenance costs on original test predictions.
FP_COST=100; FN_COST=5000
costs=results[['model','FP','FN']].copy()
costs['assumed_FP_cost']=FP_COST; costs['assumed_FN_cost']=FN_COST
costs['total_cost']=costs.FP*FP_COST+costs.FN*FN_COST
save_table('maintenance_cost',costs.to_dict('records'))

# 13. Reproducible figures
pd.Series(y).value_counts().sort_index().rename(index={0:'Normal',1:'Failure'}).plot.bar(rot=0)
plt.ylabel('Observations'); plt.title('Dataset class distribution'); save_plot('class_distribution')
results.set_index('model')[list(scoring)].mul(100).plot.bar(rot=15,figsize=(10,5))
plt.ylabel('Percentage'); save_plot('model_comparison')
for name,m in all_models.items():
    ConfusionMatrixDisplay.from_predictions(y_test,m.predict(X_test_processed),display_labels=['Normal','Failure'],cmap='Blues')
    plt.title(name); save_plot('confusion_'+name.lower().replace(' ','_'))
plt.plot(range(1,len(nn_model.loss_curve_)+1),nn_model.loss_curve_)
plt.xlabel('Epoch'); plt.ylabel('Training loss'); save_plot('neural_network_loss')
for df,name in [(depths,'tree_depth'),(balance,'class_balance'),(features,'feature_engineering')]:
    df.set_index('setting')[['precision','recall','f1']].plot.bar(rot=25,figsize=(11,5))
    plt.ylabel('Mean validation score'); save_plot(name)
plt.figure(figsize=(8,5))
for name,group in thresholds.groupby('model'):
    plt.plot(group.threshold,group.f1,marker='o',label=name)
plt.xlabel('Threshold'); plt.ylabel('Out-of-fold F1'); plt.legend(); save_plot('threshold_f1')
print('\nFinished. Tables and figures saved to:',OUT.resolve())
