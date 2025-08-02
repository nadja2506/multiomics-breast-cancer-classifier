import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.feature_selection import SelectKBest, f_classif
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

#Load the data
mRNA=pd.read_csv("cancer_data/mRNA.csv", index_col=0)
methy=pd.read_csv("cancer_data/Methy.csv", index_col=0)
miRNA=pd.read_csv("cancer_data/miRNA.csv", index_col=0)
cnv=pd.read_csv("cancer_data/cnv.csv", index_col=0)
labels=pd.read_csv("cancer_data/label_num.csv", header=None)

# Clean labels
if labels.iloc[0, 0] == 'Label':
  labels = labels.iloc[1:].reset_index(drop=True)
labels = labels.astype(int)

#Merge data sets
mRNA_T=mRNA.T
methy_T=methy.T
miRNA_T=miRNA.T
cnv_T=cnv.T
miRNA_T = miRNA_T.loc[:, miRNA_T.columns.notna()]
mRNA_T.columns = [f"mRNA_{col}" for col in mRNA_T.columns]
methy_T.columns = [f"methy_{col}" for col in methy_T.columns]
miRNA_T.columns = [f"miRNA_{col}" for col in miRNA_T.columns]
cnv_T.columns = [f"cnv_{col}" for col in cnv_T.columns]
combined_omics = mRNA_T.join([methy_T, miRNA_T, cnv_T], how="inner")
final_df=combined_omics.copy()
final_df["subtype"]=labels.values

#Data preprocessing and Data scaling
combined_omics_clean=combined_omics.dropna(axis=0)
scaler=StandardScaler()
combined_omics_scaled=scaler.fit_transform(combined_omics_clean)
combined_omics_scaled=pd.DataFrame(combined_omics_scaled, index=combined_omics_clean.index, columns=combined_omics_clean.columns)
labels_clean = labels.iloc[combined_omics_clean.index.map(lambda x: combined_omics.index.get_loc(x))]

#Feature selection
selector=SelectKBest(score_func=f_classif, k=500)
X_selected = selector.fit_transform(combined_omics_scaled, labels_clean.values.ravel())

#Split data into Training and Testing set
X=pd.DataFrame(X_selected, index=combined_omics_scaled.index)
Y=labels_clean
X_train, X_test, Y_train, Y_test= train_test_split(X, Y, test_size=0.2, random_state=42, stratify=labels_clean)

#Train the model using Random Forest Classifier
rf_model=RandomForestClassifier(
  n_estimators=1000,
  max_depth=10,
  min_samples_split=4,
  min_samples_leaf=2,
  class_weight="balanced",
  n_jobs=-1,
  random_state=42)
rf_model.fit(X_train, Y_train.values.ravel())
Y_pred = rf_model.predict(X_test)
print("\n==== Random Forest Results ====")
print("Accuracy score:", accuracy_score(Y_test, Y_pred))
print("Classification report:\n", classification_report(Y_test, Y_pred))

#Confusion matrix for Random Forest
cm_rf=confusion_matrix(Y_test, Y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(Y), yticklabels=np.unique(Y))
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("confusion_matrix_rf.png")
plt.close()


#Train the model using XGBC Classifier
xgb_model=XGBClassifier(
  objective="multi:softprob",
  num_class=5,
  n_estimators=500,
  learning_rate=0.1,
  max_depth=6,
  subsample=0.8,
  colsample_bytree=0.8,
  eval_metric="mlogloss",
  n_jobs=-1,
  random_state=42
)

xgb_model.fit(X_train, Y_train.values.ravel())
Y_pred_xgb=xgb_model.predict(X_test)

print("\n==== XGBoost Results ====")
print("Accuracy", accuracy_score(Y_test, Y_pred_xgb))
print("Classification report:", classification_report(Y_test, Y_pred_xgb))

#Confusion matrix for XGBoost
cm_xgb=confusion_matrix(Y_test, Y_pred_xgb)
plt.figure(figsize=(6,5))
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Greens', xticklabels=np.unique(Y), yticklabels=np.unique(Y))
plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("confusion_matrix_xgb.png")
plt.close()









