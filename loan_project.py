# ============================================================
# PROJECT TITLE  : Loan Prediction Using Machine Learning
# AUTHOR         : Sayyad Aman Quadri Chisty
# DATE           : April 2026
# DESCRIPTION    : This project applies Inferential Statistics
#                  and Supervised Machine Learning to predict
#                  whether a loan will be Approved or Rejected
# DATASET        : Loan Prediction Dataset (Kaggle)
# ============================================================

# ------------------------------------------------------------
# IMPORTING LIBRARIES
# ------------------------------------------------------------

import pandas as pd                          # Data manipulation
import numpy as np                           # Numerical operations
import matplotlib.pyplot as plt              # Visualization
import seaborn as sns                        # Advanced visualization
from scipy import stats                      # Statistical tests
from sklearn.preprocessing import LabelEncoder               # Encoding
from sklearn.feature_selection import SelectKBest, chi2      # Feature selection
from sklearn.model_selection import train_test_split         # Data splitting
from sklearn.linear_model import LogisticRegression          # ML Model 1
from sklearn.tree import DecisionTreeClassifier              # ML Model 2
from sklearn.metrics import (accuracy_score,                 # Evaluation
                             confusion_matrix,
                             roc_auc_score,
                             classification_report)
from imblearn.over_sampling import SMOTE                     # Class imbalance
import os
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------------------
# SETTING WORKING DIRECTORY
# ------------------------------------------------------------

os.chdir(r'C:\Users\sayya\OneDrive\Desktop\loan_project')

# Create graphs folder if it doesn't exist
if not os.path.exists('graphs'):
    os.makedirs('graphs')
    print(" Graphs folder created!")

# ------------------------------------------------------------
# HELPER FUNCTION - Save Plots
# ------------------------------------------------------------

def save_plot(filename):
    """Save plot to graphs folder"""
    plt.tight_layout()
    plt.savefig(f'graphs/{filename}', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"    Saved: graphs/{filename}")

# ============================================================
# PHASE 1 - DATA LOADING & EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n" + "="*60)
print("   PHASE 1 - DATA LOADING & EXPLORATORY DATA ANALYSIS")
print("="*60)

# ------------------------------------------------------------
# 1.1 Load Dataset
# ------------------------------------------------------------

df = pd.read_csv('train.csv')

print(f"\n Dataset Loaded Successfully!")
print(f"   Rows    : {df.shape[0]}")
print(f"   Columns : {df.shape[1]}")

# ------------------------------------------------------------
# 1.2 First Look at Data
# ------------------------------------------------------------

print("\n Column Names:")
print("   ", df.columns.tolist())

print("\n First 5 Rows of Dataset:")
print(df.head().to_string())

print("\n Data Types of Each Column:")
print(df.dtypes.to_string())

# ------------------------------------------------------------
# 1.3 Basic Statistical Summary
# ------------------------------------------------------------

print("\n Statistical Summary (Numerical Columns):")
print(df.describe().to_string())

# ------------------------------------------------------------
# 1.4 Missing Values Analysis
# ------------------------------------------------------------

print("\n Missing Values in Each Column:")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct.round(2)
})
print(missing_df[missing_df['Missing Count'] > 0].to_string())

# ------------------------------------------------------------
# 1.5 Target Variable Analysis
# ------------------------------------------------------------

print("\n Loan Status Distribution (Target Variable):")
print(df['Loan_Status'].value_counts())
print(f"\n   Approval Rate : {(df['Loan_Status']=='Y').mean()*100:.2f}%")
print(f"   Rejection Rate: {(df['Loan_Status']=='N').mean()*100:.2f}%")

# ------------------------------------------------------------
# 1.6 Visualizations
# ------------------------------------------------------------

print("\n Generating EDA Plots...")

# Plot 1 - Loan Status Distribution
plt.figure(figsize=(6,4))
df['Loan_Status'].value_counts().plot(
    kind='bar', color=['#2ecc71','#e74c3c'])
plt.title('Loan Approval Status Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Loan Status (Y=Approved, N=Rejected)')
plt.ylabel('Number of Applications')
plt.xticks(rotation=0)
save_plot('01_loan_status.png')

# Plot 2 - Education vs Loan Status
plt.figure(figsize=(7,4))
sns.countplot(x='Education', hue='Loan_Status', data=df,
              palette=['#e74c3c','#2ecc71'])
plt.title('Education Level vs Loan Status', fontsize=14, fontweight='bold')
plt.xlabel('Education Level')
plt.ylabel('Number of Applications')
plt.legend(title='Loan Status', labels=['Rejected','Approved'])
save_plot('02_education_vs_loan.png')

# Plot 3 - Applicant Income Distribution
plt.figure(figsize=(8,4))
sns.histplot(df['ApplicantIncome'], bins=30, kde=True, color='#3498db')
plt.title('Applicant Income Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Applicant Income')
plt.ylabel('Frequency')
save_plot('03_income_distribution.png')

# Plot 4 - Loan Amount Distribution
plt.figure(figsize=(8,4))
sns.histplot(df['LoanAmount'].dropna(), bins=30, kde=True, color='#9b59b6')
plt.title('Loan Amount Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Loan Amount (in thousands)')
plt.ylabel('Frequency')
save_plot('04_loan_amount_distribution.png')

print("\n PHASE 1 COMPLETE!")

# ============================================================
# PHASE 2 - HYPOTHESIS TESTING (INFERENTIAL STATISTICS) 
# ============================================================

print("\n" + "="*60)
print("   PHASE 2 - HYPOTHESIS TESTING (INFERENTIAL STATISTICS)")
print("="*60)

print("""
   We perform 3 statistical tests to validate assumptions:
   1. T-Test      → Income difference between approved/rejected
   2. Chi-Square  → Relationship between Education & Loan Status
   3. ANOVA       → Loan Amount difference across income groups
   
   Decision Rule: If P-Value < 0.05 → Reject Null Hypothesis
""")

# ------------------------------------------------------------
# 2.1 T-TEST
# ------------------------------------------------------------

print("-"*60)
print("   TEST 1 : TWO-SAMPLE T-TEST")
print("-"*60)

print("""
   Null Hypothesis     (H0): There is NO significant difference
                             in Applicant Income between Approved
                             and Rejected loans
   Alternative Hypothesis  (H1): There IS a significant difference
                             in Applicant Income between Approved
                             and Rejected loans
""")

approved_income = df[df['Loan_Status'] == 'Y']['ApplicantIncome']
rejected_income = df[df['Loan_Status'] == 'N']['ApplicantIncome']

print(f"   Mean Income (Approved) : {approved_income.mean():.2f}")
print(f"   Mean Income (Rejected) : {rejected_income.mean():.2f}")

t_stat, p_ttest = stats.ttest_ind(approved_income, rejected_income)

print(f"\n   T-Statistic : {t_stat:.4f}")
print(f"   P-Value     : {p_ttest:.4f}")

if p_ttest < 0.05:
    print("\n    Result: REJECT Null Hypothesis (P < 0.05)")
    print("   Conclusion: Income IS significantly different!")
else:
    print("\n    Result: FAIL TO REJECT Null Hypothesis (P > 0.05)")
    print("   Conclusion: Income is NOT significantly different!")

plt.figure(figsize=(8,5))
sns.boxplot(x='Loan_Status', y='ApplicantIncome', data=df,
            palette=['#e74c3c','#2ecc71'])
plt.title(f'T-Test: Applicant Income vs Loan Status\n(T={t_stat:.4f}, P={p_ttest:.4f})',
          fontsize=13, fontweight='bold')
plt.xlabel('Loan Status (N=Rejected, Y=Approved)')
plt.ylabel('Applicant Income')
save_plot('05_ttest_income.png')

# ------------------------------------------------------------
# 2.2 CHI-SQUARE TEST
# ------------------------------------------------------------

print("\n" + "-"*60)
print("   TEST 2 : CHI-SQUARE TEST")
print("-"*60)

print("""
   Null Hypothesis     (H0): Education level has NO significant
                             relationship with Loan Status
   Alternative Hypothesis  (H1): Education level HAS a significant
                             relationship with Loan Status
""")

contingency_table = pd.crosstab(df['Education'], df['Loan_Status'])
print("   Contingency Table:")
print(contingency_table.to_string())

chi2_stat, p_chi2, dof, expected = stats.chi2_contingency(contingency_table)

print(f"\n   Chi-Square Statistic : {chi2_stat:.4f}")
print(f"   P-Value              : {p_chi2:.4f}")
print(f"   Degrees of Freedom   : {dof}")

if p_chi2 < 0.05:
    print("\n    Result: REJECT Null Hypothesis (P < 0.05)")
    print("   Conclusion: Education IS significantly related to Loan Status!")
else:
    print("\n    Result: FAIL TO REJECT Null Hypothesis (P > 0.05)")
    print("   Conclusion: Education is NOT significantly related to Loan Status!")

plt.figure(figsize=(7,5))
sns.countplot(x='Education', hue='Loan_Status', data=df,
              palette=['#e74c3c','#2ecc71'])
plt.title(f'Chi-Square: Education vs Loan Status\n(χ²={chi2_stat:.4f}, P={p_chi2:.4f})',
          fontsize=13, fontweight='bold')
plt.xlabel('Education Level')
plt.ylabel('Number of Applications')
plt.legend(title='Loan Status', labels=['Rejected','Approved'])
save_plot('06_chisquare_education.png')

# ------------------------------------------------------------
# 2.3 ANOVA TEST
# ------------------------------------------------------------

print("\n" + "-"*60)
print("   TEST 3 : ONE-WAY ANOVA TEST")
print("-"*60)

print("""
   Null Hypothesis     (H0): Mean Loan Amount is the SAME
                             across Low, Mid and High Income groups
   Alternative Hypothesis  (H1): Mean Loan Amount is DIFFERENT
                             across at least one income group
""")

df['Income_Group'] = pd.qcut(df['ApplicantIncome'], q=3,
                              labels=['Low Income','Mid Income','High Income'])
df_anova = df.dropna(subset=['LoanAmount'])

low  = df_anova[df_anova['Income_Group'] == 'Low Income']['LoanAmount']
mid  = df_anova[df_anova['Income_Group'] == 'Mid Income']['LoanAmount']
high = df_anova[df_anova['Income_Group'] == 'High Income']['LoanAmount']

print(f"   Mean Loan Amount:")
print(f"   Low Income  Group : {low.mean():.2f}")
print(f"   Mid Income  Group : {mid.mean():.2f}")
print(f"   High Income Group : {high.mean():.2f}")

f_stat, p_anova = stats.f_oneway(low, mid, high)

print(f"\n   F-Statistic : {f_stat:.4f}")
print(f"   P-Value     : {p_anova:.4f}")

if p_anova < 0.05:
    print("\n    Result: REJECT Null Hypothesis (P < 0.05)")
    print("   Conclusion: Loan Amount IS significantly different across income groups!")
else:
    print("\n    Result: FAIL TO REJECT Null Hypothesis (P > 0.05)")
    print("   Conclusion: Loan Amount is NOT significantly different!")

plt.figure(figsize=(8,5))
sns.boxplot(x='Income_Group', y='LoanAmount', data=df_anova,
            palette='Set2',
            order=['Low Income','Mid Income','High Income'])
plt.title(f'ANOVA: Loan Amount by Income Group\n(F={f_stat:.4f}, P={p_anova:.4f})',
          fontsize=13, fontweight='bold')
plt.xlabel('Income Group')
plt.ylabel('Loan Amount (in thousands)')
save_plot('07_anova_income_groups.png')

# ------------------------------------------------------------
# 2.4 Hypothesis Testing Summary
# ------------------------------------------------------------

print("\n HYPOTHESIS TESTING SUMMARY:")
print("-"*60)
print(f"{'Test':<20} {'P-Value':<12} {'Result'}")
print("-"*60)
print(f"{'T-Test':<20} {p_ttest:<12.4f} {'Reject H0' if p_ttest<0.05 else 'Fail to Reject H0'}")
print(f"{'Chi-Square':<20} {p_chi2:<12.4f} {'Reject H0' if p_chi2<0.05 else 'Fail to Reject H0'}")
print(f"{'ANOVA':<20} {p_anova:<12.4f} {'Reject H0' if p_anova<0.05 else 'Fail to Reject H0'}")
print("-"*60)

print("\n PHASE 2 COMPLETE!")

# ============================================================
# PHASE 3 - DATA PREPROCESSING & FEATURE SELECTION
# ============================================================

print("\n" + "="*60)
print("   PHASE 3 - DATA PREPROCESSING & FEATURE SELECTION")
print("="*60)

# Reload fresh data
df = pd.read_csv('train.csv')

# ------------------------------------------------------------
# 3.1 Handle Missing Values
# ------------------------------------------------------------

print("\n Step 3.1 - Handling Missing Values...")

# Categorical columns → fill with Mode
cat_cols = ['Gender','Married','Dependents','Self_Employed',
            'Credit_History','Loan_Amount_Term']
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Numerical columns → fill with Median
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)

print("    All missing values handled!")
print(f"   Missing Values Remaining: {df.isnull().sum().sum()}")

# ------------------------------------------------------------
# 3.2 Encode Categorical Variables
# ------------------------------------------------------------

print("\n Step 3.2 - Encoding Categorical Variables...")

le = LabelEncoder()

# Label Encoding for binary columns
binary_cols = ['Gender','Married','Self_Employed','Loan_Status']
for col in binary_cols:
    df[col] = le.fit_transform(df[col])

# One-Hot Encoding for multi-class columns
df = pd.get_dummies(df, columns=['Education','Dependents'], drop_first=True)

# Drop ID column (not useful for prediction)
df.drop('Loan_ID', axis=1, inplace=True)

print(f"    Encoding complete!")
print(f"   Total Features after encoding: {df.shape[1]-1}")

# ------------------------------------------------------------
# 3.3 Feature Selection using SelectKBest
# ------------------------------------------------------------

print("\n Step 3.3 - Feature Selection (SelectKBest - Chi2)...")

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

# Convert and clean
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
X_abs = X.abs()

# Select Top 10 features
selector = SelectKBest(score_func=chi2, k=10)
selector.fit(X_abs, y)

feature_scores = pd.DataFrame({
    'Feature': X.columns,
    'Score'  : selector.scores_
}).sort_values('Score', ascending=False)

print("\n   Feature Importance Scores:")
print(feature_scores.to_string(index=False))

top_features = feature_scores.head(10)['Feature'].tolist()
print(f"\n    Top 10 Selected Features:")
for i, f in enumerate(top_features, 1):
    print(f"      {i}. {f}")

X_selected = X_abs[top_features].fillna(0)

plt.figure(figsize=(10,5))
sns.barplot(x='Score', y='Feature',
            data=feature_scores.head(10), palette='viridis')
plt.title('Top 10 Features by SelectKBest (Chi-Square Score)',
          fontsize=13, fontweight='bold')
plt.xlabel('Chi-Square Score')
plt.ylabel('Feature Name')
save_plot('08_feature_importance.png')

# ------------------------------------------------------------
# 3.4 Handle Class Imbalance using SMOTE
# ------------------------------------------------------------

print("\n Step 3.4 - Handling Class Imbalance using SMOTE...")

print(f"\n   Before SMOTE:")
print(f"   Approved (1): {(y==1).sum()}")
print(f"   Rejected (0): {(y==0).sum()}")

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_selected, y)

print(f"\n   After SMOTE:")
print(f"   Approved (1): {(y_resampled==1).sum()}")
print(f"   Rejected (0): {(y_resampled==0).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(10,4))
axes[0].pie(y.value_counts(), labels=['Approved','Rejected'],
            autopct='%1.1f%%', colors=['#2ecc71','#e74c3c'],
            startangle=90)
axes[0].set_title('Before SMOTE', fontweight='bold')

axes[1].pie(pd.Series(y_resampled).value_counts(),
            labels=['Approved','Rejected'],
            autopct='%1.1f%%', colors=['#2ecc71','#e74c3c'],
            startangle=90)
axes[1].set_title('After SMOTE', fontweight='bold')

plt.suptitle('Class Distribution: Before vs After SMOTE',
             fontsize=13, fontweight='bold')
save_plot('09_smote_distribution.png')

# Save preprocessed data
preprocessed_df = pd.DataFrame(X_resampled, columns=top_features)
preprocessed_df['Loan_Status'] = y_resampled
preprocessed_df.to_csv('preprocessed_data.csv', index=False)
print("\n    Preprocessed data saved as preprocessed_data.csv!")

print("\n PHASE 3 COMPLETE!")

# ============================================================
# PHASE 4 - MODEL TRAINING (SUPERVISED LEARNING)
# ============================================================

print("\n" + "="*60)
print("   PHASE 4 - MODEL TRAINING (SUPERVISED LEARNING)")
print("="*60)

# ------------------------------------------------------------
# 4.1 Train Test Split
# ------------------------------------------------------------

print("\n Step 4.1 - Train/Test Split (80% Train, 20% Test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled,
    test_size=0.2,
    random_state=42)

print(f"   Training Samples : {X_train.shape[0]}")
print(f"   Testing  Samples : {X_test.shape[0]}")
print(f"   Features         : {X_train.shape[1]}")

# ------------------------------------------------------------
# 4.2 Model 1 - Logistic Regression
# ------------------------------------------------------------

print("\n Step 4.2 - Training Model 1: Logistic Regression...")

lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)
y_prob_lr = lr_model.predict_proba(X_test)[:,1]

print("    Logistic Regression Training Complete!")

# ------------------------------------------------------------
# 4.3 Model 2 - Decision Tree
# ------------------------------------------------------------

print("\n Step 4.3 - Training Model 2: Decision Tree Classifier...")

dt_model = DecisionTreeClassifier(random_state=42, max_depth=5)
dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)
y_prob_dt = dt_model.predict_proba(X_test)[:,1]

print("    Decision Tree Training Complete!")

print("\n PHASE 4 COMPLETE!")

# ============================================================
# PHASE 5 - MODEL EVALUATION & COMPARISON
# ============================================================

print("\n" + "="*60)
print("   PHASE 5 - MODEL EVALUATION & COMPARISON")
print("="*60)

# ------------------------------------------------------------
# 5.1 Logistic Regression Evaluation
# ------------------------------------------------------------

print("\n Model 1: LOGISTIC REGRESSION")
print("-"*40)

lr_acc = accuracy_score(y_test, y_pred_lr)
lr_roc = roc_auc_score(y_test, y_prob_lr)

print(f"   Accuracy     : {lr_acc*100:.2f}%")
print(f"   ROC-AUC Score: {lr_roc:.4f}")
print("\n   Classification Report:")
print(classification_report(y_test, y_pred_lr,
      target_names=['Rejected','Approved']))

plt.figure(figsize=(6,4))
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Rejected','Approved'],
            yticklabels=['Rejected','Approved'])
plt.title(f'Confusion Matrix - Logistic Regression\nAccuracy: {lr_acc*100:.2f}%',
          fontsize=13, fontweight='bold')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
save_plot('10_cm_logistic_regression.png')

# ------------------------------------------------------------
# 5.2 Decision Tree Evaluation
# ------------------------------------------------------------

print("\n Model 2: DECISION TREE CLASSIFIER")
print("-"*40)

dt_acc = accuracy_score(y_test, y_pred_dt)
dt_roc = roc_auc_score(y_test, y_prob_dt)

print(f"   Accuracy     : {dt_acc*100:.2f}%")
print(f"   ROC-AUC Score: {dt_roc:.4f}")
print("\n   Classification Report:")
print(classification_report(y_test, y_pred_dt,
      target_names=['Rejected','Approved']))

plt.figure(figsize=(6,4))
cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Rejected','Approved'],
            yticklabels=['Rejected','Approved'])
plt.title(f'Confusion Matrix - Decision Tree\nAccuracy: {dt_acc*100:.2f}%',
          fontsize=13, fontweight='bold')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
save_plot('11_cm_decision_tree.png')

# ------------------------------------------------------------
# 5.3 Model Comparison
# ------------------------------------------------------------

print("\n FINAL MODEL COMPARISON")
print("="*60)
print(f"{'Model':<25} {'Accuracy':<15} {'ROC-AUC Score'}")
print("-"*60)
print(f"{'Logistic Regression':<25} {lr_acc*100:.2f}%{'':<9} {lr_roc:.4f}")
print(f"{'Decision Tree':<25} {dt_acc*100:.2f}%{'':<9} {dt_roc:.4f}")
print("-"*60)

fig, axes = plt.subplots(1, 2, figsize=(12,5))

# Accuracy comparison
bars1 = axes[0].bar(['Logistic\nRegression','Decision\nTree'],
                    [lr_acc*100, dt_acc*100],
                    color=['#2ecc71','#3498db'], width=0.4)
axes[0].set_title('Accuracy Comparison', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim([0, 110])
for bar, val in zip(bars1, [lr_acc*100, dt_acc*100]):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 val + 1, f'{val:.2f}%', ha='center', fontweight='bold')

# ROC-AUC comparison
bars2 = axes[1].bar(['Logistic\nRegression','Decision\nTree'],
                    [lr_roc, dt_roc],
                    color=['#2ecc71','#3498db'], width=0.4)
axes[1].set_title('ROC-AUC Score Comparison', fontsize=13, fontweight='bold')
axes[1].set_ylabel('ROC-AUC Score')
axes[1].set_ylim([0, 1.2])
for bar, val in zip(bars2, [lr_roc, dt_roc]):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 val + 0.01, f'{val:.4f}', ha='center', fontweight='bold')

plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
save_plot('12_model_comparison.png')

# ------------------------------------------------------------
# 5.4 Best Model Selection
# ------------------------------------------------------------

print("\n BEST MODEL SELECTION:")
print("-"*60)

if lr_roc > dt_roc:
    print("    Winner: LOGISTIC REGRESSION")
    print(f"   Accuracy     : {lr_acc*100:.2f}%")
    print(f"   ROC-AUC Score: {lr_roc:.4f}")
    print("   Reason: Higher ROC-AUC score means better ability")
    print("           to distinguish Approved vs Rejected loans")
else:
    print("    Winner: DECISION TREE CLASSIFIER")
    print(f"   Accuracy     : {dt_acc*100:.2f}%")
    print(f"   ROC-AUC Score: {dt_roc:.4f}")
    print("   Reason: Higher ROC-AUC score means better ability")
    print("           to distinguish Approved vs Rejected loans")

print("\n PHASE 5 COMPLETE!")

# ============================================================
# PROJECT SUMMARY
# ============================================================

print("\n" + "="*60)
print("   PROJECT SUMMARY")
print("="*60)
print("""
   Dataset       : Loan Prediction Dataset (614 records)
   Target        : Loan Status (Approved / Rejected)

   Statistical Tests:
   - T-Test      : Tested income difference (Approved vs Rejected)
   - Chi-Square  : Tested Education vs Loan Status relationship
   - ANOVA       : Tested Loan Amount across income groups

   ML Models Trained:
   - Logistic Regression
   - Decision Tree Classifier

   Preprocessing:
   - Missing value imputation
   - Label & One-Hot Encoding
   - Feature Selection (SelectKBest - Top 10)
   - Class Imbalance handling (SMOTE)
""")

print(f"   Final Results:")
print(f"   Logistic Regression → Accuracy: {lr_acc*100:.2f}% | ROC-AUC: {lr_roc:.4f}")
print(f"   Decision Tree       → Accuracy: {dt_acc*100:.2f}% | ROC-AUC: {dt_roc:.4f}")

print("\n All outputs saved in 'graphs' folder:")
graphs = [
    "01_loan_status.png",
    "02_education_vs_loan.png",
    "03_income_distribution.png",
    "04_loan_amount_distribution.png",
    "05_ttest_income.png",
    "06_chisquare_education.png",
    "07_anova_income_groups.png",
    "08_feature_importance.png",
    "09_smote_distribution.png",
    "10_cm_logistic_regression.png",
    "11_cm_decision_tree.png",
    "12_model_comparison.png"
]
for g in graphs:
    print(f"    {g}")

print("\n" + "="*60)
print("    PROJECT COMPLETE - LOAN PREDICTION USING ML")
print("="*60)

