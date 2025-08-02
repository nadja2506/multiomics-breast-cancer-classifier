# Multi-Omics Breast Cancer Classifier 🧬🎗️

## Project Overview

This project focuses on developing a machine learning classifier to predict breast cancer subtypes using multi-omics data. Multi-omics refers to integrating various biological data types—such as mRNA expression, DNA methylation, miRNA expression, and copy number variations (CNV)—to gain a comprehensive understanding of cancer biology. Predicting breast cancer subtypes accurately can improve diagnosis, treatment plans, and patient outcomes.

## Why This Project is Important

Breast cancer is highly heterogeneous, meaning it varies significantly among patients. Traditional diagnostic methods often rely on single data types, which may miss subtle but crucial biological signals. By combining multiple omics data sources, this project aims to capture a fuller picture of tumor biology, leading to more precise and robust classification. This approach can contribute to personalized medicine and better therapeutic strategies in oncology.

### 📊 Data

This project uses the **MLOmics Cancer Multi-Omics Database for Machine Learning**, which contains preprocessed and harmonized multi-omics data for various cancer types.

- **Source:** [MLOmics Cancer Multi-Omics Dataset on Figshare](https://figshare.com/articles/dataset/MLOmics_Cancer_Multi-Omics_Database_for_Machine_Learning/28729127/2?file=54815192)
- **Included modalities:** mRNA expression, DNA methylation, and copy number variation (CNV)
- **Format:** CSV files
- **Cancer type used:** Breast Cancer (BRCA)

## What We Did: Step-by-Step

1. **Data Loading**  
   Loaded four separate omics datasets (`mRNA`, `Methy` (methylation), `miRNA`, and `CNV`) along with the breast cancer subtype labels.

2. **Data Preprocessing**  
   - Transposed datasets to align samples as rows.  
   - Cleaned missing values and ensured consistent indexing across datasets.  
   - Added prefixes to feature names by omics type for clarity.

3. **Data Integration**  
   Combined all omics data into a single dataframe, creating a comprehensive feature set for each sample.

4. **Data Scaling**  
   Standardized features using `StandardScaler` to ensure each feature has zero mean and unit variance, improving model convergence.

5. **Feature Selection**  
   Used `SelectKBest` with ANOVA F-test to select the top 500 most relevant features, reducing dimensionality and noise.

6. **Data Splitting**  
   Split the dataset into training (80%) and testing (20%) sets, using stratified sampling to maintain subtype distribution.

7. **Model Training and Evaluation**  
   - Trained a **Random Forest Classifier** with hyperparameters tuned for balance and depth control.  
   - Trained an **XGBoost Classifier** configured for multi-class classification.  
   - Evaluated both models using accuracy, precision, recall, F1-score, and confusion matrices.

8. **Visualization**  
   Generated and saved confusion matrix heatmaps for both models, allowing visual inspection of classification performance.

## Results Summary 📊

| Model           | Accuracy | Macro F1-score | Notes                          |
|-----------------|----------|----------------|--------------------------------|
| Random Forest   | 87.4%    | 0.83           | Strong overall, lower recall for class 3 |
| XGBoost        | 90.4%    | 0.86           | Best performance, improved recall especially for minority classes |

- Both models performed well, with XGBoost slightly outperforming Random Forest.
- Confusion matrices highlight where misclassifications occur, helping identify classes needing further investigation or data augmentation.

## How to Run

1. Clone the repository and navigate to the project folder.
2. Ensure you have Python 3.7+ installed.
3. Install the required Python libraries:
   ```bash
   pip install -r requirements.txt
4. Run the main script:
  python main.py
5. Outputs will include accuracy, classification reports, and confusion matrix images saved as confusion_matrix_rf.png and confusion_matrix_xgb.png.

## Future Directions 🚀

- **Feature Importance Analysis:** Visualize and interpret which molecular features contribute most to classification.

- **Hyperparameter Optimization:** Use techniques like GridSearchCV or Bayesian optimization to fine-tune models.

- **Deep Learning Models:** Explore neural network architectures for multi-omics integration.

- **Expanded Datasets:** Incorporate additional samples and omics layers to improve robustness.

- **Clinical Validation:** Collaborate with clinicians to validate model predictions on independent patient cohorts.

## Summary

This project showcases a complete pipeline for multi-omics breast cancer subtype classification using machine learning. By integrating diverse molecular data and applying robust feature selection and classification methods, it demonstrates improved predictive accuracy critical for advancing personalized oncology.


