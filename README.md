Adult Income Classification Assignment

Problem statement
Build and compare five supervised classification models that predict whether a person's annual income is '>50K' or '<=50K' using the Adult Census Income dataset.

Dataset description
The dataset contains 14 predictor features and one binary target, 'income'. The predictors combine numerical attributes such as age, final sampling weight, education number, capital gain, capital loss and weekly working hours with categorical attributes such as work class, education, marital status, occupation, relationship, race, sex and native country. Missing values represented by '?' are converted to true missing values and imputed within the training pipeline.

Execution
1. Put 'adult.csv', 'adult_ml_assignment_solution.py' and 'requirements.txt' in the same directory.
2. Create a virtual environment: 'python -m venv .venv'.
3. Activate it. Linux: 'source .venv/bin/activate'; Windows: '.venv\\Scripts\\activate'.
4. Install dependencies: 'pip install -r requirements.txt'.
5. Run: 'python adult_ml_assignment_solution.py'.
6. Copy the printed comparison table and observations into this README after running on BITS Virtual Lab.

Preprocessing
- Remove leading and trailing spaces.
- Convert '?' and blank strings to missing values.
- Remove exact duplicate rows.
- Convert '<=50K' to 0 and '>50K' to 1.
- Use an 80:20 stratified train-test split with random seed 42.
- Impute numerical values using the training median.
- Standardize numerical features using training-set mean and standard deviation.
- Impute categorical values using the training mode.
- One-hot encode categorical variables and ignore unseen test categories.
- Fit all preprocessing only inside each model pipeline, preventing data leakage.

Models
1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors Classifier
4. Gaussian Naive Bayes Classifier
5. Random Forest Classifier

Results
Run the program and copy values from 'outputs/model_comparison.csv' here. Do not invent results because scores depend on the exact CSV version and duplicate handling.

Model observations template
- Logistic Regression: Treat as a strong linear baseline. Compare its AUC and MCC with the nonlinear models.
- Decision Tree: Check whether training flexibility causes weaker test performance, suggesting overfitting.
- kNN: Explain that distance-based prediction benefits from scaling but may be affected by one-hot encoded dimensionality and class imbalance.
- Naive Bayes: Note that its feature-independence and Gaussian assumptions are restrictive after one-hot encoding.
- Random Forest: Usually reduces the variance of a single tree. Identify it as winner only if the generated evidence, preferably MCC and AUC together, supports that conclusion.

Overall winner rule
Choose the model with the strongest MCC as the primary winner because MCC uses all four confusion-matrix outcomes and is informative for imbalanced binary classification. Use AUC and F1 as supporting evidence and discuss any trade-off between precision and recall.
