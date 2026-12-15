# California Housing Price Prediction — Regression Analysis

## Objective
This project evaluates and compares five supervised regression algorithms on the **California Housing** dataset to predict median house values based on regional housing and demographic features.

##  Language Used
* **Python**: The core programming language used to write the data cleaning, preprocessing, and machine learning scripts.
* **Jupyter Notebook**: The interactive environment used to organize code, visual charts, and written explanations together in a single document.


##  Libraries Used 
* **NumPy & Pandas**: Used to structure the dataset into tables, perform mathematical transformations, and clean outliers.
* **Matplotlib & Seaborn**: Used to generate boxplots for detecting outliers and heatmaps for checking correlations between features.
* **Scikit-learn**: Used to load the California Housing dataset, split and scale the features, build all five regression models, and calculate evaluation metrics.

  
## Dataset
* **Source:** `fetch_california_housing` from `sklearn.datasets`
* **Features:** Median Income (`MedInc`), House Age (`HouseAge`), Average Rooms (`AveRooms`), Average Bedrooms (`AveBedrms`), Population (`Population`), Average Occupancy (`AveOccup`), Latitude (`Latitude`), and Longitude (`Longitude`)
* **Target:** Median House Value (`MedHouseVal`)


## Workflow & Preprocessing
1. **Data Inspection & Cleaning:** Converted the dataset into a pandas DataFrame and verified there were no missing values or duplicate rows.
2. **Outlier Handling:** Inspected skewed features using boxplots and removed extreme outliers using the Interquartile Range (IQR) method on average rooms, average bedrooms, and average occupancy.
3. **Train-Test Split:** Split the cleaned dataset into training and testing sets before applying transformations to prevent data leakage.
4. **Skewness Correction:** Applied a log transformation to `Population` and a square-root transformation to `MedInc` to reduce right skewness.
5. **Multicollinearity Check:** Reviewed a correlation heatmap across features and retained both `Latitude` and `Longitude` because they jointly define geographic location.
6. **Feature Scaling:** Standardized the input features using `StandardScaler` so distance- and margin-based models treat all features on an equal scale.


## Models Implemented
* **Linear Regression:** Finds a best-fit straight line across input features to predict continuous values. Serves as a simple baseline, though it cannot capture non-linear curves.
* **Decision Tree Regressor:** Splits data step by step using feature rules in a tree structure to reach a predicted value at the leaf nodes. Easy to interpret, though prone to overfitting on unseen data.
* **Random Forest Regressor:** An ensemble method that trains multiple decision trees on random subsets of the data and averages their predictions to improve accuracy and reduce overfitting.
* **Gradient Boosting Regressor:** Builds decision trees sequentially, where each new tree learns to correct the prediction errors left by previous trees.
* **Support Vector Regressor (SVR):** Fits a prediction curve within a tolerance margin where small errors are ignored, relying on boundary points and scaled features to model non-linear patterns.


## Evaluation & Key Findings
All models were evaluated on the test set using **Mean Squared Error (MSE)**, **Mean Absolute Error (MAE)**, and **R-squared ($R^2$)**.

* **Overall Ranking (Best to Worst):**
  1. **Random Forest Regressor**
  2. **Gradient Boosting Regressor**
  3. **Support Vector Regressor (SVR)**
  4. **Linear Regression**
  5. **Decision Tree Regressor**

* **Best-Performing Model — Random Forest Regressor:** Delivered the lowest prediction errors and the highest $R^2$ score. Averaging predictions across many independent trees captured non-linear housing patterns while preventing overfitting.
* **Worst-Performing Model — Decision Tree Regressor:** Showed the highest MSE and lowest $R^2$ score. Because a single tree makes overly specific splits on the training set, it overfits and generalizes poorly to new data.


  
