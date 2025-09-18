# ----------------------------------------------------
# Analyzing Data with Pandas and Visualizing with Matplotlib
# Dataset: Iris dataset (from sklearn)
# ----------------------------------------------------

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ----------------------------------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------------------------------

try:
    # Load iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # pandas DataFrame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # add species column

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # Dataset structure
    print("Dataset info:")
    print(df.info(), "\n")

    # Check missing values
    print("Missing values per column:")
    print(df.isnull().sum(), "\n")

    # Clean dataset (no missing values here, but if there were we could drop or fill them)
    df = df.dropna()

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"Unexpected error: {e}")

# ----------------------------------------------------
# Task 2: Basic Data Analysis
# ----------------------------------------------------

# Basic statistics
print("Basic statistics of numerical columns:")
print(df.describe(), "\n")

# Group by species and compute mean of numerical columns
grouped = df.groupby("species").mean()
print("Mean values grouped by species:")
print(grouped, "\n")

# Observations
print("Observations:")
print("- Setosa species has the smallest petal measurements.")
print("- Virginica species tends to have the largest petal/sepal lengths and widths.")
print("- Versicolor is generally intermediate between Setosa and Virginica.\n")

# ----------------------------------------------------
# Task 3: Data Visualization
# ----------------------------------------------------

sns.set_style("whitegrid")  # better style

# 1. Line chart (simulating a time series using index)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart: Sepal Length Over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator=np.mean)
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (relationship between sepal length and petal length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
