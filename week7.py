# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load and Explore the Dataset (Task 1)
try:
    # Load iris dataset
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame

    # Display first few rows
    print("First five rows of the dataset:")
    print(df.head())

    # Display structure (data types and non-null values)
    print("\nDataset Information:")
    print(df.info())

    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Clean dataset: drop missing values if any
    df = df.dropna()

except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis

# Compute summary statistics
print("\nSummary statistics:")
print(df.describe())

# Add readable species names
df["species"] = df["target"].map(dict(enumerate(iris_data.target_names)))

# Group by species and compute mean of numerical columns
print("\nMean values by species:")
print(df.groupby("species").mean(numeric_only=True))

# Task 3: Data Visualization

# Set visual style
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# Line chart: Petal length over index (as simulated time)
plt.plot(df.index, df["petal length (cm)"], label="Petal Length", color='blue')
plt.title("Petal Length Over Index")
plt.xlabel("Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# Bar chart: Average sepal width per species
df.groupby("species")["sepal width (cm)"].mean().plot(kind="bar", color="skyblue")
plt.title("Average Sepal Width per Species")
plt.xlabel("Species")
plt.ylabel("Average Sepal Width (cm)")
plt.show()

# Histogram: Sepal length distribution
plt.hist(df["sepal length (cm)"], bins=10, color="lightgreen", edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter plot: Sepal Length vs Petal Length
sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="petal length (cm)",
    hue="species",
    palette="Set2"
)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
