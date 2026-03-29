import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("business_data.csv")

# 1. Descriptive Statistics
print("Mean:", df['Sales'].mean())
print("Median:", df['Sales'].median())
print("Std Dev:", df['Sales'].std())

# 2. Correlation
corr = df['Sales'].corr(df['Marketing_Spend'])
print("Correlation:", corr)

# 3. Hypothesis Test
south = df[df['Region']=='South']['Sales']
north = df[df['Region']=='North']['Sales']

t_stat, p_value = stats.ttest_ind(south, north)
print("T-test p-value:", p_value)

with open("hypothesis_tests_results.txt","w") as f:
    f.write(f"P-value: {p_value}")

# 4. Confidence Interval
mean = np.mean(df['Sales'])
sem = stats.sem(df['Sales'])
margin = sem * stats.t.ppf((1+0.95)/2, len(df)-1)

print("Confidence Interval:", mean-margin, mean+margin)

# 5. Regression
slope, intercept, r, p, std = stats.linregress(
    df['Marketing_Spend'], df['Sales']
)

print("R-squared:", r**2)

# 6. Graphs
sns.histplot(df['Sales'], kde=True)
plt.title("Sales Distribution")
plt.savefig("sales_histogram.png")
plt.clf()

sns.heatmap(df[['Sales','Marketing_Spend']].corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")