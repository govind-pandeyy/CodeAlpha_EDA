import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df = pd.read_csv("titanic.csv")
print(df.info())
print(df.describe(include="all"))
print("\nMissing Values:")
print(df.isnull().sum())
sns.countplot(x="Survived", data=df)
plt.show()
plt.tight_layout()
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Distribution")
plt.show()
#survival distribution
sns.countplot(x="Survived", data=df)
plt.title("Survival Distribution")
plt.tight_layout()
plt.savefig("survival_distribution.png")
plt.close()
#survival by gender
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.tight_layout()
plt.savefig("survival_by_gender.png")
plt.close()
#survival by  passenger class
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.tight_layout()
plt.savefig("survival_by_class.png")
plt.close()
#age distribution
sns.histplot(df["Age"], bins=30)
plt.title("Age Distribution")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.close()
#correlation matrix
numeric_df = df.select_dtypes(include=["number"])
sns.heatmap(numeric_df.corr(),
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_matrix.png")
plt.close()