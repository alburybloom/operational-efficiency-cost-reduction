import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
np.random.seed(42)

n=5000
df = pd.DataFrame({
    'Patient_ID': range(1,n+1),
    'Age': np.random.randint(18,90,size=n),
    'Gender': np.random.choice([0,1], size=n),  # 0=Male, 1=Female
    'Length_of_Stay': np.random.randint(1,20,size=n),
    'ICU_Usage': np.random.choice([0,1], size=n, p=[0.75,0.25]),
    'Readmission_Rate': np.random.uniform(0,1,size=n),
    'Procedure_Cost': np.random.gamma(2, 1500, size=n),
    'Medication_Cost': np.random.gamma(2, 400, size=n),
})
df['Total_Cost'] = df['Procedure_Cost'] + df['Medication_Cost'] + 300*df['ICU_Usage'] + 120*df['Length_of_Stay']
df['Cost_Per_Day'] = df['Total_Cost'] / df['Length_of_Stay']

X = df[['Total_Cost','Length_of_Stay','ICU_Usage','Readmission_Rate']]
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

plt.figure(figsize=(8,5))
sns.scatterplot(x=df['Length_of_Stay'], y=df['Total_Cost'], hue=df['Cluster'])
plt.title('Patient Cost Clustering')
plt.tight_layout(); plt.savefig('cluster_scatter.png'); plt.close()

features = ['Age','Length_of_Stay','ICU_Usage','Readmission_Rate','Procedure_Cost','Medication_Cost']
X = df[features]; y = df['Total_Cost']
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
model = DecisionTreeRegressor(max_depth=5, random_state=42)
model.fit(Xtr,ytr); pred = model.predict(Xte)
mae = mean_absolute_error(yte, pred)
print(f'Mean Absolute Error: ${mae:.2f}')
df.to_csv('data/synthetic/hospital_operations_with_clusters.csv', index=False)
print('Outputs: cluster_scatter.png, data/synthetic/hospital_operations_with_clusters.csv')
