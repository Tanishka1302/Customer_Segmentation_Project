# -------------------------------
# CUSTOMER SEGMENTATION ANALYSIS
# -------------------------------

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Step 2: Load Dataset
df = pd.read_csv("OnlineRetail.csv", encoding="latin1")

# Step 3: Data Cleaning
df = df.dropna(subset=['CustomerID'])
df = df[df['Quantity'] > 0]
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# Step 4: Create RFM Table
snapshot_date = df['InvoiceDate'].max()
snapshot_date = pd.to_datetime(snapshot_date) + pd.Timedelta(days=1)
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

# Step 5: Handle skewed data (log transform + scale)
rfm[['Recency','Frequency','Monetary']] = np.log1p(rfm[['Recency','Frequency','Monetary']])
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency','Frequency','Monetary']])

# Step 6: Apply KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42)
# Drop rows with missing values before clustering
import numpy as np
rfm = rfm.replace([np.inf, -np.inf], np.nan)
rfm = rfm.dropna()

# Now re-scale again
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])

rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Step 7: Analyze cluster stats
cluster_summary = rfm.groupby('Cluster').mean().round(2)
print("\nCluster Summary:\n", cluster_summary)

# Step 8: Visualize clusters using PCA
pca = PCA(2)
pca_data = pca.fit_transform(rfm_scaled)
rfm['pca1'] = pca_data[:,0]
rfm['pca2'] = pca_data[:,1]

plt.figure(figsize=(8,6))
sns.scatterplot(data=rfm, x='pca1', y='pca2', hue='Cluster', palette='tab10')
plt.title('Customer Segments (PCA Projection)')
plt.show()


