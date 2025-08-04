import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load your dataset
df = pd.read_csv(r"C:\Users\kalep\codeclause\data.csv", encoding='ISO-8859-1')

# Step 2: Convert InvoiceDate to datetime
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], format='mixed', dayfirst=True, errors='coerce')

# Step 3: Remove missing CustomerIDs and returns (Quantity < 0)
df = df.dropna(subset=['CustomerID'])
df = df[df['Quantity'] > 0]

# Step 4: Create TotalPrice column
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# Step 5: RFM Table
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
})

rfm.rename(columns={
    'InvoiceDate': 'Recency',
    'InvoiceNo': 'Frequency',
    'TotalPrice': 'Monetary'
}, inplace=True)

# Step 6: Normalize the RFM values
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# Step 7: Apply KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Step 8: Plotting clusters
sns.pairplot(rfm.reset_index(), hue='Cluster', palette='Set1')
plt.suptitle("Customer Segments using K-Means Clustering", y=1.02)
plt.show()

# Optional: View the cluster centroids
cluster_centers = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_),
                               columns=['Recency', 'Frequency', 'Monetary'])
cluster_centers['Cluster'] = cluster_centers.index
print(cluster_centers)
