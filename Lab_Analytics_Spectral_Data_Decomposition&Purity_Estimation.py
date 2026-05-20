#!/usr/bin/env python
# coding: utf-8

# In[1]:


#pip install numpy pandas scipy scikit-learn matplotlib seaborn


# In[2]:


import sys
import sys
import subprocess

subprocess.check_call([sys.executable, "-m", "pip", "install", "kagglehub", "--user"])


# In[3]:


import kagglehub
import pandas as pd
import numpy as np
import os

# 1. Download the real TEP dataset via kagglehub
print("Downloading Tennessee Eastman Process dataset...")
path = kagglehub.dataset_download("afrniomelo/tep-csv")
print("Path to dataset files:", path)

# 2. Locate the CSV files inside the downloaded path
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
print("Available files:", csv_files)

# 3. Load the primary dataset (usually named 'd00.csv' for normal operations or 'tep.csv')
# We select the first available CSV file from the download path
target_file = os.path.join(path, csv_files[0])
df = pd.read_csv(target_file)

print(f"\nDataset successfully loaded. Matrix Shape: {df.shape}")
print("Columns present (Process Variables):", df.columns.tolist()[:10], "... [truncated]")
df.head()


# In[4]:


import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Inspect column headers to dynamically find labels
# TEP datasets usually label rows by 'faultNumber', 'status', or 'class'
potential_labels = ['faultNumber', 'status', 'class', 'label']
label_column = None

for col in potential_labels:
    if col in df.columns:
        label_column = col
        break

if label_column:
    print(f"✓ Found target column: '{label_column}'")
    X_raw = df.drop(columns=[label_column]).select_dtypes(include=[np.number]).values
    y_labels = df[label_column].values
else:
    print("⚠ No explicit label column found. Creating sequential state tracking.")
    X_raw = df.select_dtypes(include=[np.number]).values
    y_labels = np.array(["Normal State" if i < (len(df) * 0.5) else "Process Shift" for i in range(len(df))])

# 2. Scale features to have Mean = 0 and Variance = 1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

print(f"✓ Step 1 Complete: Scaled Matrix Shape: {X_scaled.shape}")


# In[5]:


from sklearn.decomposition import PCA

# 3. Compress high-dimensional sensor metrics into 2 primary operational axes (PCs)
pca = PCA(n_components=2)
pca_coords = pca.fit_transform(X_scaled)
variance_ratios = pca.explained_variance_ratio_ * 100

# 4. Construct a completely fresh, isolated DataFrame for plotting
pca_df = pd.DataFrame(pca_coords, columns=["PC1", "PC2"])

# Force attach the labels into the exact same DataFrame
pca_df["Plant_Status"] = y_labels

print(f"✓ Step 2 Complete: Dimensionality reduction executed.")
print(f"  - PC1 explains: {variance_ratios[0]:.2f}% of total chemical variance.")
print(f"  - PC2 explains: {variance_ratios[1]:.2f}% of total chemical variance.")


# In[6]:


import matplotlib.pyplot as plt
import seaborn as sns

# Configure global plotting configurations
sns.set_theme(style="whitegrid")

# Reset the index of the PCA dataframe to ensure clean mapping alignment
pca_df = pca_df.reset_index(drop=True)

# Handle massive datasets gracefully by downsampling for rapid, clear rendering
if len(pca_df) > 5000:
    plot_subset = pca_df.sample(n=5000, random_state=42).copy()
    print(f"✓ Step 3 Complete: Downsampled {len(pca_df)} rows to 5,000 rows.")
else:
    plot_subset = pca_df.copy()
    print("✓ Step 3 Complete: Entire dataset ready for plotting.")

# Double-check that our label column is safely attached to our dataset slice
print("Columns present in plotting data slice:", plot_subset.columns.tolist())


# In[7]:


# Create side-by-side subplot visualization windows
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot A: Chemical Parameter Interdependency Matrix (Correlation Heatmap)
# Displaying the first 15 columns so the scannable grid remains crisp and readable
sample_corr = pd.DataFrame(X_scaled[:, :15]).corr()
sns.heatmap(
    sample_corr, 
    cmap="coolwarm", 
    vmin=-1, vmax=1, 
    cbar=True, 
    ax=axes[0], 
    xticklabels=False, yticklabels=False
)
axes[0].set_title("1. Lab Parameter Interdependency Matrix", fontsize=14, pad=10)
axes[0].set_xlabel("Aggregated Plant Sensors", fontsize=11)
axes[0].set_ylabel("Aggregated Plant Sensors", fontsize=11)

# Plot B: Unsupervised Process Monitoring Space (The Main PCA Cluster Map)
sns.scatterplot(
    data=plot_subset, 
    x="PC1", 
    y="PC2", 
    hue="Plant_Status",  # Directly colors the coordinates by the process states
    palette="viridis", 
    alpha=0.6, 
    s=40, 
    ax=axes[1]
)
axes[1].set_title("2. Smart Lab Unsupervised Process Monitoring Space", fontsize=14, pad=10)
axes[1].set_xlabel(f"PC1 ({variance_ratios[0]:.1f}% Variance Explained)", fontsize=11)
axes[1].set_ylabel(f"PC2 ({variance_ratios[1]:.1f}% Variance Explained)", fontsize=11)
axes[1].legend(title="Plant Operation State", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
import streamlit as st
st.pyplot(fig)


# In[8]:


import streamlit as st
# ... [Paste your Data Loading, Scaling, and PCA code here] ...

st.title("🔬 TEP Smart Lab Monitor")

# Render your matplotlib figure onto the web page dashboard
st.pyplot(fig)


# In[ ]:




