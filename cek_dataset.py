
import pandas as pd

# Membaca dataset
df = pd.read_csv("dataset/Social_Network_Ads.csv")

# Menampilkan 5 data pertama
print("5 DATA PERTAMA:")
print(df.head())

# Menampilkan informasi dataset
print("\nINFORMASI DATASET:")
print(df.info())

# Menampilkan jumlah baris dan kolom
print("\nUKURAN DATASET:")
print(df.shape)

# Menampilkan nama kolom
print("\nNAMA KOLOM:")
print(df.columns.tolist())