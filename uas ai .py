import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

# --- 1. Persiapan Data (Dataset Historis) ---
# Data ini merepresentasikan nasabah lama yang sudah memiliki status (Label)
data = {
    'Penghasilan': ['Tinggi', 'Rendah', 'Sedang', 'Tinggi', 'Sedang', 'Rendah', 'Tinggi', 'Sedang'],
    'Pekerjaan':   ['Tetap', 'Pengangguran', 'Kontrak', 'Tetap', 'Tetap', 'Kontrak', 'Wiraswasta', 'Tetap'],
    'Riwayat_Kredit': ['Lancar', 'Macet', 'Lancar', 'Macet', 'Lancar', 'Macet', 'Lancar', 'Macet'],
    'Rasio_Utang': ['Rendah', 'Tinggi', 'Rendah', 'Tinggi', 'Tinggi', 'Rendah', 'Rendah', 'Tinggi'],
    'Keputusan':   ['Layak', 'Tolak', 'Layak', 'Tolak', 'Tolak', 'Tolak', 'Layak', 'Tolak']
}

df = pd.DataFrame(data)

print("=== Data Historis ===")
print(df.head(5))
print("-" * 30)

# --- 2. Preprocessing (Mengubah Text menjadi Angka) ---
# Komputer hanya mengerti angka, jadi kita harus melakukan encoding.
# Kita gunakan pemetaan manual agar mudah dipahami logikanya.

mapping_penghasilan = {'Rendah': 0, 'Sedang': 1, 'Tinggi': 2}
mapping_pekerjaan   = {'Pengangguran': 0, 'Kontrak': 1, 'Wiraswasta': 2, 'Tetap': 3}
mapping_kredit      = {'Macet': 0, 'Lancar': 1}
mapping_utang       = {'Rendah': 0, 'Tinggi': 1}

# Terapkan mapping ke dataframe baru
df_train = pd.DataFrame()
df_train['Penghasilan'] = df['Penghasilan'].map(mapping_penghasilan)
df_train['Pekerjaan']   = df['Pekerjaan'].map(mapping_pekerjaan)
df_train['Riwayat_Kredit'] = df['Riwayat_Kredit'].map(mapping_kredit)
df_train['Rasio_Utang'] = df['Rasio_Utang'].map(mapping_utang)

# Pisahkan Fitur (X) dan Target (y)
X = df_train
y = df['Keputusan'] # Target tetap biarkan text agar hasil output mudah dibaca

# --- 3. Modeling (Melatih AI) ---
# Kita menggunakan algoritma Decision Tree Classifier
clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(X, y)

print("Model berhasil dilatih!")
print("-" * 30)

# --- 4. Simulasi Prediksi Nasabah Baru ---
# Kasus: Ada nasabah baru datang dengan data berikut:
# Penghasilan: Tinggi (2), Pekerjaan: Tetap (3), Riwayat Kredit: Lancar (1), Rasio Utang: Rendah (0)
nasabah_baru_data = [[2, 3, 1, 0]]
nasabah_baru = pd.DataFrame(nasabah_baru_data, columns=X.columns)

# Kasus 2: Penghasil
# an Sedang (1), Pekerjaan Kontrak (1), Kredit Macet (0), Utang Tinggi (1)
nasabah_berisiko_data = [[1, 1, 0, 1]]
nasabah_berisiko = pd.DataFrame(nasabah_berisiko_data, columns=X.columns)

prediksi_1 = clf.predict(nasabah_baru)
prediksi_2 = clf.predict(nasabah_berisiko)

print(f"Prediksi Nasabah 1 (Profil Bagus): {prediksi_1[0]}")
print(f"Prediksi Nasabah 2 (Profil Risiko): {prediksi_2[0]}")

# --- 5. Menampilkan Aturan (Rules) yang Dipelajari AI ---
print("-" * 30)
print("=== Struktur Pohon Keputusan (Logic AI) ===")
# Menampilkan logika text tree
text_representation = tree.export_text(
    clf,
    feature_names=['Penghasilan', 'Pekerjaan', 'Riwayat_Kredit', 'Rasio_Utang']
)
print(text_representation)