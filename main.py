import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

print("--- ETAPA 1: Încărcare și Preprocesare ---")
file_name = 'smart_grid_dataset.csv'
df = pd.read_csv(file_name)

df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df.set_index('Timestamp', inplace=True)
df.sort_index(inplace=True)
df.ffill(inplace=True)

print(" Date încărcate si dimensiune:", df.shape)

print("--- ETAPA 2: Feature Engineering (Verificare Fizică) ---")
df['Calculated_Power_kW'] = (df['Voltage (V)'] * df['Current (A)'] * df['Power Factor']) / 1000
df['Physics_Deviation'] = abs(df['Power Consumption (kW)'] - df['Calculated_Power_kW'])

print("--- ETAPA 3: Generare Grafice Descriptive ---")

subset = df.iloc[:1000]

plt.figure(figsize=(12, 5))
plt.plot(subset.index, subset['Voltage (V)'], label='Voltage (V)', color='blue', linewidth=1)
plt.title('1. Evoluția Tensiunii în Timp (Time Series)')
plt.ylabel('Tensiune (V)')
plt.xlabel('Timp')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 5))
plt.subplot(1, 3, 1)
sns.histplot(df['Voltage (V)'], bins=50, kde=True, color='purple')
plt.title('Distribuția Tensiunii')
plt.subplot(1, 3, 2)
sns.histplot(df['Current (A)'], bins=50, kde=True, color='orange')
plt.title('Distribuția Curentului')
plt.subplot(1, 3, 3)
sns.histplot(df['Power Consumption (kW)'], bins=50, kde=True, color='green')
plt.title('Distribuția Consumului')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=[np.number])
corr = numeric_cols.corr()
sns.heatmap(corr, cmap='coolwarm', annot=False, linewidths=0.5)
plt.title('3. Matricea de Corelație a Senzorilor')
plt.tight_layout()
plt.show()

print("--- ETAPA 4: Machine Learning Nesupravegheat (Isolation Forest) ---")

features_unsup = ['Voltage (V)', 'Current (A)', 'Power Consumption (kW)', 'Physics_Deviation']
X_unsup = df[features_unsup]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_unsup)

iso_forest = IsolationForest(random_state=42)
df['Anomaly_Score'] = iso_forest.fit_predict(X_scaled)

subset = df.iloc[:1000]

plt.figure(figsize=(14, 6))
plt.plot(subset.index, subset['Power Consumption (kW)'], label='Putere (kW)', color='grey', alpha=0.5)

anomalies = subset[subset['Anomaly_Score'] == -1]
plt.scatter(anomalies.index, anomalies['Power Consumption (kW)'], color='red', label='Anomalie Detectată', s=20)

plt.title('4. Vizualizare Rezultate: Anomalii Detectate Automat')
plt.legend()
plt.show()

print("--- ETAPA 5: Machine Learning Supravegheat (Random Forest) ---")

X = df[features_unsup]
y = df['Overload Condition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(
    n_estimators=300, #am incercat initial cu 100, dar am trecut la 300 astfel incat modelul sa fie mai sensibil la suprasarcina
    random_state=42,
    class_weight={0: 1, 1: 3} #o suprasarcina ratata e de 3 ori mai grava
)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

print("\nRAPORT CLASIFICARE (Overload Condition):")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Overload'], yticklabels=['Normal', 'Overload'])
plt.title('Rezultat Clasificare: Matrice de Confuzie')
plt.show()