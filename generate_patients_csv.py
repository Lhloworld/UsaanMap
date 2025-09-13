# generate_patients_csv.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

diseases = ["flu", "dengue", "covid", "malaria"]
start_date = datetime(2025, 6, 1)

records = []
for i in range(500):
    lat = 28.6 + np.random.randn() * 0.05
    lng = 77.2 + np.random.randn() * 0.05
    disease = np.random.choice(diseases, p=[0.4, 0.2, 0.3, 0.1])
    day_offset = np.random.randint(0, 60)
    date = (start_date + timedelta(days=int(day_offset))).date().isoformat()
    records.append([i, disease, lat, lng, date])

df = pd.DataFrame(records, columns=["patient_id", "disease", "latitude", "longitude", "date"])
df.to_csv("patients.csv", index=False)
print("✅ patients.csv generated with", len(df), "records")
