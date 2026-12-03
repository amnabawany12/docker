import numpy as np
from sklearn.linear_model import LinearRegression
import joblib 
import os

#training data
# x = study hours
# y = student marks

x = np.array([
    [1],[2],[3],[4],[5],[6],[7],[8],[9]
])

y = np.array([
    [10],[20],[30],[40],[50],[60],[70],[80],[90]
])

#create ML model
model = LinearRegression()

#train model
model.fit(x,y)

# create model directory
os.makedirs('model', exist_ok=True)

#save trained model 
joblib.dump(model, "model/student_model.pkl")

print("machine learning model trained and saved successfully")

#test prediction
prediction = model.predict([[5]])
print(f"Predicted mark for 5 hours of study: {prediction[0]}")

