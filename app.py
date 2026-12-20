import json, joblib, pandas as pd, tensorflow as tf
from flask import Flask, request, jsonify

with open("model_config.json") as f:
    CONFIG=json.load(f)
FEATURES=CONFIG["features"]
model=tf.keras.models.load_model("final_heart_ann.keras")
preprocessor=joblib.load("preprocessor.joblib")
app=Flask(__name__)

@app.get("/")
def home():
    return jsonify({"status":"running","required_features":FEATURES})

@app.post("/predict")
def predict():
    data=request.get_json(silent=True)
    if not isinstance(data,dict):
        return jsonify({"error":"JSON object required"}),400
    missing=[c for c in FEATURES if c not in data]
    if missing:
        return jsonify({"error":"Missing features","missing_features":missing}),400
    try:
        frame=pd.DataFrame([{c:data[c] for c in FEATURES}])
        for c in FEATURES:
            frame[c]=pd.to_numeric(frame[c],errors="coerce")
        x=preprocessor.transform(frame).astype("float32")
        probability=float(model.predict(x,verbose=0).ravel()[0])
        label=int(probability>=CONFIG.get("threshold",0.5))
        return jsonify({"prediction":label,
            "label":"Heart disease present" if label else "No heart disease predicted",
            "estimated_probability_of_heart_disease":probability,
            "disclaimer":"Educational support only; not a medical diagnosis."})
    except Exception as e:
        return jsonify({"error":str(e)}),400

if __name__=="__main__":
    app.run(host="0.0.0.0",port=5000,debug=False)
