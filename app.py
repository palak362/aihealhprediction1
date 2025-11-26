# app.py
import gradio as gr
import pickle, json
import matplotlib.pyplot as plt
import io, base64

# Load models
diabetes_model = pickle.load(open("diabetes_model.pkl", "rb"))
heart_model = pickle.load(open("heart_model.pkl", "rb"))
stress_model = pickle.load(open("stress_model.pkl", "rb"))

# Load yoga plan
with open("yogaplan.json", "r") as f:
    yoga_plans = json.load(f)
# ---------- Utility to create matplotlib figure ----------
def plot_bar(labels, values, title):
    fig, ax = plt.subplots()
    ax.bar(labels, values, color=["green", "red"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title(title)
    return fig

def plot_pie(labels, values, title):
    fig, ax = plt.subplots()
    ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
    ax.set_title(title)
    return fig

# ---------- Diabetes ----------
def predict_diabetes(preg, glucose, bp, skin, insulin, bmi, dpf, age):
    data = [[preg, glucose, bp, skin, insulin, bmi, dpf, age]]
    proba = diabetes_model.predict_proba(data)[0]
    pred = diabetes_model.predict(data)[0]
    msg = "⚠️ Diabetes Detected" if pred == 1 else "✅ No Diabetes"
    fig = plot_bar(["No Diabetes", "Diabetes"], proba, "Diabetes Risk Probability")
    return msg, yoga_plans["Diabetes"], fig

# ---------- Heart ----------
def predict_heart(age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal):
    data = [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]]
    proba = heart_model.predict_proba(data)[0]
    pred = heart_model.predict(data)[0]
    msg = "⚠️ Heart Disease Risk" if pred == 1 else "✅ No Heart Disease"
    fig = plot_bar(["No Heart Disease", "Heart Disease"], proba, "Heart Risk Probability")
    return msg, yoga_plans["Heart"], fig

# ---------- Stress ----------
def predict_stress(participant_id, day, PSS_score, Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism, sleep_time, wake_time, sleep_duration, PSQI_score, call_duration, num_calls, num_sms, screen_on_time, skin_conductance, accelerometer, mobility_radius, mobility_distance):
    data = [[participant_id, day, PSS_score, Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism, sleep_time, wake_time, sleep_duration, PSQI_score, call_duration, num_calls, num_sms, screen_on_time, skin_conductance, accelerometer, mobility_radius, mobility_distance]]
    proba = stress_model.predict_proba(data)[0]
    pred = stress_model.predict(data)[0]
    # Map numeric prediction to string key
    stress_map = {0: "Low", 1: "Medium", 2: "High"}
    stress_key = stress_map.get(pred, "Low")
    msg = f"Stress Level: {stress_key}"
    fig = plot_pie(stress_model.classes_, proba, "Stress Level Distribution")
    return msg, yoga_plans["Stress"][stress_key], fig

# ---------- Gradio Tabs ----------
with gr.Blocks() as demo:
    with gr.Tab("🩺 Diabetes Detector"):
        gr.Interface(
            fn=predict_diabetes,
            inputs=[
                gr.Slider(0,20,1,label="Pregnancies"),
                gr.Slider(0,200,1,label="Glucose"),
                gr.Slider(0,150,1,label="Blood Pressure"),
                gr.Slider(0,100,1,label="Skin Thickness"),
                gr.Slider(0,500,1,label="Insulin"),
                gr.Slider(0,70,0.1,label="BMI"),
                gr.Slider(0,3,0.01,label="Diabetes Pedigree"),
                gr.Slider(1,120,1,label="Age")
            ],
            outputs=[gr.Textbox(), gr.JSON(), gr.Plot()]
        )

    with gr.Tab("❤️ Heart Disease Detector"):
        gr.Interface(
            fn=predict_heart,
            inputs=[
                gr.Slider(20,100,1,label="Age"),
                gr.Radio([0,1], label="Sex"),
                gr.Slider(0,3,1,label="Chest Pain Type"),
                gr.Slider(80,200,1,label="Resting BP"),
                gr.Slider(100,400,1,label="Cholesterol"),
                gr.Radio([0,1], label="Fasting Blood Sugar"),
                gr.Slider(0,2,1,label="Rest ECG"),
                gr.Slider(60,220,1,label="Max Heart Rate"),
                gr.Radio([0,1], label="Exercise Induced Angina"),
                gr.Slider(0,6,0.1,label="Oldpeak"),
                gr.Slider(0,2,1,label="Slope"),
                gr.Slider(0,3,1,label="CA"),
                gr.Slider(0,3,1,label="Thal")
            ],
            outputs=[gr.Textbox(), gr.JSON(), gr.Plot()]
        )

    with gr.Tab("🧘 Stress Detector"):
        gr.Interface(
            fn=predict_stress,
            inputs=[
                gr.Slider(1,100,1,label="Participant ID"),
                gr.Slider(1,31,1,label="Day"),
                gr.Slider(0,50,1,label="PSS Score"),
                gr.Slider(0,5,0.01,label="Openness"),
                gr.Slider(0,5,0.01,label="Conscientiousness"),
                gr.Slider(0,5,0.01,label="Extraversion"),
                gr.Slider(0,5,0.01,label="Agreeableness"),
                gr.Slider(0,5,0.01,label="Neuroticism"),
                gr.Slider(0,12,0.01,label="Sleep Time"),
                gr.Slider(0,12,0.01,label="Wake Time"),
                gr.Slider(0,12,0.01,label="Sleep Duration"),
                gr.Slider(0,10,1,label="PSQI Score"),
                gr.Slider(0,100,0.01,label="Call Duration"),
                gr.Slider(0,50,1,label="Num Calls"),
                gr.Slider(0,100,1,label="Num SMS"),
                gr.Slider(0,24,0.01,label="Screen On Time"),
                gr.Slider(0,10,0.01,label="Skin Conductance"),
                gr.Slider(0,10,0.01,label="Accelerometer"),
                gr.Slider(0,10,0.01,label="Mobility Radius"),
                gr.Slider(0,20,0.01,label="Mobility Distance")
            ],
            outputs=[gr.Textbox(), gr.JSON(), gr.Plot()]
        )

demo.launch()
