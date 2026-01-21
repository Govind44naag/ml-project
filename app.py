import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import joblib
import gradio as gr

DATAFILE = "weather.csv"
MODELFILE = "model.joblib"



def load_and_preprocess():
    df = pd.read_csv(DATAFILE)

    df["RainToday"] = df["RainToday"].map({"Yes": 1, "No": 0})

    df["RainTomorrow"] = df["Rainfall"].shift(-1).fillna(0)
    df["RainTomorrow"] = df["RainTomorrow"].apply(lambda x: 1 if x > 0 else 0)

    df = df.iloc[:-1]

    features = [
        "Rainfall", "MaxTemp", "RainToday", "Sunshine",
        "WindSpeed3pm", "Humidity3pm", "Pressure3pm", "Cloud3pm"
    ]
    X = df[features]
    y = df["RainTomorrow"]

    X = X.fillna(X.mean())
    return X, y, features


def train_model():
    X, y, feature_cols = load_and_preprocess()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump({"model": model, "features": feature_cols}, MODELFILE)
    return model, feature_cols



if not os.path.exists(MODELFILE):
    model, feature_cols = train_model()
else:
    saved = joblib.load(MODELFILE)
    model = saved["model"]
    feature_cols = saved["features"]



def predict_single_day(row):
    df = pd.DataFrame([row], columns=feature_cols)
    df = df.fillna(df.mean())
    return int(model.predict(df)[0])



def predict_next_days(n, Rainfall, MaxTemp, RainToday, Sunshine,
                      WindSpeed3pm, Humidity3pm, Pressure3pm, Cloud3pm):

    RainToday_val = 1 if RainToday == "Yes" else 0

    row = [
        float(Rainfall), float(MaxTemp), RainToday_val, float(Sunshine),
        float(WindSpeed3pm), float(Humidity3pm), float(Pressure3pm), float(Cloud3pm)
    ]

    results = []

    for day in range(1, n + 1):

        
        row[1] -= 0.4            
        row[5] += 1.2            
        row[6] -= 0.8             
        row[7] = min(max(row[7] + 1, 0), 8)    
        row[4] += (day % 3)      

   
        pred = predict_single_day(row)
        label = "Rain" if pred == 1 else "No Rain"
        results.append((day, label))

     
        row[0] = pred  
        row[2] = pred  


    html = "<div class='result-card'>"
    for day, label in results:
        if label == "Rain":
            html += f"<div class='rain'>☔ Day {day}: Rain</div>"
        else:
            html += f"<div class='no-rain'>🌤 Day {day}: No Rain</div>"
    html += "</div>"

    return html


with gr.Blocks() as demo:

    gr.Markdown("""
    <style>
    .result-card {
        background: #ffffff;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        font-size: 20px;
        line-height: 1.6;
        text-align: center;
    }
    .rain { color: red; font-weight: bold; font-size: 22px; }
    .no-rain { color: green; font-weight: bold; font-size: 22px; }
    </style>
    """)

    gr.Markdown("## 🌦 Rainfall 1–7 Day Prediction (Styled Output)")

    with gr.Row():
        with gr.Column():
            inp_rainfall = gr.Number(label="Rainfall")
            inp_maxtemp = gr.Number(label="Max Temp")
            inp_raintoday = gr.Dropdown(["Yes", "No"], label="Rain Today")
            inp_sunshine = gr.Number(label="Sunshine")

        with gr.Column():
            inp_wind = gr.Number(label="WindSpeed 3pm")
            inp_humidity = gr.Number(label="Humidity 3pm")
            inp_pressure = gr.Number(label="Pressure 3pm")
            inp_cloud = gr.Number(label="Cloud 3pm")

    with gr.Row():
        btn1 = gr.Button("Predict Day 1")
        btn2 = gr.Button("Predict Day 2")
        btn3 = gr.Button("Predict Day 3")
        btn4 = gr.Button("Predict Day 4")
        btn5 = gr.Button("Predict Day 5")
        btn6 = gr.Button("Predict Day 6")
        btn7 = gr.Button("Predict Day 7")

    output = gr.HTML(label="Prediction Result")

    inputs_list = [inp_rainfall, inp_maxtemp, inp_raintoday, inp_sunshine,
                   inp_wind, inp_humidity, inp_pressure, inp_cloud]

    btn1.click(lambda *a: predict_next_days(1, *a), inputs_list, output)
    btn2.click(lambda *a: predict_next_days(2, *a), inputs_list, output)
    btn3.click(lambda *a: predict_next_days(3, *a), inputs_list, output)
    btn4.click(lambda *a: predict_next_days(4, *a), inputs_list, output)
    btn5.click(lambda *a: predict_next_days(5, *a), inputs_list, output)
    btn6.click(lambda *a: predict_next_days(6, *a), inputs_list, output)
    btn7.click(lambda *a: predict_next_days(7, *a), inputs_list, output)
    demo.launch(inbrowser=True)