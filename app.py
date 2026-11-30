import gradio as gr
import pandas as pd
import joblib

# Saved model aur columns load karna
saved_model = joblib.load("laptop_price_model.pkl")
saved_columns = joblib.load("model_columns.pkl")

def predict_laptop_price(brand, laptop_type, ram, weight, cpu, touchscreen, ips, gpu, resolution, storage, has_ssd):
    # Resolution se total pixels calculate karna
    w, h = map(int, resolution.split("x"))
    total_pixels = w * h

    # User ke inputs ko DataFrame mein daalna
    input_df = pd.DataFrame([{
        "Brand": brand,
        "Type": laptop_type,
        "RAM_GB": ram,
        "Weight_KG": weight,
        "CPU": cpu,
        "Touchscreen": 1 if touchscreen == "Yes" else 0,
        "IPS_Panel": 1 if ips == "Yes" else 0,
        "GPU_Brand": gpu,
        "Total_Pixels": total_pixels,
        "Storage_GB": storage,
        "Has_SSD": 1 if has_ssd == "Yes" else 0
    }])

    # Model ke format (0/1 columns) mein convert karna
    input_encoded = pd.get_dummies(input_df).reindex(columns=saved_columns, fill_value=0)
    price = saved_model.predict(input_encoded)[0]

    return f"💰 Andazan Qeemat: Rs. {price:,.0f}"

# Web UI Design
app = gr.Interface(
    fn=predict_laptop_price,
    inputs=[
        gr.Dropdown(["Apple", "Dell", "HP", "Lenovo", "Asus", "Acer", "MSI"], label="Brand", value="Apple"),
        gr.Dropdown(["Ultrabook", "Notebook", "Gaming", "2 in 1 Convertible", "Workstation"], label="Laptop Type", value="Ultrabook"),
        gr.Slider(4, 64, step=4, label="RAM (GB)", value=16),
        gr.Slider(0.8, 4.5, step=0.1, label="Weight (KG)", value=1.4),
        gr.Dropdown(["Intel Core i3", "Intel Core i5", "Intel Core i7", "AMD Ryzen 5", "AMD Ryzen 7"], label="Processor (CPU)", value="Intel Core i7"),
        gr.Radio(["Yes", "No"], label="Touchscreen", value="No"),
        gr.Radio(["Yes", "No"], label="IPS Display", value="Yes"),
        gr.Dropdown(["Intel", "Nvidia", "AMD"], label="Graphics Card (GPU)", value="Intel"),
        gr.Dropdown(["1366x768", "1920x1080", "2560x1600", "3840x2160"], label="Screen Resolution", value="2560x1600"),
        gr.Dropdown([128, 256, 512, 1024, 2048], label="Storage (GB)", value=512),
        gr.Radio(["Yes", "No"], label="SSD Hai?", value="Yes"),
    ],
    outputs=gr.Textbox(label="Predicted Price (PKR)"),
    title="💻 Laptop Price Predictor AI",
    description="Specs select karein aur AI model se laptop ki price check karein (82.6% Accuracy)"
)

app.launch(share=True)
