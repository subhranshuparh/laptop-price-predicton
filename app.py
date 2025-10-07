import streamlit as st
import pickle
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

st.title("💻 Laptop Price Predictor")

cpu_col = next((col for col in df.columns if 'cpu' in col.lower()), None)
gpu_col = next((col for col in df.columns if 'gpu' in col.lower()), None)
os_col = next((col for col in df.columns if 'os' in col.lower() or 'operating' in col.lower()), None)

company = st.selectbox('💼 Brand', df['Company'].unique())
type_name = st.selectbox('📁 Type', df['TypeName'].unique())
ram = st.selectbox('💾 RAM (GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])
weight = st.number_input('⚖️ Weight of the Laptop (kg)', min_value=0.5, max_value=5.0, step=0.1)
touchscreen = st.selectbox('🖐️ Touchscreen', ['No', 'Yes'])
ips = st.selectbox('🖥️ IPS Display', ['No', 'Yes'])
screen_size = st.slider('📏 Screen Size (inches)', 10.0, 18.0, 13.0)
resolution = st.selectbox(
    '🔳 Screen Resolution',
    ['1920x1080', '1366x768', '1600x900', '3840x2160',
     '3200x1800', '2880x1800', '2560x1600', '2560x1440', '2304x1440']
)

cpu = st.selectbox('⚙️ CPU', df[cpu_col].unique() if cpu_col else [])
hdd = st.selectbox('💽 HDD (GB)', [0, 128, 256, 512, 1024, 2048])
ssd = st.selectbox('🔋 SSD (GB)', [0, 8, 128, 256, 512, 1024])
gpu = st.selectbox('🎮 GPU', df[gpu_col].unique() if gpu_col else [])
os = st.selectbox('🪟 Operating System', df[os_col].unique() if os_col else [])

if st.button('🚀 Predict Price'):
    touchscreen_val = 1 if touchscreen == 'Yes' else 0
    ips_val = 1 if ips == 'Yes' else 0

    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2) + (Y_res**2))**0.5 / screen_size

    query_df = {
        'Company': [company],
        'TypeName': [type_name],
        'RAM': [ram],
        'Weight': [weight],
        'Touchscreen': [touchscreen_val],
        'IPS': [ips_val],
        'PPI': [ppi],
        cpu_col: [cpu] if cpu_col else [None],
        'HDD': [hdd],
        'SSD': [ssd],
        gpu_col: [gpu] if gpu_col else [None],
        os_col: [os] if os_col else [None]
    }

    import pandas as pd
    query = pd.DataFrame(query_df)

    predicted_price = int(np.exp(pipe.predict(query)[0]))
    st.success(f"💰 The predicted price of this configuration is ₹{predicted_price:,}")
