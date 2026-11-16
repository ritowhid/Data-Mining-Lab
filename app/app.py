"""
Climate Analysis - Rain Tomorrow Prediction
Streamlit interface for the Data Mining course project.

Run with:  streamlit run app.py   (from inside the app/ folder)
"""

import streamlit as st
import utils

st.set_page_config(page_title="Climate Analysis - Rain Tomorrow Prediction", page_icon="🌦️")


@st.cache_resource
def get_model():
    # Loaded once and cached across reruns/interactions -- the model is not
    # retrained every time the user changes an input or clicks predict.
    return utils.load_model()


model = get_model()

st.title("🌦️ Climate Analysis - Rain Tomorrow Prediction")
st.write(
    "Enter today's weather observations for a station, and this app predicts "
    "whether it will rain **tomorrow**, using a Logistic Regression model "
    "trained on real Australian weather station data."
)

st.divider()

with st.form("weather_form"):
    st.subheader("Location & Rain Today")
    col1, col2 = st.columns(2)
    with col1:
        location = st.selectbox("Location", utils.LOCATIONS, index=utils.LOCATIONS.index("Sydney"))
    with col2:
        rain_today = st.selectbox("Rain Today?", utils.RAIN_TODAY_OPTIONS)

    st.subheader("Temperature (°C)")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        min_temp = st.number_input("MinTemp", *utils.NUMERIC_FIELD_RANGES['MinTemp'])
    with col2:
        max_temp = st.number_input("MaxTemp", *utils.NUMERIC_FIELD_RANGES['MaxTemp'])
    with col3:
        temp_9am = st.number_input("Temp9am", *utils.NUMERIC_FIELD_RANGES['Temp9am'])
    with col4:
        temp_3pm = st.number_input("Temp3pm", *utils.NUMERIC_FIELD_RANGES['Temp3pm'])

    st.subheader("Rainfall, Evaporation & Sunshine")
    col1, col2, col3 = st.columns(3)
    with col1:
        rainfall = st.number_input("Rainfall (mm)", *utils.NUMERIC_FIELD_RANGES['Rainfall'])
    with col2:
        evaporation = st.number_input("Evaporation (mm)", *utils.NUMERIC_FIELD_RANGES['Evaporation'])
    with col3:
        sunshine = st.number_input("Sunshine (hours)", *utils.NUMERIC_FIELD_RANGES['Sunshine'])

    st.subheader("Wind")
    col1, col2, col3 = st.columns(3)
    with col1:
        wind_gust_dir = st.selectbox("WindGustDir", utils.WIND_DIRECTIONS)
        wind_gust_speed = st.number_input("WindGustSpeed (km/h)", *utils.NUMERIC_FIELD_RANGES['WindGustSpeed'])
    with col2:
        wind_dir_9am = st.selectbox("WindDir9am", utils.WIND_DIRECTIONS)
        wind_speed_9am = st.number_input("WindSpeed9am (km/h)", *utils.NUMERIC_FIELD_RANGES['WindSpeed9am'])
    with col3:
        wind_dir_3pm = st.selectbox("WindDir3pm", utils.WIND_DIRECTIONS)
        wind_speed_3pm = st.number_input("WindSpeed3pm (km/h)", *utils.NUMERIC_FIELD_RANGES['WindSpeed3pm'])

    st.subheader("Humidity, Pressure & Cloud Cover")
    col1, col2 = st.columns(2)
    with col1:
        humidity_9am = st.number_input("Humidity9am (%)", *utils.NUMERIC_FIELD_RANGES['Humidity9am'])
        pressure_9am = st.number_input("Pressure9am (hPa)", *utils.NUMERIC_FIELD_RANGES['Pressure9am'])
        cloud_9am = st.number_input("Cloud9am (oktas, 0-9)", *utils.NUMERIC_FIELD_RANGES['Cloud9am'])
    with col2:
        humidity_3pm = st.number_input("Humidity3pm (%)", *utils.NUMERIC_FIELD_RANGES['Humidity3pm'])
        pressure_3pm = st.number_input("Pressure3pm (hPa)", *utils.NUMERIC_FIELD_RANGES['Pressure3pm'])
        cloud_3pm = st.number_input("Cloud3pm (oktas, 0-9)", *utils.NUMERIC_FIELD_RANGES['Cloud3pm'])

    submitted = st.form_submit_button("Predict Rain Tomorrow", use_container_width=True)

if submitted:
    form_values = {
        'Location': location,
        'MinTemp': min_temp,
        'MaxTemp': max_temp,
        'Rainfall': rainfall,
        'Evaporation': evaporation,
        'Sunshine': sunshine,
        'WindGustDir': wind_gust_dir,
        'WindGustSpeed': wind_gust_speed,
        'WindDir9am': wind_dir_9am,
        'WindDir3pm': wind_dir_3pm,
        'WindSpeed9am': wind_speed_9am,
        'WindSpeed3pm': wind_speed_3pm,
        'Humidity9am': humidity_9am,
        'Humidity3pm': humidity_3pm,
        'Pressure9am': pressure_9am,
        'Pressure3pm': pressure_3pm,
        'Cloud9am': cloud_9am,
        'Cloud3pm': cloud_3pm,
        'Temp9am': temp_9am,
        'Temp3pm': temp_3pm,
        'RainToday': rain_today,
    }

    input_row = utils.build_input_row(form_values)
    label, probability = utils.predict_rain(model, input_row)
    utils.log_prediction(input_row, label, probability)

    st.divider()
    if label == "YES":
        st.error(f"### Rain Tomorrow: YES ☔")
    else:
        st.success(f"### Rain Tomorrow: NO ☀️")

    st.metric("Predicted probability of rain", f"{probability:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))

    with st.expander("See the exact input sent to the model"):
        st.dataframe(input_row)

st.divider()
st.caption(
    "Data Mining course project - Climate Analysis. Model: Logistic Regression "
    "(selected by F1-score among Logistic Regression, Decision Tree, and Naive Bayes)."
)
