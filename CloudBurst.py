import streamlit as st
import pickle
import requests

page = """
<style>
[data-testid="stAppViewContainer"]{
background-image: url("https://th-i.thgim.com/public/incoming/1raw55/article65900336.ece/alternates/FREE_1200/WhatsApp%20Image%202022-09-16%20at%209.21.53%20PM.jpeg");
background-size: cover;
}

[data-testid="stHeader"]{
background-color: rgba(0,0,0,0);
}
</style>
"""
st.markdown(page, unsafe_allow_html=True)

model = pickle.load(open("cbmodel.pkl", "rb"))

st.title("CloudBurst")
st.caption("Live risk prediction using your current surrounding weather conditions")


@st.cache_data(ttl=300)  # cache for 5 minutes so we don't hammer the APIs on every rerun
def get_location():
    """Approximate location from the user's public IP address (no permissions needed)."""
    resp = requests.get("http://ip-api.com/json/", timeout=5)
    data = resp.json()
    return data["lat"], data["lon"], data.get("city", "Unknown location")


@st.cache_data(ttl=300)
def get_live_weather(lat, lon):
    """Pull current conditions from Open-Meteo (free, no API key required)."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                   "wind_speed_10m,wind_direction_10m,visibility,pressure_msl,precipitation",
    }
    resp = requests.get(url, params=params, timeout=5)
    return resp.json()["current"]


try:
    lat, lon, city = get_location()
    live = get_live_weather(lat, lon)

    # Convert to the same units/scale the model was trained on
    input_tem = live["temperature_2m"]
    input_atem = live["apparent_temperature"]
    input_hum = live["relative_humidity_2m"] / 100.0   # API gives 0-100, model trained on 0-1
    input_ws = live["wind_speed_10m"]
    input_wb = live["wind_direction_10m"]
    input_vis = live["visibility"] / 1000.0             # API gives meters, model trained on km
    input_pre = live["pressure_msl"]

    st.success(f"Live weather auto-detected near: {city}")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Temperature", f"{input_tem:.1f} \u00b0C")
        st.metric("Apparent Temperature", f"{input_atem:.1f} \u00b0C")
        st.metric("Humidity", f"{input_hum:.2f}")
        st.metric("Wind Speed", f"{input_ws:.1f} km/h")
    with col2:
        st.metric("Wind Bearing", f"{input_wb:.0f}\u00b0")
        st.metric("Visibility", f"{input_vis:.2f} km")
        st.metric("Pressure", f"{input_pre:.1f} hPa")

    pred = [[input_tem, input_atem, input_hum, input_ws, input_wb, input_vis, input_pre]]
    result = model.predict(pred)

    st.divider()
    rain = live.get("precipitation", 0.0)
    checks = [
        ("Humidity", f"{input_hum:.2f}", "> 0.93", input_hum > 0.93),
        ("Pressure", f"{input_pre:.1f} hPa", "< 1009.6 hPa", input_pre < 1009.56),
        ("Visibility", f"{input_vis:.2f} km", "< 5.96 km", input_vis < 5.96),
        ("Wind speed", f"{input_ws:.1f} km/h", "> 17.1 km/h", input_ws > 17.1),
    ]
    n_triggered = sum(c[3] for c in checks)

    if result == 1 and n_triggered >= 3:
        st.header("\U0001F534 High Risk: Cloudburst-Favourable Conditions")
        st.caption("Atmospheric conditions match the instability pattern linked to cloudbursts. "
                   "This is a risk indicator, not a confirmed cloudburst.")
    elif result == 1:
        st.header("\U0001F7E0 Elevated: Approaching the Risk Pattern")
        st.caption(f"The model sees partial signs of instability ({n_triggered} of 4 indicators triggered). "
                   "Keep watching conditions.")
    else:
        st.header("\U0001F7E2 No Cloudburst Risk Detected")

    # Show why: the four indicators behind the risk label, vs their thresholds
    st.subheader("Why this result?")
    st.table({"Indicator": [c[0] for c in checks],
              "Current": [c[1] for c in checks],
              "Risk threshold": [c[2] for c in checks],
              "Triggered": ["Yes" if c[3] else "No" for c in checks]})
    st.metric("Rainfall in the last hour", f"{rain:.1f} mm")
    st.caption("A true cloudburst is about 100 mm in one hour. "
               "High risk with low rainfall means a heavy-rain setup, not an event in progress.")

    if st.button("Refresh live conditions"):
        st.cache_data.clear()
        st.rerun()

except Exception as e:
    st.error(f"Could not fetch live weather data: {e}")
    st.info("Check your internet connection and try refreshing the page.")
