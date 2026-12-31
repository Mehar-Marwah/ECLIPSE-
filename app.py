import json

import numpy as np
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from capture import Capture
from eclipse_analysis_v6 import REGIONS, analyze


st.set_page_config(page_title="ECLIPSE", page_icon="◐")
st.title("ECLIPSE")
st.write("Explore how subtle changes in facial colour can estimate pulse from webcam video.")
st.caption("Research demo for educational use.")

st.subheader("Record a 35-second sample")
st.write(
    "Click START and allow camera access. Face the camera alone, in steady light, "
    "and keep still until the capture is complete. Webcam frames are sent to the "
    "app server for processing. The app keeps RGB summaries in session memory "
    "and does not save video files."
)

if "capture" not in st.session_state:
    st.session_state.capture = Capture()
    st.session_state.recording = 0

if st.button("New recording"):
    st.session_state.capture = Capture()
    st.session_state.recording += 1

capture = st.session_state.capture

try:
    configured_ice = st.secrets.get("ice_servers", [])
except StreamlitSecretNotFoundError:
    configured_ice = []

ice_servers = [dict(item) for item in configured_ice] or [
    {"urls": ["stun:stun.l.google.com:19302"]}
]

webcam = webrtc_streamer(
    key=f"eclipse-{st.session_state.recording}",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration={"iceServers": ice_servers},
    media_stream_constraints={
        "video": {
            "width": {"ideal": 480},
            "frameRate": {"ideal": 20},
        },
        "audio": False,
    },
    video_frame_callback=capture.receive,
    async_processing=False,
)


@st.fragment(run_every=1)
def show_result():
    rows = capture.snapshot()
    elapsed = rows[-1][0] if rows else 0.0

    if not rows:
        if webcam.state.playing:
            st.info(
                "Waiting for the first camera frame. If the preview stays blank, "
                "check camera permission or configure a TURN relay."
            )
        else:
            st.caption("Click START to begin recording.")

    st.progress(
        min(1.0, elapsed / capture.duration),
        text=f"{min(elapsed, capture.duration):.0f} / {capture.duration:.0f} seconds",
    )

    if elapsed < capture.duration:
        return

    st.caption("Recording complete. You can stop the camera.")

    cached_result = st.session_state.get("result")
    if cached_result is None or cached_result[0] is not capture:
        field_names = ("timestamps", *REGIONS, "motion", "exposure")
        data = {
            name: np.asarray(values)
            for name, values in zip(field_names, zip(*rows))
        }

        try:
            outcome = analyze(data)
        except ValueError as error:
            outcome = str(error)

        st.session_state.result = (capture, outcome)

    outcome = st.session_state.result[1]

    if isinstance(outcome, str):
        st.warning(f"Unreliable signal. {outcome}. Start a new recording.")
        return

    bpm = outcome["estimated_bpm"]
    if bpm is None:
        st.warning("Unreliable signal. Try a new recording in steady light and keep still.")
    else:
        st.metric("Estimated pulse", f"{bpm:.1f} BPM")

    st.caption(
        f"Accepted windows {outcome['coverage']:.0%} · "
        f"Effective sampling {outcome['sampling_hz']:.1f} Hz"
    )
    st.dataframe(outcome["windows"], hide_index=True)
    st.download_button(
        "Download analysis JSON",
        data=json.dumps(outcome, indent=2, allow_nan=False),
        file_name="eclipse-results.json",
        mime="application/json",
    )


show_result()
