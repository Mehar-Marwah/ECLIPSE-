# ECLIPSE

A research demo that estimates pulse from colour changes in a 35-second webcam recording. It preserves the V6 POS/CHROM analysis and its signal-quality gates. The web capture uses an OpenCV frontal-face detector and relative forehead and cheek regions, with approximate frame-to-frame motion and clipped-brightness measurements. Those capture measurements and thresholds need validation against a reference device.

## Test locally

Use Python 3.11 or 3.12. Install the dependencies with `python -m pip install -r requirements.txt` and open the app with `python -m streamlit run app.py`. Allow camera access, record for 35 seconds, then stop the camera. A result can be withheld when signal quality is low.

## Deploy to Streamlit Community Cloud

1. Upload the extracted files to the root of a GitHub repository.
2. In Streamlit Community Cloud, select **Create app** and choose the repository and branch. Use `app.py` as the main file and Python 3.12 in Advanced settings.
3. Deploy, then test the full capture through the public HTTPS URL. If the camera starts but no frames reach the app, configure a TURN service in the app's Secrets and test again.

Optional Secrets format:

```toml
[[ice_servers]]
urls = ["stun:stun.l.google.com:19302"]

[[ice_servers]]
urls = ["turn:YOUR_TURN_HOST:3478"]
username = "YOUR_TURN_USERNAME"
credential = "YOUR_TURN_CREDENTIAL"
```

Use scoped TURN credentials. Browsers receive the ICE configuration during connection setup. Webcam video is processed on the Streamlit server. The project keeps sampled RGB summaries in session memory and does not write webcam recordings to disk.
