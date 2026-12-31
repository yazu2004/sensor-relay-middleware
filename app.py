import time
import numpy as np
import cv2
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Weather-Adaptive Dual-Sensor Relay Middleware",
    layout="wide",
)

# ---------------------------------------------------------
# 1. RELAY MIDDLEWARE DECISION ENGINE
# ---------------------------------------------------------
def relay_middleware(fog_density: float, rain_mm: float, lux: float, temp_c: float, wetness: float):
    """
    Deterministic, low-latency rule-based gating engine.
    Returns (active_mode, cam_weight, lidar_weight, action_note, latency_ms)
    """
    t0 = time.perf_counter()

    # Black Ice condition: freezing/near-freezing temperature + wet road surface
    if temp_c <= 1.5 and wetness >= 0.4:
        mode = "BLACK ICE MODE"
        cam_w, lidar_w = 0.80, 0.20
        note = "Freezing + wet surface detected: LiDAR suffers specular reflection dropouts; elevating Camera for surface sheen analysis."
    # Heavy Rain condition: high precipitation rate
    elif rain_mm >= 15.0:
        mode = "HEAVY RAIN MODE"
        cam_w, lidar_w = 0.75, 0.25
        note = "High rainfall clutter detected: downweighting LiDAR backscatter noise; elevating contrast-enhanced Camera feed."
    # Dense Fog or very Low Light condition
    elif fog_density >= 0.45 or lux <= 150.0:
        mode = "DENSE FOG / LOW-LIGHT MODE"
        cam_w, lidar_w = 0.15, 0.85
        note = "Severe optical scattering/low lux: throttling noisy Camera feed; shifting primary authority to active LiDAR pulses."
    # Clear / Optimal conditions
    else:
        mode = "CLEAR / BALANCED MODE"
        cam_w, lidar_w = 0.50, 0.50
        note = "Optimal visibility: balancing Camera (texture/classification) and LiDAR (3D spatial geometry)."

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return mode, cam_w, lidar_w, note, latency_ms


# ---------------------------------------------------------
# 2. SYNTHETIC OPTICAL CAMERA GENERATOR & ENHANCER
# ---------------------------------------------------------
def generate_camera_frame(fog_density: float, rain_mm: float, lux: float, temp_c: float, wetness: float, enhance: bool):
    h, w = 360, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky & Road background
    img[: h // 2, :] = (165, 145, 120)
    img[h // 2 :, :] = (65, 65, 68)

    # Road trapezoid & lane markings
    road_pts = np.array([[220, h // 2], [420, h // 2], [640, h], [0, h]], dtype=np.int32)
    cv2.fillPoly(img, [road_pts], (55, 55, 58))
    cv2.line(img, (320, h // 2 + 10), (320, h), (220, 220, 220), 3, cv2.LINE_AA)

    # Dashed lane lines
    for y in range(h // 2 + 20, h, 35):
        offset = int((y - h // 2) * 0.65)
        cv2.line(img, (295 - offset, y), (290 - offset, y + 18), (240, 240, 240), 2)
        cv2.line(img, (345 + offset, y), (350 + offset, y + 18), (240, 240, 240), 2)

    # Lead vehicle obstacle
    cv2.rectangle(img, (275, 185), (365, 250), (40, 55, 175), -1)
    cv2.rectangle(img, (285, 165), (355, 190), (20, 30, 120), -1)
    cv2.rectangle(img, (280, 225), (298, 238), (0, 0, 255), -1)  # tail light
    cv2.rectangle(img, (342, 225), (360, 238), (0, 0, 255), -1)  # tail light

    # Black ice reflective sheen overlay
    if temp_c <= 1.5 and wetness >= 0.4:
        sheen = np.zeros_like(img)
        glare_pts = np.array([[250, 260], [390, 260], [490, 350], [150, 350]], dtype=np.int32)
        cv2.fillPoly(sheen, [glare_pts], (230, 240, 255))
        sheen = cv2.GaussianBlur(sheen, (31, 31), 0)
        img = cv2.addWeighted(img, 1.0, sheen, 0.45, 0)

    # Ambient light (Lux) scaling
    brightness = np.clip(lux / 1000.0, 0.18, 1.0)
    img = (img.astype(np.float32) * brightness).astype(np.uint8)

    # Fog haze scattering
    if fog_density > 0:
        fog_layer = np.full_like(img, 210)
        img = cv2.addWeighted(img, 1.0 - fog_density * 0.85, fog_layer, fog_density * 0.85, 0)

    # Rain streaks
    if rain_mm > 0:
        rng = np.random.default_rng(42)
        n_streaks = int(rain_mm * 8)
        for _ in range(n_streaks):
            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h - 25))
            cv2.line(img, (x, y), (x - 4, y + 22), (200, 210, 220), 1)

    # Optional relay-triggered enhancement (CLAHE contrast boost for Rain / Black Ice)
    if enhance:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enh = clahe.apply(l)
        img = cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------
# 3. SYNTHETIC LiDAR BIRD'S-EYE VIEW GENERATOR & FILTER
# ---------------------------------------------------------
def generate_lidar_bev(rain_mm: float, temp_c: float, wetness: float, apply_filter: bool):
    rng = np.random.default_rng(7)

    # Road ground return points (x: lateral -8..8 m, y: forward 2..35 m)
    gx = rng.uniform(-6.0, 6.0, 450)
    gy = rng.uniform(2.0, 35.0, 450)

    # Black ice causes specular reflection -> dropped road returns
    if temp_c <= 1.5 and wetness >= 0.4:
        keep_mask = ~((np.abs(gx) < 3.2) & (gy > 6.0) & (gy < 22.0))
        gx, gy = gx[keep_mask], gy[keep_mask]

    # Lead vehicle obstacle cluster at y ~ 18..22 m
    ox = rng.uniform(-1.0, 1.0, 140)
    oy = rng.uniform(18.0, 21.5, 140)

    # Airborne rain backscatter clutter
    n_clutter = int(rain_mm * 12)
    cx = rng.uniform(-7.0, 7.0, n_clutter)
    cy = rng.uniform(2.0, 28.0, n_clutter)

    raw_x = np.concatenate([gx, ox, cx])
    raw_y = np.concatenate([gy, oy, cy])

    if apply_filter and n_clutter > 0:
        # Simple spatial outlier suppression simulating relay downweighting/filtering
        keep_clutter = rng.random(n_clutter) < 0.15
        filt_x = np.concatenate([gx, ox, cx[keep_clutter]])
        filt_y = np.concatenate([gy, oy, cy[keep_clutter]])
        return filt_x, filt_y, ox, oy, n_clutter

    return raw_x, raw_y, ox, oy, n_clutter


# ---------------------------------------------------------
# 4. STREAMLIT INTERACTIVE DASHBOARD
# ---------------------------------------------------------
st.title("Weather-Adaptive Dual-Sensor Relay Middleware")
st.caption("Small-scale working software prototype demonstrating dynamic Camera-LiDAR gating across adverse weather.")

# Sidebar IoT weather telemetry controls
st.sidebar.header("IoT Weather Telemetry Inputs")
preset = st.sidebar.selectbox(
    "Quick Scenario Preset",
    ["Custom", "Clear Sky", "Dense Fog / Night", "Heavy Rain", "Black Ice"],
)

if preset == "Clear Sky":
    fog_d, rain_v, lux_v, temp_v, wet_v = 0.05, 0.0, 900.0, 24.0, 0.05
elif preset == "Dense Fog / Night":
    fog_d, rain_v, lux_v, temp_v, wet_v = 0.78, 2.0, 80.0, 14.0, 0.20
elif preset == "Heavy Rain":
    fog_d, rain_v, lux_v, temp_v, wet_v = 0.25, 35.0, 450.0, 19.0, 0.85
elif preset == "Black Ice":
    fog_d, rain_v, lux_v, temp_v, wet_v = 0.10, 0.0, 520.0, -1.0, 0.75
else:
    fog_d, rain_v, lux_v, temp_v, wet_v = 0.10, 5.0, 750.0, 20.0, 0.20

fog_density = st.sidebar.slider("Fog Density (0 = Clear, 1 = Dense)", 0.0, 1.0, fog_d, 0.01)
rain_mm = st.sidebar.slider("Rain Intensity (mm/hr)", 0.0, 50.0, rain_v, 0.5)
lux = st.sidebar.slider("Ambient Light (Lux)", 0.0, 1000.0, lux_v, 10.0)
temp_c = st.sidebar.slider("Road Surface Temp (°C)", -5.0, 40.0, temp_v, 0.5)
wetness = st.sidebar.slider("Surface Wetness Index", 0.0, 1.0, wet_v, 0.05)

# Run middleware
mode, cam_w, lidar_w, note, latency_ms = relay_middleware(fog_density, rain_mm, lux, temp_c, wetness)

# Status Banner
st.subheader(f"Active Relay Decision: {mode}")
st.info(note)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Camera Weight", f"{int(cam_w * 100)}%")
m2.metric("LiDAR Weight", f"{int(lidar_w * 100)}%")
m3.metric("Switching Latency", f"{latency_ms:.3f} ms")
m4.metric("Obstacle Confidence", "HIGH" if max(cam_w, lidar_w) >= 0.75 or (cam_w == 0.5) else "MODERATE")

# Visual feeds
col_cam, col_lidar = st.columns(2)

with col_cam:
    st.markdown("**Optical Camera Feed**")
    enhance_cam = mode in ("HEAVY RAIN MODE", "BLACK ICE MODE")
    cam_img = generate_camera_frame(fog_density, rain_mm, lux, temp_c, wetness, enhance=enhance_cam)
    cap_txt = "Enhanced (CLAHE contrast boost active)" if enhance_cam else ("Throttled / noisy in low visibility" if mode == "DENSE FOG / LOW-LIGHT MODE" else "Standard feed")
    st.image(cam_img, caption=cap_txt, use_container_width=True)

with col_lidar:
    st.markdown("**3D LiDAR Bird's-Eye View (BEV)**")
    filter_lidar = mode == "HEAVY RAIN MODE"
    lx, ly, ox, oy, n_clutter = generate_lidar_bev(rain_mm, temp_c, wetness, apply_filter=filter_lidar)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.set_facecolor("#0f172a")
    fig.patch.set_facecolor("#0f172a")
    ax.scatter(lx, ly, s=6, c="#38bdf8", alpha=0.65, label="Returns / Clutter")
    ax.scatter(ox, oy, s=12, c="#ef4444", alpha=0.9, label="Obstacle (Lead Vehicle)")
    ax.scatter([0], [0], s=70, c="#22c55e", marker="^", label="Ego Vehicle")
    ax.set_xlim(-8, 8)
    ax.set_ylim(-1, 36)
    ax.set_xlabel("Lateral Position (m)", color="#e2e8f0")
    ax.set_ylabel("Forward Distance (m)", color="#e2e8f0")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(loc="upper right", fontsize=8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    st.pyplot(fig)
    plt.close(fig)

    if mode == "BLACK ICE MODE":
        st.caption("Notice the dark gap ahead (6–22 m): LiDAR pulses reflect away from glazed black ice.")
    elif filter_lidar:
        st.caption(f"Backscatter clutter suppressed ({n_clutter} raw rain points filtered down).")
    else:
        st.caption(f"Active LiDAR mapping ({n_clutter} airborne clutter points present).")
