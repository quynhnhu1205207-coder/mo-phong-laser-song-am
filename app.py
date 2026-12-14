import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
import io
from scipy.io.wavfile import write

st.set_page_config(page_title="Mô phỏng Sóng âm & Phản xạ Laser", layout="wide")

# --- CSS THU GỌN KHOẢNG TRỐNG ĐỂ NẰM GỌN TRONG 1 MÀN HÌNH LAPTOP ---
st.markdown("""
    <style>
        .block-container {
            padding-top: 1.0rem !important;
            padding-bottom: 0.4rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
        }
        h1 {
            font-size: 1.45rem !important;
            margin-bottom: 0.2rem !important;
            padding-bottom: 0.2rem !important;
        }
        h3 {
            font-size: 1.0rem !important;
            margin-top: 0.1rem !important;
            margin-bottom: 0.25rem !important;
        }
        hr {
            margin-top: 0.35rem !important;
            margin-bottom: 0.35rem !important;
        }
        .stAlert {
            padding: 0.4rem 0.8rem !important;
            margin-top: 0.2rem !important;
            margin-bottom: 0.2rem !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 0.8rem !important;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🔬 Mô phỏng Thí nghiệm Truyền Sóng Âm & Phản xạ Laser (KHTN 7)")

# --- BỘ NHỚ ĐỆM HUẤN LUYỆN AI 1 LẦN DUY NHẤT ---
@st.cache_resource
def get_trained_ai():
    t_train = np.linspace(0, 0.02, 2000)
    X_list, y_list = [], []
    np.random.seed(42)
    for freq_sample in range(100, 1001, 200):
        for amp_sample in range(20, 151, 40):
            clean = amp_sample * np.cos(2 * np.pi * freq_sample * t_train)
            noisy = clean + np.random.normal(0, 15, size=t_train.shape)
            window = 5
            X_feat = np.column_stack([np.roll(noisy, i) for i in range(window)])
            X_list.append(X_feat[window:])
            y_list.append(clean[window:])
    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    mlp = MLPRegressor(hidden_layer_sizes=(24, 12), max_iter=200, random_state=42)
    mlp.fit(X_all, y_all)
    return mlp

ai_model = get_trained_ai()

# --- HÀM TẠO CẶP THANH TRƯỢT + Ô NHẬP SỐ ĐỒNG BỘ 2 CHIỀU ---
def synced_control(label, min_val, max_val, default_val, step, key_prefix, fmt=None):
    s_key = f"{key_prefix}_slider"
    n_key = f"{key_prefix}_num"
    if s_key not in st.session_state:
        st.session_state[s_key] = default_val
    if n_key not in st.session_state:
        st.session_state[n_key] = default_val

    def update_from_slider():
        st.session_state[n_key] = st.session_state[s_key]

    def update_from_num():
        st.session_state[s_key] = st.session_state[n_key]

    st.sidebar.markdown(f"<small><b>{label}</b></small>", unsafe_allow_html=True)
    c_sl, c_num = st.sidebar.columns([2.2, 1.1])
    with c_sl:
        st.slider(
            label, min_value=min_val, max_value=max_val, step=step,
            key=s_key, on_change=update_from_slider, label_visibility="collapsed"
        )
    with c_num:
        st.number_input(
            label, min_value=min_val, max_value=max_val, step=step, format=fmt,
            key=n_key, on_change=update_from_num, label_visibility="collapsed"
        )
    return st.session_state[s_key]

# --- THANH ĐIỀU KHIỂN BÊN TRÁI ---
st.sidebar.header("🔦 1. Trạm Phát (Laser & Nguồn âm)")
laser_on = st.sidebar.toggle("Bật nguồn Diode Laser 5V", value=True)
laser_angle = synced_control("Góc chiếu tia Laser (°)", -90.0, 90.0, 36.9, 0.1, "laser_ang", "%.1f")
f = synced_control("Tần số sóng âm f (Hz)", 100, 1000, 460, 10, "freq", "%d")
A_mm = synced_control("Biên độ dao động nguồn âm A (mm)", 1.0, 15.0, 10.0, 0.5, "amp_mm", "%.1f")
A = A_mm * 10.0  # Quy đổi biên độ cơ học (mm) sang biên độ điện áp cảm biến quang (mV)

st.sidebar.header("🪞 2. Lá chắn & Hệ gương")
shield_on = st.sidebar.toggle("Đặt lá chắn đen lên bàn", value=True)
shield_x = synced_control("Vị trí đặt lá chắn X (cm)", 15.0, 85.0, 50.0, 0.5, "sh_x", "%.1f")
shield_width = synced_control("Bề rộng lá chắn Y (cm)", 6.0, 30.0, 18.0, 0.5, "sh_w", "%.1f")
angle1 = synced_control("Góc nghiêng Gương 1 (°)", -45.0, 45.0, 18.4, 0.2, "ang1", "%.1f")
angle2 = synced_control("Góc nghiêng Gương 2 (°)", -45.0, 45.0, -18.4, 0.2, "ang2", "%.1f")

st.sidebar.header("🤖 3. Xử lý AI")
noise_env = synced_control("Nhiễu ánh sáng môi trường (mV)", 0, 40, 15, 1, "noise", "%d")
use_ai = st.sidebar.checkbox("Bật AI khử nhiễu (MLP)", value=True)

# --- THUẬT TOÁN DÒ TIA QUANG HỌC VẬT LÝ (RAY-TRACING) ---
def intersect_segment(ray_origin, ray_dir, p1, p2):
    v1 = ray_origin - p1
    v2 = p2 - p1
    v3 = np.array([-ray_dir[1], ray_dir[0]])
    dot = v2[0] * v3[0] + v2[1] * v3[1]
    if abs(dot) < 1e-8:
        return None
    cross_2d = v2[0] * v1[1] - v2[1] * v1[0]
    t1 = cross_2d / dot
    t2 = (v1[0] * v3[0] + v1[1] * v3[1]) / dot
    if t1 > 1e-4 and 0.0 <= t2 <= 1.0:
        return t1, ray_origin + t1 * ray_dir
    return None

L_mirror = 5.0
r1, r2 = np.radians(angle1), np.radians(angle2)
m1_p1 = np.array([30.0 - L_mirror * np.cos(r1), 40.0 - L_mirror * np.sin(r1)])
m1_p2 = np.array([30.0 + L_mirror * np.cos(r1), 40.0 + L_mirror * np.sin(r1)])
m2_p1 = np.array([70.0 - L_mirror * np.cos(r2), 40.0 - L_mirror * np.sin(r2)])
m2_p2 = np.array([70.0 + L_mirror * np.cos(r2), 40.0 + L_mirror * np.sin(r2)])

sh_p1 = np.array([shield_x, 25.0 - shield_width / 2.0])
sh_p2 = np.array([shield_x, 25.0 + shield_width / 2.0])

rx_p1 = np.array([90.0, 23.0])
rx_p2 = np.array([90.0, 27.0])

walls = [
    (np.array([0.0, 0.0]), np.array([100.0, 0.0])),
    (np.array([100.0, 0.0]), np.array([100.0, 50.0])),
    (np.array([100.0, 50.0]), np.array([0.0, 50.0])),
    (np.array([0.0, 50.0]), np.array([0.0, 0.0]))
]

ray_points = [np.array([10.0, 25.0])]
received = False
bounce_count = 0

if laser_on:
    curr_pos = np.array([10.0, 25.0])
    rad_l = np.radians(laser_angle)
    curr_dir = np.array([np.cos(rad_l), np.sin(rad_l)])
    
    for _ in range(5):
        closest_t = float('inf')
        hit_point = None
        hit_type = None
        hit_normal = None
        
        for m_idx, (mp1, mp2, ang) in enumerate([(m1_p1, m1_p2, r1), (m2_p1, m2_p2, r2)]):
            res = intersect_segment(curr_pos, curr_dir, mp1, mp2)
            if res and res[0] < closest_t:
                closest_t, hit_point = res
                hit_type = "mirror"
                hit_normal = np.array([-np.sin(ang), np.cos(ang)])
                
        if shield_on:
            res = intersect_segment(curr_pos, curr_dir, sh_p1, sh_p2)
            if res and res[0] < closest_t:
                closest_t, hit_point = res
                hit_type = "shield"
                
        res = intersect_segment(curr_pos, curr_dir, rx_p1, rx_p2)
        if res and res[0] < closest_t:
            closest_t, hit_point = res
            hit_type = "receiver"
            
        for wp1, wp2 in walls:
            res = intersect_segment(curr_pos, curr_dir, wp1, wp2)
            if res and res[0] < closest_t:
                closest_t, hit_point = res
                hit_type = "wall"
                
        if hit_point is None:
            break
            
        ray_points.append(hit_point)
        if hit_type == "receiver":
            received = True
            break
        elif hit_type == "mirror":
            bounce_count += 1
            curr_pos = hit_point
            curr_dir = curr_dir - 2.0 * np.dot(curr_dir, hit_normal) * hit_normal
        else:
            break

# --- HÀNG 1: 2 BIỂU ĐỒ CHÍNH ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Sơ đồ mặt bàn quang học (Nhìn từ trên xuống)")
    fig1, ax1 = plt.subplots(figsize=(6, 2.55))
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 50)
    ax1.set_aspect('equal')
    ax1.set_facecolor('#f4f8fb')
    ax1.set_xlabel("Trục X dọc bàn mica (cm)", fontsize=8.5)
    ax1.set_ylabel("Trục Y ngang bàn (cm)", fontsize=8.5)
    ax1.tick_params(labelsize=8)
    ax1.grid(True, linestyle='--', alpha=0.5, color='#88aacc')
    
    ax1.plot(10, 25, 'rs', markersize=8, label="Trạm Phát")
    rad_gun = np.radians(laser_angle)
    ax1.plot([10, 10 + 4.5*np.cos(rad_gun)], [25, 25 + 4.5*np.sin(rad_gun)], 'darkred', linewidth=3)
    ax1.plot([rx_p1[0], rx_p2[0]], [rx_p1[1], rx_p2[1]], 'g-', linewidth=5, label="Trạm Thu")
    
    if shield_on:
        ax1.plot([sh_p1[0], sh_p2[0]], [sh_p1[1], sh_p2[1]], 'k-', linewidth=4, label=f"Lá chắn (X={shield_x:.1f})")
    
    for gx, gy in [(30, 40), (70, 40)]:
        circle = plt.Circle((gx, gy), 5.0, color='gray', fill=False, linestyle=':', alpha=0.6)
        ax1.add_patch(circle)
    ax1.plot([m1_p1[0], m1_p2[0]], [m1_p1[1], m1_p2[1]], 'b-', linewidth=3, label="Gương 1 & 2")
    ax1.plot([m2_p1[0], m2_p2[0]], [m2_p1[1], m2_p2[1]], 'b-', linewidth=3)
    
    if laser_on and len(ray_points) > 1:
        pts = np.array(ray_points)
        ax1.plot(pts[:, 0], pts[:, 1], 'r-', linewidth=1.6, label="Tia Laser")
        ax1.plot(pts[-1, 0], pts[-1, 1], 'ro', markersize=4.5)
        
    ax1.legend(loc="lower right", fontsize=6.5, ncol=2)
    plt.tight_layout(pad=0.3)
    st.pyplot(fig1)
    plt.close(fig1)

with col2:
    st.subheader("2. Đồ thị sóng âm thu được (Dao động ký)")
    t = np.linspace(0, 0.01, 600)
    attenuation = (0.95 ** bounce_count) if received else 0.0
    A_thu = A * attenuation
    
    np.random.seed(42)
    y_clean = A_thu * np.cos(2 * np.pi * f * t)
    y_noisy = y_clean + np.random.normal(0, noise_env, size=t.shape)
    
    if received and use_ai:
        window = 5
        X_feat = np.column_stack([np.roll(y_noisy, i) for i in range(window)])
        y_final = ai_model.predict(X_feat)
        if np.max(np.abs(y_final)) > 0:
            y_final = y_final * (A / np.max(np.abs(y_final)))
    else:
        y_final = y_noisy if laser_on else np.zeros_like(t)
        with col2:
    st.subheader("2. Đồ thị sóng âm thu được (Dao động ký)")
    t = np.linspace(0, 0.01, 600)
    attenuation = (0.95 ** bounce_count) if received else 0.0
    A_thu = A * attenuation
    
    np.random.seed(42)
    y_clean = A_thu * np.cos(2 * np.pi * f * t)
    y_noisy = y_clean + np.random.normal(0, noise_env, size=t.shape)
    
    if received and use_ai:
        window = 5
        X_feat = np.column_stack([np.roll(y_noisy, i) for i in range(window)])
        y_final = ai_model.predict(X_feat)
        if np.max(np.abs(y_final)) > 0:
            y_final = y_final * (A / np.max(np.abs(y_final)))
    else:
        y_final = y_noisy if laser_on else np.zeros_like(t)
        
    fig2, ax2 = plt.subplots(figsize=(6, 2.55))
    ax2.axhline(0, color='black', linewidth=0.9, alpha=0.6)
    if laser_on and noise_env > 0:
        ax2.plot(t * 1000, y_noisy, color='gray', alpha=0.45, linewidth=1, label="Tín hiệu thô")
    ax2.plot(t * 1000, y_final, color='tab:blue', linewidth=1.8, label="Li độ sóng thu")
    
    if received:
        A_disp = A if use_ai else A_thu
        ax2.annotate(
            "", xy=(0, A_disp), xytext=(0, 0),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.4)
        )
        ax2.text(0.18, A_disp / 2.0, f"A = {A_disp:.0f} mV", color="crimson", fontsize=7.5, fontweight="bold", va="center")

    ax2.set_ylim(-175, 175)
    ax2.set_xlabel("Trục hoành Ox: Thời gian t (ms)", fontsize=8.5)
    ax2.set_ylabel("Trục tung Oy: Li độ / Điện áp (mV)", fontsize=8.5)
    ax2.tick_params(labelsize=8)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc="upper right", fontsize=7)
    plt.tight_layout(pad=0.3)
    st.pyplot(fig2)
    plt.close(fig2)

# --- HÀNG 2: THANH TRẠNG THÁI & TRÌNH PHÁT ÂM THANH ---
if not laser_on:
    st.warning("🔌 Nguồn Diode Laser đang TẮT. Hãy bật công tắc ở cột bên trái để phát tia.")
elif received:
    A_out = A if use_ai else A_thu
    A_mm_out = A_out / 10.0
    mode_txt = "Truyền thẳng" if bounce_count == 0 else f"Phản xạ qua {bounce_count} gương"
    st.success(f"🔊 Thông mạch ({mode_txt})! Biên độ nguồn: {A_mm_out:.1f} mm ({A_out:.0f} mV) | V_PP = {round(2*A_out, 1)} mV | f = {f} Hz")
else:
    st.error("🔇 Mất tín hiệu! Tia Laser bị lá chắn chặn lại hoặc phản xạ lệch khỏi Trạm Thu.")

fs_audio = 16000
t_audio = np.linspace(0, 2.0, int(fs_audio * 2.0), endpoint=False)

def make_wav_bytes(sig_array):
    scaled = np.int16(np.clip(sig_array, -1.0, 1.0) * 32767)
    buf = io.BytesIO()
    write(buf, fs_audio, scaled)
    return buf.getvalue()

col_aud1, col_aud2 = st.columns(2)
with col_aud1:
    st.caption(f"🎵 **Âm thanh gốc tại Trạm Phát (f = {f} Hz | A = {A_mm:.1f} mm):**")
    sig_tx = (A / 150.0) * np.cos(2 * np.pi * f * t_audio)
    st.audio(make_wav_bytes(sig_tx), format="audio/wav")

with col_aud2:
    st.caption("📢 **Âm thanh phát ra Loa tại Trạm Thu (2.0s):**")
    if received:
        amp_ratio = (A if use_ai else A_thu) / 150.0
        audio_sig = amp_ratio * np.cos(2 * np.pi * f * t_audio)
        if not use_ai and noise_env > 0:
            audio_sig += np.random.normal(0, (noise_env / 150.0) * 0.5, size=t_audio.shape)
    else:
        audio_sig = np.zeros_like(t_audio)
    st.audio(make_wav_bytes(audio_sig), format="audio/wav")
