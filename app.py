import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
import io
from scipy.io.wavfile import write

st.set_page_config(page_title="Mô phỏng Sóng âm & Phản xạ Laser", layout="wide")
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

# --- THANH ĐIỀU KHIỂN BÊN TRÁI ---
st.sidebar.header("🔦 1. Điều khiển Trạm Phát (Laser)")
laser_on = st.sidebar.toggle("Bật nguồn Diode Laser 5V", value=True)
laser_angle = st.sidebar.slider("Góc chiếu tia Laser (độ)", -30.0, 60.0, 36.9, step=0.1, help="36.9°: Chiếu tới Gương 1 | 0.0°: Chiếu thẳng ngang")
f = st.sidebar.slider("Tần số sóng âm f (Hz)", 100, 1000, 460, step=20)
A = st.sidebar.slider("Biên độ sóng âm A (mV)", 10, 150, 100, step=10)

st.sidebar.divider()
st.sidebar.header("🪞 2. Vị trí Lá chắn & Hệ gương")
shield_on = st.sidebar.toggle("Đặt lá chắn đen lên bàn", value=True)
shield_x = st.sidebar.slider("Vị trí đặt lá chắn X (cm)", 15.0, 85.0, 50.0, step=1.0)
shield_width = st.sidebar.slider("Bề rộng lá chắn Y (cm)", 6.0, 30.0, 18.0, step=1.0)
angle1 = st.sidebar.slider("Góc nghiêng Gương 1 (độ)", -45.0, 45.0, 18.4, step=0.2)
angle2 = st.sidebar.slider("Góc nghiêng Gương 2 (độ)", -45.0, 45.0, -18.4, step=0.2)

st.sidebar.divider()
st.sidebar.header("🤖 3. Mô-đun xử lý AI")
noise_env = st.sidebar.slider("Nhiễu ánh sáng môi trường (mV)", 0, 40, 15, step=5)
use_ai = st.sidebar.checkbox("Bật AI khử nhiễu & tái tạo sóng (MLP)", value=True)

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
# Định nghĩa các vật thể trên bàn quang học (100 x 50 cm)
# Gương 1 tại (30, 40), Gương 2 tại (70, 40), chiều dài mỗi gương 10 cm
L_mirror = 5.0
r1, r2 = np.radians(angle1), np.radians(angle2)
m1_p1 = np.array([30.0 - L_mirror * np.cos(r1), 40.0 - L_mirror * np.sin(r1)])
m1_p2 = np.array([30.0 + L_mirror * np.cos(r1), 40.0 + L_mirror * np.sin(r1)])
m2_p1 = np.array([70.0 - L_mirror * np.cos(r2), 40.0 - L_mirror * np.sin(r2)])
m2_p2 = np.array([70.0 + L_mirror * np.cos(r2), 40.0 + L_mirror * np.sin(r2)])

# Lá chắn đặt cân đối quanh trục Y = 25 cm
sh_p1 = np.array([shield_x, 25.0 - shield_width / 2.0])
sh_p2 = np.array([shield_x, 25.0 + shield_width / 2.0])

# Cảm biến Trạm Thu tại (90, 25) rộng 4 cm
rx_p1 = np.array([90.0, 23.0])
rx_p2 = np.array([90.0, 27.0])

# Biên bàn thí nghiệm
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
    
    for _ in range(5):  # Cho phép phản xạ tối đa 5 lần
        closest_t = float('inf')
        hit_point = None
        hit_type = None
        hit_normal = None
        
        # Kiểm tra va chạm Gương 1 & Gương 2
        for m_idx, (mp1, mp2, ang) in enumerate([(m1_p1, m1_p2, r1), (m2_p1, m2_p2, r2)]):
            res = intersect_segment(curr_pos, curr_dir, mp1, mp2)
            if res and res[0] < closest_t:
                closest_t, hit_point = res
                hit_type = "mirror"
                hit_normal = np.array([-np.sin(ang), np.cos(ang)])
                
        # Kiểm tra va chạm Lá chắn
        if shield_on:
            res = intersect_segment(curr_pos, curr_dir, sh_p1, sh_p2)
            if res and res[0] < closest_t:
                closest_t, hit_point = res
                hit_type = "shield"
                
        # Kiểm tra va chạm Trạm Thu
        res = intersect_segment(curr_pos, curr_dir, rx_p1, rx_p2)
        if res and res[0] < closest_t:
            closest_t, hit_point = res
            hit_type = "receiver"
            
        # Kiểm tra va chạm mép bàn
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
            # Công thức vector phản xạ chuẩn: R = D - 2*(D.N)*N
            curr_dir = curr_dir - 2.0 * np.dot(curr_dir, hit_normal) * hit_normal
        else:
            break

col1, col2 = st.columns(2)

# --- CỘT 1: SƠ ĐỒ BÀN QUANG HỌC ---
with col1:
    st.subheader("1. Sơ đồ mặt bàn quang học (Nhìn từ trên xuống)")
    fig1, ax1 = plt.subplots(figsize=(6, 3.3))
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 50)
    ax1.set_aspect('equal')  # Khóa tỷ lệ 1:1 để góc xoay và tia phản xạ khớp tuyệt đối
    ax1.set_facecolor('#f4f8fb')
    ax1.set_xlabel("Trục X dọc bàn mica (cm)")
    ax1.set_ylabel("Trục Y ngang bàn (cm)")
    ax1.grid(True, linestyle='--', alpha=0.5, color='#88aacc')
    
    # Trạm Phát & Nòng Laser
    ax1.plot(10, 25, 'rs', markersize=9, label="Trạm Phát (Laser 5V)")
    rad_gun = np.radians(laser_angle)
    ax1.plot([10, 10 + 4.5*np.cos(rad_gun)], [25, 25 + 4.5*np.sin(rad_gun)], 'darkred', linewidth=3.5)
    
    # Trạm Thu
    ax1.plot([rx_p1[0], rx_p2[0]], [rx_p1[1], rx_p2[1]], 'g-', linewidth=6, label="Trạm Thu (Pin mặt trời)")
    
    # Lá chắn
    if shield_on:
        ax1.plot([sh_p1[0], sh_p2[0]], [sh_p1[1], sh_p2[1]], 'k-', linewidth=4.5, label=f"Lá chắn (X = {shield_x:.0f} cm)")
    
    # Vòng chia độ & 2 gương phẳng
    for gx, gy in [(30, 40), (70, 40)]:
        circle = plt.Circle((gx, gy), 5.0, color='gray', fill=False, linestyle=':', alpha=0.6)
        ax1.add_patch(circle)
    ax1.plot([m1_p1[0], m1_p2[0]], [m1_p1[1], m1_p2[1]], 'b-', linewidth=3.5, label="Gương phẳng 1 & 2")
    ax1.plot([m2_p1[0], m2_p2[0]], [m2_p1[1], m2_p2[1]], 'b-', linewidth=3.5)
    
    # Vẽ đường đi tia Laser
    if laser_on and len(ray_points) > 1:
        pts = np.array(ray_points)
        ax1.plot(pts[:, 0], pts[:, 1], 'r-', linewidth=1.8, label="Tia Laser")
        ax1.plot(pts[-1, 0], pts[-1, 1], 'ro', markersize=5)
        
    ax1.legend(loc="lower right", fontsize=7)
    st.pyplot(fig1)
    plt.close(fig1)

# --- CỘT 2: ĐỒ THỊ DAO ĐỘNG KÝ ---
with col2:
    st.subheader("2. Đồ thị sóng âm thu được (Oscilloscope)")
    t = np.linspace(0, 0.01, 600)
    
    # Mỗi lần phản xạ gương suy hao 5% cường độ sáng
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
        
    fig2, ax2 = plt.subplots(figsize=(6, 3.3))
    if laser_on and noise_env > 0:
        ax2.plot(t * 1000, y_noisy, color='gray', alpha=0.45, linewidth=1, label="Tín hiệu thô (có nhiễu)")
    ax2.plot(t * 1000, y_final, color='tab:blue', linewidth=2, label="Tín hiệu đầu ra")
    ax2.set_ylim(-175, 175)
    ax2.set_xlabel("Thời gian t (ms)")
    ax2.set_ylabel("Điện áp thu (mV)")
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)
    st.pyplot(fig2)
    plt.close(fig2)

    if not laser_on:
        st.warning("🔌 Nguồn Diode Laser đang TẮT. Hãy bật công tắc ở cột bên trái để phát tia.")
    elif received:
        A_out = A if use_ai else A_thu
        mode_txt = "Truyền thẳng" if bounce_count == 0 else f"Phản xạ qua {bounce_count} gương"
        st.success(f"🔊 Thông mạch ({mode_txt})! V_PP = {round(2*A_out, 1)} mV | V_RMS = {round(A_out/np.sqrt(2), 1)} mV | f = {f} Hz")
    else:
        st.error("🔇 Mất tín hiệu! Tia Laser bị lá chắn chặn lại hoặc phản xạ lệch khỏi Trạm Thu.")

# --- PHẦN 3: NGHE THỬ ÂM THANH TÁI TẠO ---
st.divider()
st.subheader("3. Kiểm thử âm thanh phát ra loa tại Trạm Thu (2.0 giây)")

fs_audio = 16000
t_audio = np.linspace(0, 2.0, int(fs_audio * 2.0), endpoint=False)

def make_wav_bytes(sig_array):
    scaled = np.int16(np.clip(sig_array, -1.0, 1.0) * 32767)
    buf = io.BytesIO()
    write(buf, fs_audio, scaled)
    return buf.getvalue()

col_aud1, col_aud2 = st.columns(2)
with col_aud1:
    st.write(f"**Âm thanh gốc tại Trạm Phát ({f} Hz):**")
    sig_tx = (A / 150.0) * np.cos(2 * np.pi * f * t_audio)
    st.audio(make_wav_bytes(sig_tx), format="audio/wav")

with col_aud2:
    st.write("**Âm thanh phát ra Loa tại Trạm Thu:**")
    if received:
        amp_ratio = (A if use_ai else A_thu) / 150.0
        audio_sig = amp_ratio * np.cos(2 * np.pi * f * t_audio)
        if not use_ai and noise_env > 0:
            audio_sig += np.random.normal(0, (noise_env / 150.0) * 0.5, size=t_audio.shape)
    else:
        audio_sig = np.zeros_like(t_audio)
    st.audio(make_wav_bytes(audio_sig), format="audio/wav")

