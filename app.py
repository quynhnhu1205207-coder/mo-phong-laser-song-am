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
laser_angle = st.sidebar.slider("Góc chiếu tia Laser (độ)", -15.0, 60.0, 36.9, step=0.1, help="36.9°: Chiếu tới Gương 1 | 0.0°: Chiếu thẳng ngang")
f = st.sidebar.slider("Tần số sóng âm f (Hz)", 100, 1000, 460, step=20)
A = st.sidebar.slider("Biên độ sóng âm A (mV)", 10, 150, 100, step=10)

st.sidebar.divider()
st.sidebar.header("🪞 2. Vị trí Lá chắn & Hệ gương")
shield_on = st.sidebar.toggle("Đặt lá chắn đen lên bàn", value=True)
shield_x = st.sidebar.slider("Vị trí đặt lá chắn X (cm)", 15.0, 85.0, 50.0, step=1.0, help="Kéo để di chuyển lá chắn dọc theo chiều dài bàn mica")
shield_width = st.sidebar.slider("Bề rộng lá chắn Y (cm)", 10.0, 45.0, 32.0, step=1.0)
angle1 = st.sidebar.slider("Góc nghiêng Gương 1 (độ)", 0.0, 45.0, 18.4, step=0.2)
angle2 = st.sidebar.slider("Góc nghiêng Gương 2 (độ)", 0.0, 45.0, 18.4, step=0.2)

st.sidebar.divider()
st.sidebar.header("🤖 3. Mô-đun xử lý AI")
noise_env = st.sidebar.slider("Nhiễu ánh sáng môi trường (mV)", 0, 40, 15, step=5)
use_ai = st.sidebar.checkbox("Bật AI khử nhiễu & tái tạo sóng (MLP)", value=True)

# --- HÀM KIỂM TRA VA CHẠM TIA LASER VỚI LÁ CHẮN TẠI VỊ TRÍ shield_x ---
def check_shield_hit(p1, p2):
    if not shield_on:
        return None
    x1, y1 = p1
    x2, y2 = p2
    if (x1 <= shield_x <= x2) or (x2 <= shield_x <= x1):
        if abs(x2 - x1) < 1e-6:
            return None
        t_hit = (shield_x - x1) / (x2 - x1)
        y_hit = y1 + t_hit * (y2 - y1)
        if 0.0 <= y_hit <= shield_width:
            return (shield_x, y_hit)
    return None

# --- TÍNH TOÁN ĐƯỜNG TRUYỀN QUANG HỌC TRÊN MẶT BÀN ---
direct_pass = False
mirror_pass = False
ray_points = [(10.0, 25.0)]

if laser_on:
    rad_laser = np.radians(laser_angle)
    if abs(laser_angle - 36.9) <= 1.2:
        hit1 = check_shield_hit((10.0, 25.0), (30.0, 40.0))
        if hit1:
            ray_points.append(hit1)
        else:
            ray_points.append((30.0, 40.0))
            theta_ref1 = np.radians(2 * angle1 - laser_angle)
            if abs(angle1 - 18.4) <= 1.2:
                hit2 = check_shield_hit((30.0, 40.0), (70.0, 40.0))
                if hit2:
                    ray_points.append(hit2)
                else:
                    ray_points.append((70.0, 40.0))
                    if abs(angle2 - 18.4) <= 1.2:
                        hit3 = check_shield_hit((70.0, 40.0), (90.0, 25.0))
                        if hit3:
                            ray_points.append(hit3)
                        else:
                            ray_points.append((90.0, 25.0))
                            mirror_pass = True
                    else:
                        theta_ref2 = np.radians(-2 * angle2)
                        p_end2 = (95.0, np.clip(40.0 + 25.0 * np.tan(theta_ref2), 0.0, 50.0))
                        hit_err2 = check_shield_hit((70.0, 40.0), p_end2)
                        ray_points.append(hit_err2 if hit_err2 else p_end2)
            else:
                p_end1 = (90.0, np.clip(40.0 + 60.0 * np.tan(theta_ref1), 0.0, 50.0))
                hit_err1 = check_shield_hit((30.0, 40.0), p_end1)
                ray_points.append(hit_err1 if hit_err1 else p_end1)
    else:
        y_at_rx = 25.0 + (90.0 - 10.0) * np.tan(rad_laser)
        if abs(y_at_rx - 25.0) <= 1.5:
            p_target = (90.0, 25.0)
            hit_dir = check_shield_hit((10.0, 25.0), p_target)
            if hit_dir:
                ray_points.append(hit_dir)
            else:
                ray_points.append(p_target)
                direct_pass = True
        else:
            p_end = (95.0, np.clip(25.0 + 85.0 * np.tan(rad_laser), 0.0, 50.0))
            hit_free = check_shield_hit((10.0, 25.0), p_end)
            ray_points.append(hit_free if hit_free else p_end)

received = laser_on and (direct_pass or mirror_pass)

col1, col2 = st.columns(2)

# --- CỘT 1: SƠ ĐỒ BÀN QUANG HỌC (NHÌN TỪ TRÊN XUỐNG) ---
with col1:
    st.subheader("1. Sơ đồ mặt bàn quang học (Nhìn từ trên xuống)")
    fig1, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 50)
    ax1.set_facecolor('#f4f8fb')
    ax1.set_xlabel("Trục tọa độ X dọc bàn mica (cm)")
    ax1.set_ylabel("Trục tọa độ Y ngang bàn (cm)")
    ax1.grid(True, linestyle='--', alpha=0.5, color='#88aacc')
    
    # Vẽ Trạm Phát & Nòng Laser
    ax1.plot(10, 25, 'rs', markersize=10, label="Trạm Phát (Laser 5V)")
    rad_gun = np.radians(laser_angle)
    ax1.plot([10, 10 + 4.5*np.cos(rad_gun)], [25, 25 + 4.5*np.sin(rad_gun)], 'darkred', linewidth=4)
    
    # Vẽ Trạm Thu
    ax1.plot(90, 25, 'gs', markersize=10, label="Trạm Thu (Pin mặt trời)")
    
    # Vẽ lá chắn di động tại vị trí shield_x
    if shield_on:
        ax1.bar(shield_x, shield_width, width=1.8, bottom=0, color='#222222', label=f"Lá chắn (X = {shield_x:.0f} cm)")
    
    # Vẽ 2 gương phẳng + vòng chia độ
    for gx, gy in [(30, 40), (70, 40)]:
        circle = plt.Circle((gx, gy), 4.5, color='gray', fill=False, linestyle=':', alpha=0.6)
        ax1.add_patch(circle)
    rad1, rad2 = np.radians(angle1), np.radians(angle2)
    ax1.plot([30 - 4.5*np.cos(rad1), 30 + 4.5*np.cos(rad1)], [40 - 4.5*np.sin(rad1), 40 + 4.5*np.sin(rad1)], 'b-', linewidth=3.5, label="Gương phẳng 1 & 2")
    ax1.plot([70 - 4.5*np.cos(rad2), 70 + 4.5*np.cos(rad2)], [40 + 4.5*np.sin(rad2), 40 - 4.5*np.sin(rad2)], 'b-', linewidth=3.5)
    
    # Vẽ đường đi tia Laser
    if laser_on and len(ray_points) > 1:
        xs, ys = zip(*ray_points)
        ax1.plot(xs, ys, 'r-', linewidth=2, label="Tia Laser")
        ax1.plot(xs[-1], ys[-1], 'ro', markersize=5.5)
        
    ax1.legend(loc="lower right", fontsize=7.5)
    st.pyplot(fig1)
    plt.close(fig1)

# --- CỘT 2: ĐỒ THỊ DAO ĐỘNG KÝ ---
with col2:
    st.subheader("2. Đồ thị sóng âm thu được (Oscilloscope)")
    t = np.linspace(0, 0.01, 600)
    
    attenuation = 1.0 if direct_pass else (0.9 if mirror_pass else 0.0)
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
        
    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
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
        mode_txt = "Truyền thẳng" if direct_pass else "Phản xạ qua 2 gương vượt vật cản"
        st.success(f"🔊 Thông mạch ({mode_txt})! V_PP = {round(2*A_out, 1)} mV | V_RMS = {round(A_out/np.sqrt(2), 1)} mV | f = {f} Hz")
    else:
        st.error(f"🔇 Mất tín hiệu! Tia Laser bị lá chắn tại X = {shield_x:.0f} cm chặn lại hoặc chiếu lệch gương.")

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
