import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
import io
from scipy.io.wavfile import write

st.set_page_config(page_title="Mô phỏng Sóng âm & Phản xạ Laser", layout="wide")
st.title("🔬 Mô phỏng Thí nghiệm Truyền Sóng Âm & Phản xạ Laser (KHTN 7)")

# Thanh điều khiển tham số bên trái
st.sidebar.header("🎛️ Bảng điều khiển thông số")
f = st.sidebar.slider("Tần số sóng âm f (Hz)", 100, 1000, 460, step=20)
A = st.sidebar.slider("Biên độ sóng âm A (mV)", 10, 150, 100, step=10)
shield = st.sidebar.slider("Vị trí lá chắn đen (%)", 0, 100, 100, step=10)
angle1 = st.sidebar.slider("Góc nghiêng Gương 1 (độ)", 0.0, 45.0, 18.4, step=0.2)
angle2 = st.sidebar.slider("Góc nghiêng Gương 2 (độ)", 0.0, 45.0, 18.4, step=0.2)

st.sidebar.divider()
st.sidebar.header("🤖 Mô-đun xử lý AI")
noise_env = st.sidebar.slider("Nhiễu ánh sáng môi trường (mV)", 0, 40, 15, step=5)
use_ai = st.sidebar.checkbox("Bật AI khử nhiễu & tái tạo sóng (MLP)", value=True)

# Kiểm tra điều kiện tia Laser tới được Trạm Thu
direct_pass = (shield < 50)
mirror_pass = (abs(angle1 - 18.4) <= 1.5) and (abs(angle2 - 18.4) <= 1.5)
received = direct_pass or mirror_pass

col1, col2 = st.columns(2)

# Cột 1: Sơ đồ bàn quang học 2D
with col1:
    st.subheader("1. Đường truyền quang học trên bàn thí nghiệm")
    fig1, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 50)
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.plot(10, 25, 'rs', markersize=10, label="Trạm Phát (Laser)")
    ax1.plot(90, 25, 'gs', markersize=10, label="Trạm Thu (Pin mặt trời)")
    
    # Vẽ lá chắn
    shield_y = 25 * (shield / 100.0)
    ax1.plot([50, 50], [0, shield_y], 'k-', linewidth=5, label="Lá chắn")
    
    # Vẽ 2 gương
    ax1.plot([26, 34], [38.5, 41.5], 'b-', linewidth=3, label="Gương phẳng 1 & 2")
    ax1.plot([66, 74], [41.5, 38.5], 'b-', linewidth=3)
    
    # Vẽ tia Laser
    if direct_pass:
        ax1.plot([10, 90], [25, 25], 'r-', linewidth=2)
    else:
        ax1.plot([10, 50], [25, 25], 'r--', linewidth=1.5, alpha=0.6)
        ax1.plot([10, 30], [25, 40], 'r-', linewidth=2)
        if abs(angle1 - 18.4) <= 1.5:
            ax1.plot([30, 70], [40, 40], 'r-', linewidth=2)
            if abs(angle2 - 18.4) <= 1.5:
                ax1.plot([70, 90], [40, 25], 'r-', linewidth=2)
    ax1.legend(loc="lower right", fontsize=8)
    st.pyplot(fig1)

# Cột 2: Đồ thị dao động ký thời gian thực & Xử lý AI
with col2:
    st.subheader("2. Đồ thị sóng âm thu được (Oscilloscope)")
    t = np.linspace(0, 0.01, 1000) # Khung thời gian 10 ms
    
    # Suy hao 10% nếu đi qua 2 gương phản xạ
    attenuation = 1.0 if direct_pass else (0.9 if mirror_pass else 0.0)
    A_thu = A * attenuation
    
    np.random.seed(42)
    y_clean = A_thu * np.cos(2 * np.pi * f * t)
    y_noisy = y_clean + np.random.normal(0, noise_env, size=t.shape)
    
    # AI khử nhiễu và khôi phục biên độ
    if received and use_ai:
        window = 5
        X_feat = np.column_stack([np.roll(y_noisy, i) for i in range(window)])
        mlp = MLPRegressor(hidden_layer_sizes=(24, 12), max_iter=300, random_state=42)
        mlp.fit(X_feat[window:400], (A * np.cos(2 * np.pi * f * t))[window:400])
        y_final = mlp.predict(X_feat)
    else:
        y_final = y_noisy
        
    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    if noise_env > 0:
        ax2.plot(t * 1000, y_noisy, color='gray', alpha=0.5, linewidth=1, label="Tín hiệu thô (có nhiễu)")
    ax2.plot(t * 1000, y_final, color='tab:blue', linewidth=2, label="Tín hiệu đầu ra")
    ax2.set_ylim(-170, 170)
    ax2.set_xlabel("Thời gian t (ms)")
    ax2.set_ylabel("Điện áp thu (mV)")
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)
    st.pyplot(fig2)

    if received:
        A_out = A if use_ai else A_thu
        st.success(f"🔊 Tín hiệu thông mạch! V_PP = {round(2*A_out, 1)} mV | V_RMS = {round(A_out/np.sqrt(2), 1)} mV | Tần số f = {f} Hz")
    else:
        st.error("🔇 Mất tín hiệu! Tia Laser bị chặn hoặc đặt sai góc phản xạ gương (Góc chuẩn: 18.4°).")

# --- PHẦN 3: NGHE THỬ ÂM THANH TÁI TẠO ---
st.divider()
st.subheader("3. Kiểm thử âm thanh phát ra loa tại Trạm Thu")
fs_audio = 8000
t_audio = np.linspace(0, 0.8, int(fs_audio * 0.8), endpoint=False)
if received:
    amp_ratio = (A if use_ai else A_thu) / 150.0
    audio_sig = amp_ratio * np.cos(2 * np.pi * f * t_audio)
    if not use_ai and noise_env > 0:
        audio_sig += np.random.normal(0, (noise_env / 150.0) * 0.5, size=t_audio.shape)
    scaled = np.int16(np.clip(audio_sig, -1.0, 1.0) * 32767)
else:
    scaled = np.zeros_like(t_audio, dtype=np.int16)

buf = io.BytesIO()
write(buf, fs_audio, scaled)
st.audio(buf.getvalue(), format="audio/wav")
