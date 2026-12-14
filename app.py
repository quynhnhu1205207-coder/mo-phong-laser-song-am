import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
import io
from scipy.io.wavfile import write

st.set_page_config(page_title="Mô phỏng Sóng âm & Phản xạ Laser", layout="wide")
st.markdown("""<style>
    .block-container {padding: 1rem 1.8rem 0.4rem 1.8rem !important;}
    h1 {font-size: 1.45rem !important; margin-bottom: 0.2rem !important;}
    h3 {font-size: 1.0rem !important; margin: 0.1rem 0 0.25rem 0 !important;}
    hr {margin: 0.35rem 0 !important;}
    .stAlert {padding: 0.4rem 0.8rem !important; margin: 0.2rem 0 !important;}
</style>""", unsafe_allow_html=True)

st.title("🔬 Mô phỏng Thí nghiệm Truyền Sóng Âm & Phản xạ Laser (KHTN 7)")

@st.cache_resource
def get_trained_ai():
    t_tr = np.linspace(0, 0.02, 2000)
    X_l, y_l = [], []
    np.random.seed(42)
    for f_s in range(100, 1001, 200):
        for a_s in range(20, 151, 40):
            cl = a_s * np.cos(2 * np.pi * f_s * t_tr)
            ns = cl + np.random.normal(0, 15, size=t_tr.shape)
            Xf = np.column_stack([np.roll(ns, i) for i in range(5)])
            X_l.append(Xf[5:]); y_l.append(cl[5:])
    mlp = MLPRegressor(hidden_layer_sizes=(24, 12), max_iter=200, random_state=42)
    return mlp.fit(np.vstack(X_l), np.concatenate(y_l))

ai_model = get_trained_ai()

def synced_control(label, min_v, max_v, def_v, step, key_p, fmt=None):
    sk, nk = f"{key_p}_s", f"{key_p}_n"
    st.session_state.setdefault(sk, def_v)
    st.session_state.setdefault(nk, def_v)
    st.sidebar.markdown(f"<small><b>{label}</b></small>", unsafe_allow_html=True)
    c1, c2 = st.sidebar.columns([2.1, 1.1])
    c1.slider(label, min_v, max_v, step=step, key=sk, on_change=lambda: st.session_state.update({nk: st.session_state[sk]}), label_visibility="collapsed")
    c2.number_input(label, min_v, max_v, step=step, format=fmt, key=nk, on_change=lambda: st.session_state.update({sk: st.session_state[nk]}), label_visibility="collapsed")
    return st.session_state[sk]

# --- THANH ĐIỀU KHIỂN BÊN TRÁI ---
st.sidebar.header("🔦 1. Trạm Phát (Laser & Nguồn âm)")
laser_on = st.sidebar.toggle("Bật nguồn Diode Laser 5V", value=True)
laser_angle = synced_control("Góc chiếu tia Laser (°)", -90.0, 90.0, 36.9, 0.1, "la", "%.1f")
f = synced_control("Tần số sóng âm f (Hz)", 100, 1000, 460, 10, "fq", "%d")
A_mm = synced_control("Biên độ nguồn âm A (mm)", 1.0, 15.0, 10.0, 0.5, "am", "%.1f")
A = A_mm * 10.0

st.sidebar.header("🪞 2. Tọa độ & Góc 2 Gương phẳng")
with st.sidebar.expander("⚙️ Cấu hình Gương 1 (G1)", expanded=True):
    m1_x = synced_control("Tọa độ X1 (cm)", 15.0, 85.0, 30.0, 0.5, "m1x", "%.1f")
    m1_y = synced_control("Tọa độ Y1 (cm)", 5.0, 45.0, 40.0, 0.5, "m1y", "%.1f")
    angle1 = synced_control("Góc nghiêng Gương 1 (°)", -90.0, 90.0, 18.4, 0.2, "a1", "%.1f")

with st.sidebar.expander("⚙️ Cấu hình Gương 2 (G2)", expanded=True):
    m2_x = synced_control("Tọa độ X2 (cm)", 15.0, 85.0, 70.0, 0.5, "m2x", "%.1f")
    m2_y = synced_control("Tọa độ Y2 (cm)", 5.0, 45.0, 40.0, 0.5, "m2y", "%.1f")
    angle2 = synced_control("Góc nghiêng Gương 2 (°)", -90.0, 90.0, -18.4, 0.2, "a2", "%.1f")

st.sidebar.header("⬛ 3. Vật cản & Xử lý AI")
shield_on = st.sidebar.toggle("Đặt lá chắn đen lên bàn", value=True)
shield_x = synced_control("Vị trí đặt lá chắn X (cm)", 15.0, 85.0, 50.0, 0.5, "sx", "%.1f")
shield_width = synced_control("Bề rộng lá chắn Y (cm)", 6.0, 30.0, 18.0, 0.5, "sw", "%.1f")
noise_env = synced_control("Nhiễu môi trường (mV)", 0, 40, 15, 1, "ns", "%d")
use_ai = st.sidebar.checkbox("Bật AI khử nhiễu (MLP)", value=True)

# --- THUẬT TOÁN DÒ TIA QUANG HỌC VẬT LÝ (RAY-TRACING) ---
def intersect_seg(ro, rd, p1, p2):
    v1, v2, v3 = ro - p1, p2 - p1, np.array([-rd[1], rd[0]])
    dot = v2[0]*v3[0] + v2[1]*v3[1]
    if abs(dot) < 1e-8: return None
    t1 = (v2[0]*v1[1] - v2[1]*v1[0]) / dot
    t2 = (v1[0]*v3[0] + v1[1]*v3[1]) / dot
    return (t1, ro + t1*rd) if (t1 > 1e-4 and 0.0 <= t2 <= 1.0) else None

r1, r2 = np.radians(angle1), np.radians(angle2)
m1 = (np.array([m1_x - 5*np.cos(r1), m1_y - 5*np.sin(r1)]), np.array([m1_x + 5*np.cos(r1), m1_y + 5*np.sin(r1)]), r1)
m2 = (np.array([m2_x - 5*np.cos(r2), m2_y - 5*np.sin(r2)]), np.array([m2_x + 5*np.cos(r2), m2_y + 5*np.sin(r2)]), r2)
sh = (np.array([shield_x, 25 - shield_width/2]), np.array([shield_x, 25 + shield_width/2]))
rx = (np.array([90.0, 23.0]), np.array([90.0, 27.0]))
walls = [(np.array([0,0]), np.array([100,0])), (np.array([100,0]), np.array([100,50])), (np.array([100,50]), np.array([0,50])), (np.array([0,50]), np.array([0,0]))]

ray_pts, received, bounces = [np.array([10.0, 25.0])], False, 0
if laser_on:
    pos, d = np.array([10.0, 25.0]), np.array([np.cos(np.radians(laser_angle)), np.sin(np.radians(laser_angle))])
    for _ in range(6):
        best_t, hit_p, hit_t, hit_n = float('inf'), None, None, None
        for mp1, mp2, ang in [m1, m2]:
            res = intersect_seg(pos, d, mp1, mp2)
            if res and res[0] < best_t: best_t, hit_p, hit_t, hit_n = res[0], res[1], "m", np.array([-np.sin(ang), np.cos(ang)])
        if shield_on:
            res = intersect_seg(pos, d, sh[0], sh[1])
            if res and res[0] < best_t: best_t, hit_p, hit_t = res[0], res[1], "s"
        res = intersect_seg(pos, d, rx[0], rx[1])
        if res and res[0] < best_t: best_t, hit_p, hit_t = res[0], res[1], "r"
        for wp1, wp2 in walls:
            res = intersect_seg(pos, d, wp1, wp2)
            if res and res[0] < best_t: best_t, hit_p, hit_t = res[0], res[1], "w"
        if hit_p is None: break
        ray_pts.append(hit_p)
        if hit_t == "r": received = True; break
        elif hit_t == "m": bounces += 1; pos = hit_p; d = d - 2.0*np.dot(d, hit_n)*hit_n
        else: break

# --- HIỂN THỊ 2 BIỂU ĐỒ CHÍNH ---
col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Sơ đồ mặt bàn quang học (Nhìn từ trên xuống)")
    fig1, ax1 = plt.subplots(figsize=(6, 2.55))
    ax1.set(xlim=(0, 100), ylim=(0, 50), aspect='equal', facecolor='#f4f8fb')
    ax1.set_xlabel("Trục X dọc bàn mica (cm)", fontsize=8.5); ax1.set_ylabel("Trục Y ngang bàn (cm)", fontsize=8.5)
    ax1.tick_params(labelsize=8); ax1.grid(True, linestyle='--', alpha=0.5, color='#88aacc')
    
    ax1.plot(10, 25, 'rs', markersize=8, label="Trạm Phát")
    rg = np.radians(laser_angle)
    ax1.plot([10, 10+4.5*np.cos(rg)], [25, 25+4.5*np.sin(rg)], 'darkred', lw=3)
    ax1.plot([90, 90], [23, 27], 'g-', lw=5, label="Trạm Thu")
    
    if shield_on:
        ax1.plot([sh[0][0], sh[1][0]], [sh[0][1], sh[1][1]], 'k-', lw=4, label=f"Lá chắn (X={shield_x:.1f})")
    
    for idx_m, (gx, gy) in enumerate([(m1_x, m1_y), (m2_x, m2_y)], start=1):
        ax1.add_patch(plt.Circle((gx, gy), 5.0, color='gray', fill=False, ls=':', alpha=0.6))
        ax1.text(gx, min(47.5, gy + 5.5), f"G{idx_m}", color='navy', fontsize=7.5, fontweight='bold', ha='center')
        
    ax1.plot([m1[0][0], m1[1][0]], [m1[0][1], m1[1][1]], 'b-', lw=3, label="Gương G1 & G2")
    ax1.plot([m2[0][0], m2[1][0]], [m2[0][1], m2[1][1]], 'b-', lw=3)
    
    if laser_on and len(ray_pts) > 1:
        pts = np.array(ray_pts)
        ax1.plot(pts[:,0], pts[:,1], 'r-', lw=1.6, label="Tia Laser")
        ax1.plot(pts[-1,0], pts[-1,1], 'ro', ms=4.5)
        
    ax1.legend(loc="lower right", fontsize=6.5, ncol=2); plt.tight_layout(pad=0.3)
    st.pyplot(fig1); plt.close(fig1)

with col2:
    st.subheader("2. Đồ thị sóng âm thu được (Dao động ký)")
    t = np.linspace(0, 0.01, 600)
    A_thu = A * ((0.95 ** bounces) if received else 0.0)
    np.random.seed(42)
    y_noisy = A_thu * np.cos(2 * np.pi * f * t) + np.random.normal(0, noise_env, size=t.shape)
    if received and use_ai:
        y_final = ai_model.predict(np.column_stack([np.roll(y_noisy, i) for i in range(5)]))
        if np.max(np.abs(y_final)) > 0: y_final = y_final * (A / np.max(np.abs(y_final)))
    else:
        y_final = y_noisy if laser_on else np.zeros_like(t)
    fig2, ax2 = plt.subplots(figsize=(6, 2.55))
    ax2.axhline(0, color='black', lw=0.9, alpha=0.6)
    if laser_on and noise_env > 0: ax2.plot(t*1000, y_noisy, color='gray', alpha=0.45, lw=1, label="Tín hiệu thô")
    ax2.plot(t*1000, y_final, color='tab:blue', lw=1.8, label="Li độ sóng thu")
    if received:
        A_d = A if use_ai else A_thu
        ax2.annotate("", xy=(0, A_d), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.4))
        ax2.text(0.18, A_d/2, f"A = {A_d:.0f} mV", color="crimson", fontsize=7.5, fontweight="bold", va="center")
    ax2.set(ylim=(-175, 175), xlabel="Trục hoành Ox: Thời gian t (ms)", ylabel="Trục tung Oy: Li độ / Điện áp (mV)")
    ax2.xaxis.label.set_size(8.5); ax2.yaxis.label.set_size(8.5); ax2.tick_params(labelsize=8)
    ax2.grid(True, ls='--', alpha=0.5); ax2.legend(loc="upper right", fontsize=7); plt.tight_layout(pad=0.3)
    st.pyplot(fig2); plt.close(fig2)

# --- TRẠNG THÁI & ÂM THANH ---
if not laser_on:
    st.warning("🔌 Nguồn Diode Laser đang TẮT. Hãy bật công tắc ở cột bên trái để phát tia.")
elif received:
    A_out = A if use_ai else A_thu
    st.success(f"🔊 Thông mạch ({'Truyền thẳng' if bounces==0 else f'Phản xạ qua {bounces} gương'})! Biên độ nguồn: {A_out/10:.1f} mm ({A_out:.0f} mV) | V_PP = {2*A_out:.1f} mV | f = {f} Hz")
else:
    st.error("🔇 Mất tín hiệu! Tia Laser bị lá chắn chặn lại hoặc phản xạ lệch khỏi Trạm Thu.")

fs_a = 16000; t_a = np.linspace(0, 2.0, fs_a * 2, endpoint=False)
def to_wav(sig):
    buf = io.BytesIO(); write(buf, fs_a, np.int16(np.clip(sig, -1.0, 1.0) * 32767)); return buf.getvalue()

ca1, ca2 = st.columns(2)
with ca1:
    st.caption(f"🎵 **Âm thanh gốc tại Trạm Phát (f = {f} Hz | A = {A_mm:.1f} mm):**")
    st.audio(to_wav((A / 150.0) * np.cos(2 * np.pi * f * t_a)), format="audio/wav")
with ca2:
    st.caption("📢 **Âm thanh phát ra Loa tại Trạm Thu (2.0s):**")
    if received:
        a_sig = ((A if use_ai else A_thu) / 150.0) * np.cos(2 * np.pi * f * t_a)
ca1, ca2 = st.columns(2)
with ca1:
    st.caption(f"🎵 **Âm thanh gốc tại Trạm Phát (f = {f} Hz | A = {A_mm:.1f} mm):**")
    st.audio(to_wav((A / 150.0) * np.cos(2 * np.pi * f * t_a)), format="audio/wav")
with ca2:
    st.caption("📢 **Âm thanh phát ra Loa tại Trạm Thu (2.0s):**")
    if received:
        a_sig = ((A if use_ai else A_thu) / 150.0) * np.cos(2 * np.pi * f * t_a)
        if not use_ai and noise_env > 0:
            a_sig += np.random.normal(0, (noise_env / 150.0) * 0.5, size=t_a.shape)
    else:
        a_sig = np.zeros_like(t_a)
    st.audio(to_wav(a_sig), format="audio/wav")
