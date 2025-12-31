import streamlit as st
import librosa, librosa.display
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter

# ---------------- UI ----------------
st.set_page_config(layout="wide")
st.title("🎧 Lo-Fi Studio PRO")

file = st.file_uploader("Upload Audio", ["wav", "mp3"])
if not file:
    st.stop()

y, sr = librosa.load(file, sr=None)

# ---------------- HELPERS ----------------
def filt(y, c, t):
    b, a = butter(2, c/(sr/2), t)
    return lfilter(b, a, y)

def band_eq(y, f, g):
    if g == 0:
        return y
    b, a = butter(2, [f*0.8/(sr/2), f*1.2/(sr/2)], btype="band")
    return y + lfilter(b, a, y) * (g/12)

def soft_compress(y, amt):
    return np.tanh(y * (1 + amt*6))

def chorus(y, amt):
    d = int(sr * 0.02)
    return y + amt * np.roll(y, d)

def tremolo(y, amt):
    t = np.arange(len(y)) / sr
    return y * (1 + amt * np.sin(2*np.pi*5*t))

def autopan(y, amt):
    t = np.arange(len(y)) / sr
    return y * (1 + amt * np.sin(2*np.pi*0.5*t))

def limiter(y, amt):
    lim = 1 - amt * 0.3
    return np.clip(y, -lim, lim)

# ---------------- CONTROLS ----------------
c1, c2, c3 = st.columns(3)

with c1:
    tempo = st.slider("Tempo", 0.5, 1.2, 1.0)
    pitch = st.slider("Pitch (semitones)", -6, 6, 0)
    gain = st.slider("Gain", 0.5, 2.0, 1.0)
    fade = st.slider("Fade In/Out (sec)", 0.0, 5.0, 1.0)

with c2:
    hiss = st.slider("Tape Hiss Removal", 0.0, 0.01, 0.003)
    vinyl = st.slider("Vinyl Noise", 0.0, 0.02, 0.005)
    crackle = st.slider("Crackle", 0.0, 0.01, 0.002)
    satur = st.slider("Saturation", 0.0, 1.0, 0.3)

with c3:
    wow = st.slider("Wow", 0.0, 0.02, 0.005)
    flutter = st.slider("Flutter", 0.0, 0.02, 0.005)
    bit = st.slider("Bit Crush", 4, 16, 12)
    sr_red = st.slider("Sample Rate Reduce", 1, 4, 1)

# ---------------- EQ ----------------
st.subheader("🎚 7-Band Equalizer")
freqs = [60,120,300,1000,3000,6000,10000]
eq = {}
cols = st.columns(7)
for f, col in zip(freqs, cols):
    with col:
        eq[f] = st.slider(f"{f} Hz", -12.0, 12.0, 0.0)

# ---------------- STANDARD LOFI ----------------
st.subheader("🎛 Standard Lo-Fi Convert")
lofi_mode = st.checkbox("Enable One-Click Standard Lo-Fi")

warmth = st.slider("Warmth", 0.0, 1.0, 0.4)
compress = st.slider("Soft Compression", 0.0, 1.0, 0.3)
chor = st.slider("Chorus", 0.0, 1.0, 0.2)
trem = st.slider("Tremolo", 0.0, 1.0, 0.2)
auto_p = st.slider("Auto Pan", 0.0, 1.0, 0.2)
limit = st.slider("Limiter", 0.0, 1.0, 0.5)

# ---------------- DSP ----------------
# Pitch
y = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=pitch)

# Tempo (librosa-safe)
D = librosa.stft(y)
y = librosa.istft(librosa.phase_vocoder(D, rate=tempo))

# EQ
for f in eq:
    y = band_eq(y, f, eq[f])

# Noise & texture
y -= np.random.randn(len(y)) * hiss
y += np.random.randn(len(y)) * vinyl
y += np.sign(np.random.randn(len(y))) * crackle

# Saturation
y = np.tanh(y * (1 + satur*5))

# Wow & Flutter
t = np.arange(len(y)) / sr
y *= 1 + wow*np.sin(2*np.pi*0.3*t) + flutter*np.sin(2*np.pi*6*t)

# Bit crush
y = np.round(y * (2**bit)) / (2**bit)

# Sample-rate reduction
y = y[::sr_red]

# Gain
y *= gain

# Fade
n = int(fade * sr)
if n > 0:
    y[:n] *= np.linspace(0,1,n)
    y[-n:] *= np.linspace(1,0,n)

# ---------------- STANDARD LOFI PIPELINE ----------------
if lofi_mode:
    D = librosa.stft(y)
    y = librosa.istft(librosa.phase_vocoder(D, rate=0.9))
    y = soft_compress(y, compress)
    y = chorus(y, chor)
    y = tremolo(y, trem)
    y = autopan(y, auto_p)
    y = limiter(y, limit)

# Normalize
y /= np.max(np.abs(y) + 1e-9)

# ---------------- OUTPUT ----------------
sf.write("lofi_output.wav", y, sr)
st.audio("lofi_output.wav")

# ---------------- VISUALS ----------------
v1, v2 = st.columns(2)

with v1:
    st.subheader("Waveform")
    fig, ax = plt.subplots()
    librosa.display.waveshow(y, sr=sr, ax=ax)
    st.pyplot(fig)

with v2:
    st.subheader("Normalized")
    fig, ax = plt.subplots()
    librosa.display.waveshow(y/np.max(np.abs(y)), sr=sr, ax=ax)
    st.pyplot(fig)

st.download_button("⬇ Download WAV", open("lofi_output.wav","rb"), "lofi_output.wav")
