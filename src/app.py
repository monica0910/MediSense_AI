import streamlit as st
import google.generativeai as genai
from rag import RAGEngine
import os
import pandas as pd
import re
import matplotlib.pyplot as plt  

# =========================================================
# SETUP PAGE
# =========================================================
st.set_page_config(page_title="MediSense AI", page_icon="🩺", layout="centered")

# =========================================================
# API KEY (DEPLOY FRIENDLY)
# =========================================================
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except KeyError:
    st.error("API Key belum disetting di Streamlit Secrets (GEMINI_API_KEY).")
    st.stop()

genai.configure(api_key=api_key)

# =========================================================
# ✅ VISUALISASI: GRAFIK TINGKAT KEPARAHAN GEJALA (NEW)
# =========================================================
def tampilkan_visualisasi_keparahan(level: str):
    """
    Visualisasi Tingkat Keparahan Gejala (RINGAN/SEDANG/BERAT).
    Angka 1-3 hanya mapping untuk visualisasi kategori, bukan skala medis 1-10.
    """
    level = (level or "").upper().strip()
    mapping = {"RINGAN": 1, "SEDANG": 2, "BERAT": 3}
    value = mapping.get(level, 0)

    if value == 0:
        return  # belum ada severity, jangan tampilkan

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["Keparahan"], [value])
    ax.set_ylim(0, 3.2)
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["Ringan", "Sedang", "Berat"])
    ax.set_title("Visualisasi Tingkat Keparahan Gejala")
    ax.set_ylabel("Skala Keparahan (Kategori)")
    st.pyplot(fig)
    st.caption("Visualisasi ini bersifat edukatif dan bukan merupakan diagnosis medis.")

# =========================================================
# TOOL 1: RAG (FAISS)
# =========================================================
@st.cache_resource
def get_rag_engine():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(current_dir, "..", "data", "faiss.index")
    meta_path = os.path.join(current_dir, "..", "data", "meta.pkl")

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index tidak ditemukan: {index_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata tidak ditemukan: {meta_path}")

    return RAGEngine(
        index_path=index_path,
        meta_path=meta_path,
        use_local=True,
        min_score=0.40
    )

def cari_info_medis(keluhan: str):
    """
    Tool 1: Cari info penyakit paling mirip dari knowledge base (RAG).
    """
    engine = get_rag_engine()
    results = engine.retrieve(keluhan, top_k=3)

    if not results:
        return "Tidak ditemukan kecocokan yang cukup kuat di database."

    out = []
    for r in results:
        out.append(
            f"- Penyakit: {r.get('Disease','')}\n"
            f"  Gejala umum: {r.get('Symptoms','')}\n"
            f"  Deskripsi: {str(r.get('Description',''))[:220]}..."
        )
    return "\n\n".join(out)

# =========================================================
# TOOL 2: SEVERITY (RULE BASED)
# =========================================================
def cek_tingkat_keparahan(teks_gejala: str):
    t = (teks_gejala or "").lower()
    red = []

    if "sesak" in t or "sulit bernapas" in t:
        red.append("Sesak napas")
    if "nyeri dada" in t:
        red.append("Nyeri dada")
    if "pingsan" in t or "tidak sadar" in t:
        red.append("Penurunan kesadaran")
    if "kejang" in t:
        red.append("Kejang")
    if "demam" in t and ("39" in t or "40" in t or "tinggi" in t):
        red.append("Demam tinggi")
    if "lemah sebelah" in t or "bicara pelo" in t:
        red.append("Gejala stroke mendadak")

    if red:
        level = "BERAT"
    elif any(k in t for k in ["nyeri", "sakit", "mual", "pusing", "demam", "muntah", "diare"]):
        level = "SEDANG"
    else:
        level = "RINGAN"

    return {"level": level, "tanda_bahaya": red}

# =========================================================
# TOOL 3: KLASIFIKASI SISTEM TUBUH
# =========================================================
def klasifikasi_sistem_tubuh(teks_gejala: str):
    t = (teks_gejala or "").lower()
    systems = []

    if any(w in t for w in ["batuk", "pilek", "flu", "sesak", "napas", "tenggorokan"]):
        systems.append("Pernapasan")
    if any(w in t for w in ["mual", "muntah", "diare", "perut", "maag", "kembung"]):
        systems.append("Pencernaan")
    if any(w in t for w in ["pusing", "sakit kepala", "migren", "kejang", "kesemutan"]):
        systems.append("Saraf / Kepala")
    if any(w in t for w in ["bak", "kencing", "anyang", "urin"]):
        systems.append("Kemih")
    if any(w in t for w in ["ruam", "gatal", "bintik", "kulit"]):
        systems.append("Kulit")

    return ", ".join(systems) if systems else "Tidak terklasifikasi spesifik"

# =========================================================
# HELPER
# =========================================================
def extract_disease_names(rag_text: str, max_items: int = 3):
    """
    Ambil nama penyakit dari output string cari_info_medis.
    Cari baris yang diawali '- Penyakit:'.
    """
    if not rag_text:
        return []
    names = re.findall(r"-\s*Penyakit:\s*(.+)", rag_text)
    names = [n.strip() for n in names if n.strip()]
    return names[:max_items]

def split_systems(s: str):
    """
    "Pernapasan, Pencernaan" -> ["pernapasan", "pencernaan"]
    """
    if not s:
        return []
    return [x.strip().lower() for x in s.split(",") if x.strip()]

# =========================================================
# TOOL 4: REKOMENDASI RS SURABAYA (CSV FILTERING)
# =========================================================
@st.cache_data
def load_rs_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    rs_path = os.path.join(current_dir, "..", "data", "rumah_sakit_clean.csv")
    if not os.path.exists(rs_path):
        return None, f"File rumah_sakit_clean.csv tidak ditemukan di: {rs_path}"
    df = pd.read_csv(rs_path)
    return df, None

def rekomendasi_rumah_sakit_surabaya(
    fokus_sistem: str,
    tingkat_keparahan: str,
    kandidat_penyakit: str
):
    """
    Tool 4 FINAL:
    - Fokus: Tool 3
    - Severity: Tool 2
    - Kandidat penyakit: Tool 1 (string, akan diekstrak namanya)
    Filter Surabaya + mapping tipe RS + ranking focus match.
    Mapping FINAL:
    - BERAT  -> A
    - SEDANG -> B
    - RINGAN -> C/D
    """
    df, err = load_rs_data()
    if err:
        return err
    if df is None or df.empty:
        return "Data rumah sakit kosong."

    required_cols = ["kode", "nama_rs", "jenis", "tipe", "alamat", "fokus_penyakit"]
    for col in required_cols:
        if col not in df.columns:
            return f"Kolom '{col}' tidak ada di rumah_sakit_clean.csv. Kolom yang ada: {list(df.columns)}"

    # 1) Filter Surabaya
    df_sb = df[df["alamat"].astype(str).str.contains("surabaya", case=False, na=False)].copy()
    if df_sb.empty:
        return "Tidak ada RS Surabaya di dataset."

    # 2) Normalize tipe
    df_sb["tipe_norm"] = df_sb["tipe"].astype(str).str.upper().str.strip()
    sev = (tingkat_keparahan or "").upper().strip()

    # 3) Mapping severity -> tipe RS (FINAL)
    if sev == "BERAT":
        df2 = df_sb[df_sb["tipe_norm"].isin(["A"])].copy()
    elif sev == "SEDANG":
        df2 = df_sb[df_sb["tipe_norm"].isin(["B"])].copy()
    else:  # RINGAN
        df2 = df_sb[df_sb["tipe_norm"].isin(["C", "D"])].copy()

    # 4) Fallback jika kosong
    if df2.empty:
        if sev == "SEDANG":
            df2 = df_sb[df_sb["tipe_norm"].isin(["A"])].copy()
        elif sev == "RINGAN":
            df2 = df_sb[df_sb["tipe_norm"].isin(["B"])].copy()
        else:
            df2 = df_sb[df_sb["tipe_norm"].isin(["A"])].copy()

    if df2.empty:
        return "Tidak ada RS Surabaya yang sesuai tipe (berdasarkan severity) di dataset."

    # 5) Matching fokus penyakit
    disease_names = extract_disease_names(kandidat_penyakit, max_items=3)
    disease_keywords = [d.lower() for d in disease_names if d]
    systems = split_systems(fokus_sistem)

    system_synonyms = {
        "pernapasan": ["pernapasan", "paru", "respirasi", "batuk", "asma", "tenggorokan", "pneumonia", "tbc"],
        "pencernaan": ["pencernaan", "gastro", "lambung", "usus", "diare", "maag", "asam lambung"],
        "saraf / kepala": ["saraf", "neurologi", "kepala", "stroke", "migrain", "kejang", "pusing"],
        "kemih": ["kemih", "urologi", "urin", "ginjal", "kencing", "anyangan", "batu ginjal"],
        "kulit": ["kulit", "dermatologi", "ruam", "gatal", "eksim", "alergi", "bintik"],
    }

    sys_keys = []
    for s in systems:
        sys_keys.extend(system_synonyms.get(s, [s]))
    sys_keys = [k.lower() for k in sys_keys if k]

    def score_focus(fokus: str):
        fokus = str(fokus).lower()
        sys_hits = sum(1 for k in sys_keys if k and k in fokus)

        dis_hits = 0
        for d in disease_keywords:
            tokens = [t for t in re.split(r"[^a-z0-9]+", d) if len(t) >= 4]
            if any(t in fokus for t in tokens):
                dis_hits += 1

        return sys_hits, dis_hits

    df2["sys_hits"], df2["dis_hits"] = zip(*df2["fokus_penyakit"].apply(score_focus))

    # 6) Ranking tipe RS
    tipe_rank = {"A": 4, "B": 3, "C": 2, "D": 1}
    df2["tipe_rank"] = df2["tipe_norm"].map(tipe_rank).fillna(0).astype(int)

    # 7) Sort: disease match > system match > tipe
    df2 = df2.sort_values(by=["dis_hits", "sys_hits", "tipe_rank"], ascending=[False, False, False])

    top = df2.head(5)

    # fallback kalau semuanya 0 hit
    if top[["dis_hits", "sys_hits"]].sum().sum() == 0:
        fallback = df2.sort_values(by=["tipe_rank"], ascending=False).head(5)
        out = ["Tidak ditemukan RS yang match fokus penyakit. Berikut beberapa RS Surabaya dari dataset (prioritas tipe):"]
        for _, r in fallback.iterrows():
            out.append(f"- {r['nama_rs']} (Tipe {r['tipe_norm']}) — {r['alamat']}")
        return "\n".join(out)

    out = ["Rekomendasi RS di Surabaya (berdasarkan severity & fokus):"]
    if disease_names:
        out.append(f"Target kemungkinan: {', '.join(disease_names)}")
    if systems:
        out.append(f"Sistem terkait: {', '.join([s.title() for s in systems])}")
    out.append("")

    for _, r in top.iterrows():
        out.append(
            f"- {r['nama_rs']} (Tipe {r['tipe_norm']}, {r['jenis']})\n"
            f"  Alamat: {r['alamat']}\n"
            f"  Fokus: {r['fokus_penyakit']}"
        )
    return "\n\n".join(out)

# =========================================================
# SYSTEM INSTRUCTION (TANYA 1-1 + TOOLS)
# =========================================================
system_instruction = """
Anda adalah MediSense, asisten kesehatan yang ramah dan berhati-hati.

ATURAN UTAMA (WAJIB):
A) Jika user hanya menyapa (contoh: "Halo", "Hai", "Pagi"), balas sapaan ramah dan minta user menjelaskan keluhan utama.
   - JANGAN panggil tools pada fase sapaan.

B) Jika user mulai menyampaikan keluhan/gejala, Anda WAJIB melakukan tanya-jawab bertahap (1 per 1) sebelum memakai tools.
   Kumpulkan 4 informasi ini secara urut:
   1) Durasi (sejak kapan / berapa lama)
   2) Lokasi keluhan (bagian mana)
   3) Tingkat keparahan (ringan/sedang/berat atau skala 1–10)
   4) Gejala tambahan (demam/batuk/mual/dll)

C) Selama data belum lengkap, JANGAN panggil tools. Anda hanya boleh bertanya 1 pertanyaan lanjutan per balasan.
   - Jangan memberi analisis penyakit dulu.
   - Jangan menyebut diagnosis.

D) Setelah ke-4 data lengkap, lakukan urutan berikut:
   1) Panggil `klasifikasi_sistem_tubuh` memakai teks keluhan lengkap.
   2) Panggil `cek_tingkat_keparahan` memakai teks keluhan lengkap.
   3) Panggil `cari_info_medis` memakai teks keluhan lengkap.
   4) Panggil `rekomendasi_rumah_sakit_surabaya(fokus_sistem, tingkat_keparahan, kandidat_penyakit)`
      untuk memberi rekomendasi rumah sakit di Surabaya.
      Catatan mapping tipe RS:
      - RINGAN -> tipe C/D
      - SEDANG -> tipe B
      - BERAT  -> tipe A

FORMAT OUTPUT (SETELAH TOOL DIPAKAI):
1) Interpretasi Awal
2) Sistem tubuh terkait
3) Keparahan & tanda bahaya
4) Kemungkinan kondisi (2–3 kemungkinan dari RAG, tekankan “kemungkinan”)
5) Rekomendasi rumah sakit Surabaya
6) Saran aman di rumah
7) Kapan harus ke dokter/IGD
8) Catatan penting + disclaimer

DISCLAIMER wajib di akhir:
"Informasi ini hanya untuk edukasi awal dan bukan pengganti diagnosis dokter profesional."
"""

# =========================================================
# STREAMLIT UI
# =========================================================
st.markdown("""
<style>
body { background-color: #f3fbf7; }
.stChatMessage { border-radius: 10px; }
.stChatMessage[data-testid="stChatMessageUser"] {
  background-color: #E8F5E9; border: 1px solid #2E7D32;
}
.stChatMessage[data-testid="stChatMessageAssistant"] {
  background-color: #FFFFFF; border: 1px solid #ddd;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🩺 MediSense Agent")
    st.info("Mulai dengan menyapa dulu (Halo/Hai), lalu AI akan tanya 1–1 sebelum analisis.")
    st.caption("Bonus: AI bisa rekomendasikan RS Surabaya berdasarkan tingkat keparahan.")
    if st.button("Hapus Riwayat"):
        st.session_state.messages = []
        st.session_state.chat_session = None
        st.rerun()

# =========================================================
# INIT CHAT SESSION (AGENT + TOOLS)
# =========================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_session" not in st.session_state or st.session_state.chat_session is None:
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        tools=[
            cari_info_medis,
            cek_tingkat_keparahan,
            klasifikasi_sistem_tubuh,
            rekomendasi_rumah_sakit_surabaya,
        ],
        system_instruction=system_instruction
    )
    st.session_state.chat_session = model.start_chat(enable_automatic_function_calling=True)

# =========================================================
# CHAT UI (lebih rapi & tidak “aneh”)
# =========================================================
st.title("💬 Konsultasi Gejala")

if len(st.session_state.messages) == 0:
    st.info("Mulai dengan menyapa (mis. **Halo**). Setelah itu, jawab pertanyaan MediSense satu per satu ya 🙂")
else:
    st.caption("Jawab pertanyaan MediSense satu per satu agar analisisnya lebih akurat.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Tulis pesan... (contoh: Halo / Saya sakit kepala)")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Menyusun respons..."):
            try:
                response = st.session_state.chat_session.send_message(prompt)
                text = getattr(response, "text", "").strip() or "Maaf, respons kosong. Coba ulangi ya."
                # tampilkan jawaban agent (interpretasi, sistem, keparahan, dst)
                st.markdown(text)
                st.session_state.messages.append({"role": "assistant", "content": text})

                # ambil level keparahan dari jawaban
                m = re.search(r"\b(RINGAN|SEDANG|BERAT)\b", text.upper())
                level = m.group(1) if m else None

                # tampilkan grafik langsung di bawah bagian keparahan (dalam chat bubble yang sama)
                if level:
                 st.markdown("**📊 Visualisasi Tingkat Keparahan Gejala**")
                tampilkan_visualisasi_keparahan(level)


            except Exception as e:
                err = str(e).lower()

                if "429" in err or "quota" in err or "rate" in err:
                    st.warning(
                        "**Kuota/limit Gemini API sedang habis.**\n\n"
                        "- Tunggu **30–60 detik** lalu coba kirim lagi.\n"
                        "- Kalau masih gagal, kemungkinan **kuota harian free-tier** sudah habis (coba lagi besok).\n\n"
                        "Tips: saat demo, kirim pesan seperlunya agar request tidak cepat habis."
                    )
                else:
                    st.error(f"Terjadi kesalahan: {e}")
