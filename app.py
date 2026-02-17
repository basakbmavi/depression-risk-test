import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ─── PAGE CONFIG ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Depresyon Risk Değerlendirme Aracı",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── DARK THEME CUSTOM CSS ──────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Figtree:wght@400;600&display=swap');

    /* Global Dark Background */
    .stApp { 
        background-color: #0E1117; 
        color: #E0E0E0;
    }
    
    html, body, [class*="css"] { 
        font-family: 'Inter', sans-serif; 
    }

    /* Hide default streamlit elements */
    #MainMenu, footer, header { visibility: hidden; }

    /* Dark Mode Card Style */
    .card {
        background: #1E2329;
        border: 1px solid #30363D;
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        color: #E0E0E0;
    }

    /* Band cards - Dark Theme Optimized */
    .band-low {
        background: linear-gradient(135deg, #1B2E1D 0%, #142115 100%);
        border: 1px solid #2D5A27;
        border-radius: 20px; padding: 36px 28px;
        text-align: center; margin-bottom: 24px;
    }
    .band-moderate {
        background: linear-gradient(135deg, #332301 0%, #211601 100%);
        border: 1px solid #B7791F;
        border-radius: 20px; padding: 36px 28px;
        text-align: center; margin-bottom: 24px;
    }
    .band-high {
        background: linear-gradient(135deg, #3D1010 0%, #2A0A0A 100%);
        border: 1px solid #9B2C2C;
        border-radius: 20px; padding: 36px 28px;
        text-align: center; margin-bottom: 24px;
    }

    /* Warning box */
    .warning-box {
        background: #2C1A05; border: 1px solid #634218;
        border-radius: 12px; padding: 18px 22px;
        margin-bottom: 24px; color: #FFD399;
    }

    /* Crisis box */
    .crisis-box {
        background: #241231; border: 1px solid #5B2C7A;
        border-radius: 14px; padding: 18px 22px;
        margin-bottom: 24px; color: #E9D5FF;
    }

    /* Disclaimer */
    .disclaimer-box {
        background: #161B22; border: 1px solid #30363D;
        border-radius: 12px; padding: 14px 18px;
        font-size: 12px; color: #8B949E;
        line-height: 1.7; margin-bottom: 24px;
    }

    /* Gauge */
    .gauge-container {
        position: relative; height: 28px;
        border-radius: 14px; overflow: hidden;
        background: #30363D; margin-bottom: 8px;
    }
    .gauge-low { position:absolute; left:0; top:0; bottom:0; background:#238636; border-radius:14px 0 0 14px; }
    .gauge-mid { position:absolute; top:0; bottom:0; background:#D29922; }
    .gauge-high { position:absolute; top:0; bottom:0; right:0; background:#DA3633; border-radius:0 14px 14px 0; }
    .gauge-marker {
        position:absolute; top:-4px; bottom:-4px; width:4px;
        background:#FFFFFF; border-radius:2px;
        box-shadow: 0 0 8px rgba(255,255,255,0.6);
    }

    /* Suggestion items */
    .suggestion-item {
        padding: 10px 0;
        border-bottom: 1px solid #30363D;
        font-size: 14px; color: #C9D1D9; line-height: 1.6;
    }
    .suggestion-item:last-child { border-bottom: none; }

    /* Progress bar override */
    .stProgress > div > div > div > div {
        background-color: #58A6FF;
    }

    /* Form labels & Inputs */
    label, p, span { color: #E0E0E0 !important; }
    
    .stSelectbox, .stSlider, .stNumberInput {
        color: #FFFFFF !important;
    }

    /* Sensitivity warning */
    .sensitive-warning {
        background: #2C1A05; border: 1px solid #634218;
        border-radius: 10px; padding: 12px 16px;
        margin-bottom: 16px; font-size: 13px;
        color: #FFA657; line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)


# ─── BUNDLE LOADING ─────────────────────────────────────────────────
@st.cache_resource
def load_bundle(segment):
    filename = f"bundle_{segment.capitalize()}.joblib"
    path = Path(__file__).parent / filename
    if path.exists():
        return joblib.load(path)
    return None


# ─── QUESTION DEFINITIONS ──────────────────────────────────────────
QUESTIONS = {
    "Age_Clean": {
        "label": "Yaşınız",
        "type": "number",
        "min": 18, "max": 65, "step": 1, "default": 25,
        "icon": "🎂",
    },
    "Gender_Enc": {
        "label": "Cinsiyet",
        "type": "select",
        "options": {"Kadın": 0, "Erkek": 1},
        "icon": "👤",
    },
    "Degree_Clean_Enc": {
        "label": "Eğitim Düzeyi",
        "type": "select",
        "options": {"Lise": 1, "Lisans": 2, "Yüksek Lisans": 3, "Doktora": 4},
        "icon": "🎓",
    },
    "Sleep_Hours": {
        "label": "Günlük Uyku Süresi (saat)",
        "type": "slider",
        "min": 2.0, "max": 12.0, "step": 0.5, "default": 7.0,
        "icon": "🌙",
    },
    "Dietary_Habits_Enc": {
        "label": "Beslenme Alışkanlıkları",
        "type": "select",
        "options": {"Sağlıksız": 0, "Orta": 1, "Sağlıklı": 2},
        "icon": "🥗",
    },
    "Work_Study_Hours_Clean": {
        "label": "Günlük Çalışma / Ders Süresi (saat)",
        "type": "slider",
        "min": 0.0, "max": 16.0, "step": 0.5, "default": 8.0,
        "icon": "⏰",
    },
    "Academic_Pressure": {
        "label": "Akademik Baskı Düzeyi",
        "type": "likert",
        "min": 1, "max": 5,
        "anchors": ["Çok Düşük", "Düşük", "Orta", "Yüksek", "Çok Yüksek"],
        "icon": "📚",
    },
    "Study_Satisfaction": {
        "label": "Eğitim Memnuniyeti",
        "type": "likert",
        "min": 1, "max": 5,
        "anchors": ["Çok Düşük", "Düşük", "Orta", "Yüksek", "Çok Yüksek"],
        "icon": "📝",
    },
    "CGPA_Clean": {
        "label": "Not Ortalaması (100 üzerinden)",
        "type": "slider",
        "min": 0.0, "max": 100.0, "step": 1.0, "default": 70.0,
        "icon": "📊",
        "transform": lambda v: v / 10,
    },
    "Work_Pressure": {
        "label": "İş Baskısı Düzeyi",
        "type": "likert",
        "min": 1, "max": 5,
        "anchors": ["Çok Düşük", "Düşük", "Orta", "Yüksek", "Çok Yüksek"],
        "icon": "💼",
    },
    "Job_Satisfaction": {
        "label": "İş Memnuniyeti",
        "type": "likert",
        "min": 1, "max": 5,
        "anchors": ["Çok Düşük", "Düşük", "Orta", "Yüksek", "Çok Yüksek"],
        "icon": "🤝",
    },
    "Financial_Stress": {
        "label": "Finansal Stres Düzeyi",
        "type": "likert",
        "min": 1, "max": 5,
        "anchors": ["Çok Düşük", "Düşük", "Orta", "Yüksek", "Çok Yüksek"],
        "icon": "💰",
    },
    "Family_History_of_Mental_Illness_Enc": {
        "label": "Ailenizde ruh sağlığı sorunu öyküsü var mı?",
        "type": "binary",
        "options": {"Hayır": 0, "Evet": 1},
        "icon": "👪",
    },
    "Have_you_ever_had_suicidal_thoughts_Enc": {
        "label": "Son zamanlarda kendinize zarar vermeyi düşündüğünüz oldu mu?",
        "type": "binary",
        "sensitive": True,
        "options": {"Hayır": 0, "Evet": 1},
        "icon": "💬",
    },
}

SEGMENT_FEATURES = {
    "student": [
        "Age_Clean", "Gender_Enc", "Degree_Clean_Enc",
        "Sleep_Hours", "Dietary_Habits_Enc", "Work_Study_Hours_Clean",
        "Academic_Pressure", "Study_Satisfaction", "CGPA_Clean",
        "Financial_Stress",
        "Family_History_of_Mental_Illness_Enc",
        "Have_you_ever_had_suicidal_thoughts_Enc",
    ],
    "professional": [
        "Age_Clean", "Gender_Enc", "Degree_Clean_Enc",
        "Sleep_Hours", "Dietary_Habits_Enc", "Work_Study_Hours_Clean",
        "Work_Pressure", "Job_Satisfaction",
        "Financial_Stress",
        "Family_History_of_Mental_Illness_Enc",
        "Have_you_ever_had_suicidal_thoughts_Enc",
    ],
}


# ─── BAND CONTENT ──────────────────────────────────────────────────
BANDS = {
    "LOW": {
        "color": "#4ADE80",
        "css_class": "band-low",
        "title": "Düşük Risk",
        "icon": "✅",
        "message": (
            "Değerlendirme sonuçlarınız düşük risk düzeyine işaret etmektedir. "
            "Bu olumlu bir göstergedir; ancak ruh sağlığınıza dikkat etmeye devam etmeniz önerilir."
        ),
        "suggestions": [
            "Düzenli uyku ve beslenme alışkanlıklarınızı sürdürün",
            "Sosyal bağlarınızı güçlendirin",
            "Düzenli fiziksel aktivite yapın",
        ],
    },
    "MODERATE": {
        "color": "#FBBF24",
        "css_class": "band-moderate",
        "title": "Orta Risk",
        "icon": "⚠️",
        "message": (
            "Değerlendirme sonuçlarınız bazı risk faktörlerinin varlığına işaret etmektedir. "
            "Bu bir tanı değildir. Bir uzmandan destek almanız faydalı olabilir."
        ),
        "suggestions": [
            "Bir psikolog veya psikolojik danışmanla görüşmeyi düşünün",
            "Stres yönetimi tekniklerini keşfedin (nefes egzersizleri, meditasyon)",
            "Uyku düzeninizi ve beslenmenizi gözden geçirin",
            "Güvendiğiniz biriyle duygularınızı paylaşın",
        ],
    },
    "HIGH": {
        "color": "#F87171",
        "css_class": "band-high",
        "title": "Yüksek Risk",
        "icon": "🔴",
        "message": (
            "Değerlendirme sonuçlarınız daha yüksek risk faktörlerine işaret etmektedir. "
            "Bu bir tanı değildir. Profesyonel destek almanız önemle önerilmektedir."
        ),
        "suggestions": [
            "En kısa sürede bir ruh sağlığı uzmanına başvurun",
            "Kendinizi yalnız hissetmeyin — destek almak güç göstergesidir",
            "ALO 183 Psikolojik Destek Hattı'nı arayabilirsiniz (7/24 ücretsiz)",
        ],
    },
}


# ─── SESSION STATE INIT ────────────────────────────────────────────
def init_state():
    defaults = {
        "phase": "consent",
        "segment": None,
        "step": 0,
        "answers": {},
        "result": None,
        "show_crisis": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


def reset():
    for k in ["phase", "segment", "step", "answers", "result", "show_crisis"]:
        del st.session_state[k]
    init_state()


# ─── PREDICTION ─────────────────────────────────────────────────────
def predict(segment, answers):
    bundle = load_bundle(segment)
    features = SEGMENT_FEATURES[segment]

    if bundle is not None:
        model = bundle["model"]
        feat_names = bundle["features"]
        thr_mid = bundle.get("thr_mid", bundle.get("threshold", 0.5))
        thr_high = bundle.get("thr_high", thr_mid + 0.15)

        row = {}
        for f in feat_names:
            val = answers.get(f, 0)
            q = QUESTIONS.get(f)
            if q and "transform" in q:
                val = q["transform"](val)
            row[f] = val
        X = pd.DataFrame([row])[feat_names]
        prob = float(model.predict_proba(X)[:, 1][0])
    else:
        transformed = {}
        for f in features:
            val = answers.get(f, 0)
            q = QUESTIONS.get(f)
            if q and "transform" in q:
                val = q["transform"](val)
            transformed[f] = val
        prob = _heuristic_score(segment, transformed, features)
        thr_mid = 0.35 if segment == "student" else 0.40
        thr_high = 0.58 if segment == "student" else 0.62

    thr_high = max(thr_high, thr_mid)
    if prob >= thr_high:
        band = "HIGH"
    elif prob >= thr_mid:
        band = "MODERATE"
    else:
        band = "LOW"

    return {
        "prob": prob,
        "band": band,
        "thr_mid": thr_mid,
        "thr_high": thr_high,
        "is_real_model": bundle is not None,
    }


def _heuristic_score(segment, answers, features):
    weights = {
        "Have_you_ever_had_suicidal_thoughts_Enc": 0.25,
        "Family_History_of_Mental_Illness_Enc": 0.12,
        "Financial_Stress": 0.11,
        "Academic_Pressure": 0.11,
        "Work_Pressure": 0.11,
        "Sleep_Hours": -0.08,
        "Study_Satisfaction": -0.08,
        "Job_Satisfaction": -0.08,
        "Dietary_Habits_Enc": -0.06,
    }
    score = 0.3
    for k in features:
        v = answers.get(k, 0)
        w = weights.get(k, 0)
        if k == "Sleep_Hours":
            score += w * (1 - min(v, 9) / 9)
        elif k in ("Study_Satisfaction", "Job_Satisfaction"):
            score += w * (1 - v / 5)
        elif k == "Dietary_Habits_Enc":
            score += w * (1 - v / 2)
        elif k in ("Financial_Stress", "Academic_Pressure", "Work_Pressure"):
            score += w * (v / 5)
        else:
            score += w * v
    return max(0.02, min(0.98, score))


# ─── RENDER HELPERS ─────────────────────────────────────────────────

def render_question_input(key, q):
    if q["type"] == "number":
        return st.number_input(
            q["label"],
            min_value=q["min"], max_value=q["max"],
            step=q["step"], value=q["default"],
            key=f"q_{key}",
        )
    elif q["type"] == "slider":
        return st.slider(
            q["label"],
            min_value=float(q["min"]), max_value=float(q["max"]),
            step=float(q["step"]), value=float(q["default"]),
            key=f"q_{key}",
        )
    elif q["type"] == "select":
        options = list(q["options"].keys())
        choice = st.radio(q["label"], options, horizontal=True, key=f"q_{key}")
        return q["options"][choice]
    elif q["type"] == "binary":
        options = list(q["options"].keys())
        choice = st.radio(q["label"], options, horizontal=True, key=f"q_{key}")
        return q["options"][choice]
    elif q["type"] == "likert":
        anchors = q["anchors"]
        choice = st.radio(
            q["label"],
            options=range(q["min"], q["max"] + 1),
            format_func=lambda x: f"{x} — {anchors[x - q['min']]}",
            horizontal=True,
            key=f"q_{key}",
        )
        return choice
    return 0


def render_gauge(prob, thr_mid, thr_high):
    mid_pct = thr_mid * 100
    high_pct = thr_high * 100
    marker_pct = min(prob, 0.97) * 100

    gauge_html = f"""
    <div class="card">
        <div style="font-size:13px; font-weight:600; color:#8B949E; margin-bottom:14px;">
            Risk Skalası
        </div>
        <div class="gauge-container">
            <div class="gauge-low" style="width:{mid_pct}%;"></div>
            <div class="gauge-mid" style="left:{mid_pct}%; width:{high_pct - mid_pct}%;"></div>
            <div class="gauge-high" style="left:{high_pct}%;"></div>
            <div class="gauge-marker" style="left:{marker_pct}%; transform:translateX(-2px);"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:11px; color:#8B949E; margin-top:6px;">
            <span>Düşük Risk</span>
            <span>Orta Risk</span>
            <span>Yüksek Risk</span>
        </div>
    </div>
    """
    st.markdown(gauge_html, unsafe_allow_html=True)


def render_crisis_resources():
    st.markdown("""
    <div class="crisis-box">
        <div style="font-size:13px; font-weight:600; color:#E9D5FF; margin-bottom:6px;">
            🆘 Destek Hatları
        </div>
        <div style="font-size:13px; color:#D1B3FF; line-height:1.8;">
            <strong>ALO 183</strong> — Psikolojik Destek Hattı (7/24, ücretsiz)<br/>
            <strong>112</strong> — Acil Yardım<br/>
            <strong>SABIM 184</strong> — Sağlık Bakanlığı İletişim
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
# PHASE 1: CONSENT
# ═════════════════════════════════════════════════════════════════════
def page_consent():
    st.markdown("<div style='text-align:center; font-size:48px; margin-bottom:8px;'>🧠</div>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align:center; font-size:26px; margin-bottom:4px; color:white;'>Depresyon Risk Değerlendirme Aracı</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; font-size:14px; color:#8B949E; margin-bottom:28px;'>Bu araç, makine öğrenmesi tabanlı bir ön tarama aracıdır. Klinik tanı koymaz ve bir uzman değerlendirmesinin yerini almaz.</p>", unsafe_allow_html=True)

    st.markdown("""
    <div class="warning-box">
        <div style="font-size:13px; font-weight:600; margin-bottom:8px;">⚠️ Kullanmadan Önce</div>
        <ul style="font-size:13px; line-height:1.9; margin:0; padding-left:18px;">
            <li>Sonuçlar kesin tanı değildir, olası risk düzeyini gösterir</li>
            <li>Verileriniz kaydedilmez ve hiçbir yere iletilmez</li>
            <li>Yanıtlarınız yalnızca bu oturumda kullanılır</li>
            <li>Kendinizi kötü hissediyorsanız ALO 183'yi arayabilirsiniz</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("✔  Anladım, Devam Et", use_container_width=True, type="primary"):
            st.session_state.phase = "segment"
            st.rerun()


# ═════════════════════════════════════════════════════════════════════
# PHASE 2: SEGMENT SELECTION
# ═════════════════════════════════════════════════════════════════════
def page_segment():
    st.markdown("<p style='text-align:center; font-size:15px; color:#8B949E; margin-bottom:24px;'>Size uygun değerlendirme için durumunuzu seçin:</p>", unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown("<div style='text-align:center; font-size:40px;'>🎓</div>", unsafe_allow_html=True)
        st.markdown("<div style='text-align:center; font-size:17px; font-weight:700; color:white;'>Öğrenci</div>", unsafe_allow_html=True)
        st.markdown("<div style='text-align:center; font-size:12px; color:#8B949E; margin-bottom:12px;'>Lise, lisans veya lisansüstü</div>", unsafe_allow_html=True)
        if st.button("Öğrenci Olarak Devam Et", use_container_width=True, key="seg_student"):
            st.session_state.segment = "student"
            st.session_state.step = 0
            st.session_state.answers = {}
            st.session_state.phase = "questions"
            st.rerun()

    with col2:
        st.markdown("<div style='text-align:center; font-size:40px;'>💼</div>", unsafe_allow_html=True)
        st.markdown("<div style='text-align:center; font-size:17px; font-weight:700; color:white;'>Çalışan</div>", unsafe_allow_html=True)
        st.markdown("<div style='text-align:center; font-size:12px; color:#8B949E; margin-bottom:12px;'>Herhangi bir işte aktif çalışan</div>", unsafe_allow_html=True)
        if st.button("Çalışan Olarak Devam Et", use_container_width=True, key="seg_prof"):
            st.session_state.segment = "professional"
            st.session_state.step = 0
            st.session_state.answers = {}
            st.session_state.phase = "questions"
            st.rerun()


# ═════════════════════════════════════════════════════════════════════
# PHASE 3: QUESTIONS
# ═════════════════════════════════════════════════════════════════════
def page_questions():
    segment = st.session_state.segment
    features = SEGMENT_FEATURES[segment]
    step = st.session_state.step
    total = len(features)
    key = features[step]
    q = QUESTIONS[key]

    st.progress((step + 1) / total, text=f"{step + 1} / {total}")

    if q.get("sensitive"):
        st.markdown("""<div class="sensitive-warning">💛 Bu soru hassas bir konuyu içermektedir. Yanıtınız tamamen gizlidir ve kaydedilmez.</div>""", unsafe_allow_html=True)

    st.markdown(f"<div style='font-size:28px; margin-bottom:4px;'>{q['icon']}</div>", unsafe_allow_html=True)
    value = render_question_input(key, q)
    st.session_state.answers[key] = value

    if key == "Have_you_ever_had_suicidal_thoughts_Enc" and value == 1:
        st.markdown("---")
        st.markdown("""
        <div class="crisis-box" style="text-align:center;">
            <div style="font-size:36px; margin-bottom:8px;">💛</div>
            <div style="font-size:17px; font-weight:700; color:white; margin-bottom:8px;">Yalnız Değilsiniz</div>
            <div style="font-size:13px; color:#D1B3FF; line-height:1.8; margin-bottom:16px;">Bu düşünceler birçok insanın yaşadığı bir deneyimdir. Destek almak cesaretli bir adımdır.</div>
            <div style="font-size:22px; font-weight:700; color:#E9D5FF;">ALO 183</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    col_back, col_spacer, col_next = st.columns([1, 2, 1])

    with col_back:
        if step > 0:
            if st.button("← Geri", use_container_width=True):
                st.session_state.step -= 1
                st.rerun()
        else:
            if st.button("← Geri", use_container_width=True):
                st.session_state.phase = "segment"
                st.rerun()

    with col_next:
        btn_label = "Sonuçları Gör" if step == total - 1 else "Devam →"
        if st.button(btn_label, use_container_width=True, type="primary"):
            if step < total - 1:
                st.session_state.step += 1
                st.rerun()
            else:
                res = predict(segment, st.session_state.answers)
                st.session_state.result = res
                st.session_state.phase = "result"
                st.rerun()


# ═════════════════════════════════════════════════════════════════════
# PHASE 4: RESULT
# ═════════════════════════════════════════════════════════════════════
def page_result():
    res = st.session_state.result
    if res is None:
        st.session_state.phase = "consent"
        st.rerun()
        return

    band_info = BANDS[res["band"]]

    if not res["is_real_model"]:
        st.info("ℹ️ Demo modu aktif.", icon="⚡")

    st.markdown(f"""
    <div class="{band_info['css_class']}">
        <div style="font-size:48px; margin-bottom:8px;">{band_info['icon']}</div>
        <h2 style="font-size:24px; font-weight:700; color:{band_info['color']}; margin-bottom:8px;">{band_info['title']}</h2>
        <p style="font-size:14px; color:#E0E0E0; line-height:1.7; max-width:440px; margin:0 auto;">{band_info['message']}</p>
    </div>
    """, unsafe_allow_html=True)

    render_gauge(res["prob"], res["thr_mid"], res["thr_high"])

    st.markdown(f"""<div class="card">
        <div style="font-size:14px; font-weight:600; color:white; margin-bottom:14px;">💡 Öneriler</div>
        {''.join(f'<div class="suggestion-item"><span style="color:{band_info["color"]}; font-weight:600; margin-right:8px;">•</span>{s}</div>' for s in band_info["suggestions"])}
    </div>""", unsafe_allow_html=True)

    render_crisis_resources()

    st.markdown("""
    <div class="disclaimer-box">
        <strong>Yasal Uyarı:</strong> Bu araç tıbbi tanı koymaz. Kesin değerlendirme için bir ruh sağlığı uzmanına başvurunuz.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("↩ Yeniden Başla", use_container_width=True):
            reset()
            st.rerun()


def main():
    phase = st.session_state.phase
    if phase == "consent":
        page_consent()
    elif phase == "segment":
        page_segment()
    elif phase == "questions":
        page_questions()
    elif phase == "result":
        page_result()

if __name__ == "__main__":
    main()