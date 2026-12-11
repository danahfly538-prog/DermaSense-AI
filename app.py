import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="DermaSense AI | Smart Skincare",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "user_name" not in st.session_state:
    st.session_state.user_name = None
if "water_cups" not in st.session_state:
    st.session_state.water_cups = 0
if "history" not in st.session_state:
    st.session_state.history = []
if "cart" not in st.session_state:
    st.session_state.cart = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        {"role": "assistant", "text": "Welcome to DermaSense Smart Clinic 🌸 Ask me anything about skincare ingredients or routines!"}
    ]

# تنسيق CSS فاخر مع تكبير واضح ومريح لجميع الخطوط
st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Tajawal', sans-serif !important;
        font-size: 18px !important;
    }
    p, li, label, .stMarkdown, .stRadio label, .stSelectbox label {
        font-size: 1.08rem !important;
    }
    .stApp {
        background-color: #FAF7F8;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #EFE4E8;
    }
    .luxury-header {
        background: linear-gradient(135deg, #6D1D3A 0%, #9E335A 60%, #C2597E 100%);
        padding: 2.5rem 2rem;
        border-radius: 24px;
        color: #FFFFFF;
        text-align: center;
        box-shadow: 0 14px 35px rgba(109, 29, 58, 0.16);
        margin-bottom: 1.8rem;
    }
    .luxury-header h1 {
        margin: 0;
        font-size: 2.6rem !important;
        font-weight: 800;
    }
    .luxury-header p {
        margin: 0.7rem auto 0;
        font-size: 1.18rem !important;
        color: #FCEEF3;
        max-width: 750px;
        line-height: 1.6;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #EFE2E7;
        border-radius: 18px;
        padding: 1.5rem 1rem;
        text-align: center;
        box-shadow: 0 6px 20px rgba(109, 29, 58, 0.03);
    }
    .metric-value {
        font-size: 2.2rem !important;
        font-weight: 800;
        color: #8E244D;
    }
    .metric-title {
        font-size: 1.05rem !important;
        color: #6B5B62;
        margin-top: 0.4rem;
        font-weight: 700;
    }
    .clean-card {
        background: #FFFFFF;
        border: 1px solid #EFE2E7;
        border-radius: 20px;
        padding: 1.7rem;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.025);
        margin-bottom: 1.2rem;
    }
    .diagnosis-banner {
        background: linear-gradient(135deg, #FDF2F6 0%, #F9E6EE 100%);
        border-left: 6px solid #8E244D;
        border-radius: 16px;
        padding: 1.5rem 1.7rem;
        margin-bottom: 1.3rem;
    }
    .diagnosis-title {
        color: #6D1D3A;
        font-size: 1.6rem !important;
        font-weight: 800;
        margin: 0;
    }
    .diagnosis-meta {
        color: #8E244D;
        font-size: 1.1rem !important;
        margin-top: 0.4rem;
        font-weight: 600;
    }
    .product-card {
        background: #FFFFFF;
        border: 1px solid #EFE2E7;
        border-radius: 18px;
        padding: 1.4rem;
        margin-bottom: 0.8rem;
        min-height: 195px;
    }
    .product-badge {
        display: inline-block;
        background: #FDF2F6;
        color: #8E244D;
        padding: 0.25rem 0.8rem;
        border-radius: 20px;
        font-size: 0.9rem !important;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .product-name {
        font-size: 1.18rem !important;
        font-weight: 700;
        color: #2D1E24;
        margin-bottom: 0.4rem;
    }
    .product-desc {
        font-size: 0.98rem !important;
        color: #6E5D64;
        margin-bottom: 0.8rem;
    }
    .product-price {
        font-size: 1.25rem !important;
        font-weight: 800;
        color: #8E244D;
    }
    .stButton > button {
        background: linear-gradient(90deg, #8E244D 0%, #6D1D3A 100%);
        color: #FFFFFF !important;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.4rem;
        font-weight: 700;
        font-size: 1.08rem !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_ai():
    saved = joblib.load("dermasense_best_model.pkl")
    extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
    return saved["model"], saved["classes"], extractor

model, classes, extractor = load_ai()

CONDITIONS_DATA = {
    "acne": {
        "en": "Acne Breakouts",
        "ar": "حب الشباب",
        "ingredients": "Salicylic Acid 2% • Niacinamide • Zinc PCA",
        "solution_en": "Use a gentle Salicylic Acid (2%) cleanser twice daily, pair with an oil-free non-comedogenic moisturizer, and apply Niacinamide spot treatment.",
        "solution_ar": "استخدمي غسول حمض الساليسيليك اللطيف مرتين يومياً مع مرطب خالٍ من الزيوت وعلاج موضعي بالنياسيناميد.",
        "weekly": {
            "Saturday": "Gentle Cleanser + Niacinamide + Oil-Free Moisturizer",
            "Sunday": "BHA Exfoliant (Night) + Soothing Cream",
            "Monday": "Gentle Cleanser + Zinc Serum + SPF 50+",
            "Tuesday": "Purifying Clay Mask + Light Hydration",
            "Wednesday": "BHA Exfoliant (Night) + Gel Moisturizer",
            "Thursday": "Barrier Recovery (Ceramide Cream)",
            "Friday": "Gentle Cleanse + Niacinamide + SPF 50+"
        },
        "diet_en": "Increase Omega-3 and Zinc intake (salmon, walnuts, chia seeds, leafy greens) and reduce high-glycemic sugars.",
        "diet_ar": "أكثري من أوميغا 3 والزنك (السلمون، الجوز، الخضار الورقية) وقللي السكريات."
    },
    "blackheades": {
        "en": "Blackheads (Open Comedones)",
        "ar": "الرؤوس السوداء",
        "ingredients": "BHA (Salicylic Acid) • Kaolin Clay • Niacinamide",
        "solution_en": "Adopt double cleansing at night to dissolve oxidized sebum, use a 2% BHA exfoliant twice weekly, and apply Kaolin clay masks.",
        "solution_ar": "اعتمدي التنظيف المزدوج مساءً مع مقشر BHA مرتين أسبوعياً وماسك الطين على الأنف والذقن.",
        "weekly": {
            "Saturday": "Double Cleanse + Niacinamide Serum",
            "Sunday": "2% BHA Liquid Exfoliant (Night) + Light Moisturizer",
            "Monday": "Foaming Cleanser + Gel Sunscreen SPF 50+",
            "Tuesday": "Kaolin Clay Mask (T-Zone) + Hydration",
            "Wednesday": "Hyaluronic Acid Hydration Routine",
            "Thursday": "2% BHA Exfoliant (Night) + Moisturizer",
            "Friday": "Gentle Cleanse + SPF 50+ Protection"
        },
        "diet_en": "Drink 8 glasses of water daily and consume green tea and antioxidant-rich berries.",
        "diet_ar": "اشربي 8 أكواب ماء يومياً وتناولي الشاي الأخضر والتوت لتقليل أكسدة دهون البشرة."
    },
    "blackheads": {
        "en": "Blackheads (Open Comedones)",
        "ar": "الرؤوس السوداء",
        "ingredients": "BHA (Salicylic Acid) • Kaolin Clay • Niacinamide",
        "solution_en": "Adopt double cleansing at night to dissolve oxidized sebum, use a 2% BHA exfoliant twice weekly, and apply Kaolin clay masks.",
        "solution_ar": "اعتمدي التنظيف المزدوج مساءً مع مقشر BHA مرتين أسبوعياً وماسك الطين على الأنف والذقن.",
        "weekly": {
            "Saturday": "Double Cleanse + Niacinamide Serum",
            "Sunday": "2% BHA Liquid Exfoliant (Night) + Light Moisturizer",
            "Monday": "Foaming Cleanser + Gel Sunscreen SPF 50+",
            "Tuesday": "Kaolin Clay Mask (T-Zone) + Hydration",
            "Wednesday": "Hyaluronic Acid Hydration Routine",
            "Thursday": "2% BHA Exfoliant (Night) + Moisturizer",
            "Friday": "Gentle Cleanse + SPF 50+ Protection"
        },
        "diet_en": "Drink 8 glasses of water daily and consume green tea and antioxidant-rich berries.",
        "diet_ar": "اشربي 8 أكواب ماء يومياً وتناولي الشاي الأخضر والتوت لتقليل أكسدة دهون البشرة."
    },
    "dark spots": {
        "en": "Dark Spots & Hyperpigmentation",
        "ar": "التصبغات والبقع الداكنة",
        "ingredients": "Vitamin C • Alpha Arbutin • Azelaic Acid • SPF 50+",
        "solution_en": "Apply Vitamin C serum every morning with broad-spectrum SPF 50+, and use Alpha Arbutin or Azelaic Acid at night.",
        "solution_ar": "طبّقي سيروم فيتامين C صباحاً مع واقي شمس SPF 50+، وألفا أربوتين أو حمض الأزيليك مساءً.",
        "weekly": {
            "Saturday": "Vitamin C (AM) + Alpha Arbutin (PM)",
            "Sunday": "Gentle AHA Exfoliant (Night) + Ceramides",
            "Monday": "Vitamin C + Moisturizer + SPF 50+",
            "Tuesday": "Azelaic Acid Treatment + Hydration",
            "Wednesday": "Deep Hyaluronic Acid Moisture",
            "Thursday": "Gentle AHA Exfoliant (Night) + Cream",
            "Friday": "Vitamin C (AM) + Brightening Sheet Mask"
        },
        "diet_en": "Focus on Vitamin C and E rich foods (kiwi, oranges, strawberries, almonds, avocado).",
        "diet_ar": "ركّزي على الأطعمة الغنية بفيتامين C و E (الكيوي، البرتقال، اللوز، الأفوكادو)."
    },
    "pores": {
        "en": "Enlarged Pores",
        "ar": "المسام الواسعة",
        "ingredients": "Niacinamide 10% • PHA • Hyaluronic Acid",
        "solution_en": "Use 10% Niacinamide serum daily to regulate sebum production and refine pore appearance.",
        "solution_ar": "استخدمي سيروم النياسيناميد 10% يومياً لتنظيم الدهون وشد مظهر المسام مع ترطيب خفيف.",
        "weekly": {
            "Saturday": "Gentle Cleanser + 10% Niacinamide",
"Sunday": "Mild PHA Exfoliating Toner + Gel Cream",
"Monday": "Niacinamide (AM/PM) + Matte SPF 50+",
"Tuesday": "Purifying Clay Mask + Hydration",
"Wednesday": "Hyaluronic Acid Plumping Routine",
"Thursday": "Mild PHA Toner (Night) + Moisturizer",
"Friday": "Hydration & Sun Protection"
},
"diet_en": "Limit fried foods and refined sugars; include cucumbers, tomatoes, and lean proteins.",
"diet_ar": "قللي المقليات والسكريات، وأكثري من الخيار والطماطم والبروتينات الخفيفة."
},
"wrinkles": {
"en": "Fine Lines & Wrinkles",
"ar": "الخطوط الدقيقة والتجاعيد",
"ingredients": "Retinol • Hyaluronic Acid • Peptides • Ceramides",
"solution_en": "Layer Hyaluronic Acid and Peptides in the morning, and introduce Retinol gradually at night with daily SPF 50+.",
"solution_ar": "استخدمي الهيالورونيك أسيد والببتيدات صباحاً، وأدخلي الريتينول تدريجياً ليلاً مع واقي الشمس.",
"weekly": {
"Saturday": "Hyaluronic Acid + Peptide Cream",
"Sunday": "Low-Strength Retinol (Night) + Rich Cream",
"Monday": "Ceramide Barrier Care + SPF 50+",
"Tuesday": "Vitamin C (AM) + Peptides (PM)",
"Wednesday": "Retinol (Night) + Barrier Repair Cream",
"Thursday": "Intensive Hydrating Mask",
"Friday": "Hyaluronic Acid + SPF 50+"
},
"diet_en": "Consume collagen-boosting and antioxidant foods (blueberries, nuts, fatty fish, olive oil).",
"diet_ar": "تناولي مصادر الكولاجين ومضادات الأكسدة (التوت، المكسرات، الأسماك، زيت الزيتون)."
}
}
PRODUCTS = [
{"name": "Salicylic Acid Gentle Cleanser", "cat": "Cleanser", "price": 65, "desc": "Deeply unclogs pores and controls shine without stripping moisture."},
{"name": "Niacinamide 10% + Zinc Serum", "cat": "Serum", "price": 75, "desc": "Refines enlarged pores and balances daily sebum production."},
{"name": "Pure Vitamin C 15% Radiance Serum", "cat": "Serum", "price": 95, "desc": "Brightens dark spots and boosts antioxidant protection."},
{"name": "Ceramide & Hyaluronic Moisturizer", "cat": "Moisturizer", "price": 80, "desc": "Restores skin barrier with lightweight, non-comedogenic hydration."},
{"name": "Invisible Gel Sunscreen SPF 50+", "cat": "Sunscreen", "price": 85, "desc": "Broad-spectrum UV protection with zero white cast."},
{"name": "Nightly Retinol Renewal Cream", "cat": "Treatment", "price": 110, "desc": "Smooths fine lines and stimulates natural collagen synthesis."}
] 
# ==========================================
# واجهة تسجيل الدخول / إنشاء حساب / دخول كزائر
# ==========================================
if st.session_state.user_name is None:
    st.markdown("""
    <div class="luxury-header">
        <h1>🌸 DermaSense AI</h1>
        <p>Smart Dermatology Diagnostics & Personalized Skincare Platform</p>
    </div>
    """, unsafe_allow_html=True)

    _, mid_col, _ = st.columns([1, 1.6, 1])
    with mid_col:
        st.markdown('<div class="clean-card">', unsafe_allow_html=True)
        auth_tab1, auth_tab2 = st.tabs(["🔐 Sign In / تسجيل الدخول", "✨ Create Account / حساب جديد"])

        with auth_tab1:
            email_in = st.text_input("Email / البريد الإلكتروني:", placeholder="student@university.edu.sa")
            pass_in = st.text_input("Password / كلمة المرور:", type="password")
            if st.button("Sign In / دخول", use_container_width=True):
                name_display = email_in.split("@")[0].title() if "@" in email_in else "Member"
                st.session_state.user_name = name_display
                st.rerun()

        with auth_tab2:
            full_name = st.text_input("Full Name / الاسم الكامل:", placeholder="Sarah Al-Otaibi")
            new_email = st.text_input("Email Address / البريد الإلكتروني:", key="reg_email")
            new_pass = st.text_input("Create Password / كلمة المرور:", type="password", key="reg_pass")
            if st.button("Register & Enter / إنشاء حساب", use_container_width=True):
                st.session_state.user_name = full_name if full_name.strip() else "New Member"
                st.rerun()

        st.divider()
        if st.button("👤 Continue as Guest / الدخول كزائر", use_container_width=True):
            st.session_state.user_name = "Guest"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# ==========================================
# الشريط الجانبي بعد تسجيل الدخول
# ==========================================
with st.sidebar:
    st.markdown("## 🌸 DermaSense AI")
    st.markdown(f"👤 **Welcome, {st.session_state.user_name}**")
    lang = st.radio("Language / اللغة:", ["English", "العربية"], horizontal=True)
    is_en = (lang == "English")
    st.divider()

    nav_options = [
        "🏠 Home",
        "📸 AI Skin Analysis",
        "💧 Hydration Tracker",
        "👨‍⚕️ Smart Derm Clinic",
        "🛍️ Skincare Store",
        "📜 Scan History",
        "ℹ️ About Project"
    ] if is_en else [
        "🏠 الصفحة الرئيسية",
        "📸 فحص الوجه الذكي",
        "💧 متابعة شرب الماء",
        "👨‍⚕️ عيادة الأطباء الذكية",
        "🛍️ متجر العناية",
        "📜 سجل الفحوصات",
        "ℹ️ عن المشروع"
    ]
    page_idx = st.radio("Navigation:", range(len(nav_options)), format_func=lambda i: nav_options[i], label_visibility="collapsed")
    st.divider()
    st.markdown(f"💧 **{'Hydration' if is_en else 'الماء اليوم'}:** `{st.session_state.water_cups} / 8`")
    st.markdown(f"🛒 **{'Cart' if is_en else 'السلة'}:** `{len(st.session_state.cart)}`")
    st.markdown("🎯 **Model:** `SVM (93.17% Acc)`")
    st.divider()
    if st.button("🚪 Logout / تسجيل الخروج", use_container_width=True):
        st.session_state.user_name = None
        st.rerun()

# ==========================================
# الصفحات الرئيسية
# ==========================================
if page_idx == 0:
    st.markdown(f"""
    <div class="luxury-header">
        <h1>{"Welcome to DermaSense AI, " + st.session_state.user_name + " 🌸" if is_en else "مرحباً بكِ في DermaSense AI 🌸"}</h1>
        <p>{"Analyze your skin condition via AI image diagnostics, receive a tailored weekly & nutritional regimen, and consult our 10 dermatology specialists." if is_en else "حلّلي بشرتكِ بالذكاء الاصطناعي، واحصلي على جدول عناية أسبوعي وغذائي مخصص، وتواصلي مع نخبة الأطباء."}</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{st.session_state.water_cups} / 8</div><div class="metric-title">{"💧 Daily Water Cups" if is_en else "💧 أكواب الماء اليوم"}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(st.session_state.history)}</div><div class="metric-title">{"📸 Completed Scans" if is_en else "📸 الفحوصات المنجزة"}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(st.session_state.cart)}</div><div class="metric-title">{"🛍️ Cart Products" if is_en else "🛍️ منتجات في السلة"}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">93.17%</div><div class="metric-title">{"🎯 SVM Model Accuracy" if is_en else "🎯 دقة نموذج SVM"}</div></div>', unsafe_allow_html=True)

elif page_idx == 1:
    st.markdown(f"""
    <div class="luxury-header">
        <h1>{"📸 AI Skin Condition Analysis" if is_en else "📸 فحص البشرة بالذكاء الاصطناعي"}</h1>
        <p>{"Select your skin profile and upload a close-up image for instant SVM-powered diagnostics" if is_en else "حددي خصائص بشرتكِ وارفعي صورة واضحة للحصول على تحليل دقيق"}</p>
    </div>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1.35], gap="large")
    with col_left:
        st.markdown('<div class="clean-card">', unsafe_allow_html=True)
        st.subheader("1️⃣ Skin Profile & Image" if is_en else "1️⃣ بيانات البشرة والصورة")
        skin_type = st.selectbox("Basic Skin Type:" if is_en else "نوع البشرة الأساسي:", ["Oily Skin", "Dry Skin", "Normal Skin", "Combination Skin"])
        sensitivity = st.radio("Skin Sensitivity:" if is_en else "حساسية البشرة:", ["Non-Sensitive", "Sensitive"] if is_en else ["غير حساسة", "حساسة"], horizontal=True)
        method = st.radio("Input Method:" if is_en else "مصدر الصورة:", ["Upload Image", "Use Camera"] if is_en else ["رفع صورة", "فتح الكاميرا"], horizontal=True)

        img_file = st.file_uploader("Upload a close-up skin photo:" if is_en else "اختاري صورة مقربة للبشرة:", type=["jpg", "jpeg", "png", "webp"]) if method in ["Upload Image", "رفع صورة"] else st.camera_input("Capture Photo" if is_en else "التقطي صورة")

        if img_file is not None:
            image = Image.open(img_file).convert("RGB")
            st.image(image, caption="Uploaded Skin Area" if is_en else "معاينة الصورة المرفوعة", use_container_width=True)
            analyze_btn = st.button("✨ Start AI Analysis" if is_en else "✨ ابدئي التحليل الآن", use_container_width=True)
        else:
            analyze_btn = False
        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        if img_file is not None and analyze_btn:
            with st.spinner("Extracting MobileNetV2 features & running SVM classifier..." if is_en else "جاري تحليل نسيج البشرة..."):
                img_arr = np.array(image)
                img_res = cv2.resize(img_arr, (224, 224))
                inp = preprocess_input(np.expand_dims(img_res.astype(np.float32), axis=0))
                feats = extractor.predict(inp, verbose=0)

                pred_idx = model.predict(feats)[0]
                probs = model.predict_proba(feats)[0] * 100
                label = classes[pred_idx].lower()
                conf = probs[pred_idx]

                info = CONDITIONS_DATA.get(label, CONDITIONS_DATA["acne"])
                cond_title = info["en"] if is_en else info["ar"]
                st.session_state.history.append({"Skin Type": skin_type, "Detected Condition": cond_title, "Confidence": f"{conf:.1f}%"})

                st.markdown(f"""
                <div class="diagnosis-banner">
                    <div class="diagnosis-title">🎯 {"Detected Condition" if is_en else "الحالة المكتشفة"}: {cond_title}</div>
                    <div class="diagnosis-meta">{"AI Confidence" if is_en else "نسبة الثقة"}: {conf:.1f}% • {skin_type} ({sensitivity})</div>
                </div>
                """, unsafe_allow_html=True)

                t1, t2, t3, t4 = st.tabs(["🧴 Treatment Regimen", "📅 Weekly Schedule", "🥗 Nutrition Plan", "📊 Confidence Chart"] if is_en else ["🧴 الروتين العلاجي", "📅 الجدول الأسبوعي", "🥗 الروتين الغذائي", "📊 الرسم البياني"])

                with t1:
                    st.markdown('<div class="clean-card">', unsafe_allow_html=True)
                    st.markdown(f"**{'Recommended Active Ingredients' if is_en else 'المكونات الفعّالة'}:** `{info['ingredients']}`")
                    st.write(info["solution_en"] if is_en else info["solution_ar"])
                    if sensitivity in ["Sensitive", "حساسة"]:
                        st.warning("⚠️ Sensitive Skin Note: Introduce active ingredients gradually." if is_en else "⚠️ تنبيه للبشرة الحساسة: أدخلي المنتجات تدريجياً.")
                    st.markdown('</div>', unsafe_allow_html=True)

                with t2:
                    st.markdown('<div class="clean-card">', unsafe_allow_html=True)
                    df_week = pd.DataFrame(list(info["weekly"].items()), columns=["Day", "Skincare Steps"] if is_en else ["اليوم", "خطوات العناية"])
                    st.dataframe(df_week, use_container_width=True, hide_index=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                with t3:
                    st.markdown('<div class="clean-card">', unsafe_allow_html=True)
                    st.success(info["diet_en"] if is_en else info["diet_ar"])
                    st.markdown('</div>', unsafe_allow_html=True)

                with t4:
                    st.markdown('<div class="clean-card">', unsafe_allow_html=True)
                    chart_df = pd.DataFrame({"Condition": [c.title() for c in classes], "Probability (%)": probs}).set_index("Condition")
                    st.bar_chart(chart_df, color="#8E244D")
                    st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("✨ Ready for Skin Diagnostics — Select your skin type, upload a close-up photo on the left panel, and click Start AI Analysis." if is_en else "✨ في انتظار صورتكِ — حددي نوع بشرتكِ وارفعي صورة مقربة ثم اضغطي ابدئي التحليل.")

elif page_idx == 2:
    st.subheader("💧 Daily Hydration Tracker" if is_en else "💧 متابعة شرب الماء اليومي")
    st.write(f"🥤 **{'Today Progress' if is_en else 'إنجازكِ اليوم'}:** {st.session_state.water_cups} / 8 {'Cups' if is_en else 'أكواب'}")
    st.progress(min(st.session_state.water_cups / 8.0, 1.0))
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("💧 Drink 1 Cup (+1)" if is_en else "💧 شربت كوب (+1)", use_container_width=True):
            st.session_state.water_cups += 1
            st.rerun()
    with b2:
        if st.button("➖ Remove 1 Cup (-1)" if is_en else "➖ إنقاص كوب (-1)", use_container_width=True) and st.session_state.water_cups > 0:
            st.session_state.water_cups -= 1
            st.rerun()
    with b3:
        if st.button("🔄 Reset Counter" if is_en else "🔄 تصفير العداد", use_container_width=True):
            st.session_state.water_cups = 0
            st.rerun()

elif page_idx == 3:
    st.subheader("👨‍⚕️ Start a Doctor Consultation" if is_en else "👨‍⚕️ ابدئي محادثة طبيب")

    if "selected_doctor" not in st.session_state:
        st.session_state.selected_doctor = None

    doctors_list = [
        {"name_en": "Dr. Sarah Al-Mansoor", "name_ar": "د. سارة المنصور", "spec_en": "Consultant Dermatologist", "spec_ar": "استشارية جلدية", "rating": "4.9", "icon": "👩‍⚕️"},
        {"name_en": "Dr. Noura Al-Qahtani", "name_ar": "د. نورة القحطاني", "spec_en": "Acne & Skin Specialist", "spec_ar": "طبيبة جلدية", "rating": "4.9", "icon": "👩‍⚕️"},
        {"name_en": "Dr. Reem Al-Otaibi", "name_ar": "د. ريم العتيبي", "spec_en": "Cosmetic Dermatology", "spec_ar": "استشارية جلدية", "rating": "4.8", "icon": "👩‍⚕️"},
        {"name_en": "Dr. Lama Al-Harbi", "name_ar": "د. لمى الحربي", "spec_en": "Pigmentation Specialist", "spec_ar": "طبيبة جلدية", "rating": "4.8", "icon": "👩‍⚕️"},
        {"name_en": "Dr. Maha Al-Shehri", "name_ar": "د. مها الشهري", "spec_en": "Sensitive Skin Expert", "spec_ar": "طبيبة جلدية", "rating": "4.7", "icon": "👩‍⚕️"},
        {"name_en": "Dr. Huda Al-Zahrani", "name_ar": "د. هدى الزهراني", "spec_en": "Anti-Aging & Skincare", "spec_ar": "طبيبة جلدية", "rating": "4.8", "icon": "👩‍⚕️"},
        {"name_en": "Dr. Ahmed Al-Ghamdi", "name_ar": "د. أحمد الغامدي", "spec_en": "Senior Dermatologist", "spec_ar": "طبيب جلدية", "rating": "4.8", "icon": "👨‍⚕️"},
        {"name_en": "Dr. Mohammed Al-Dossary", "name_ar": "د. محمد الدوسري", "spec_en": "Clinical Skin Specialist", "spec_ar": "طبيب جلدية", "rating": "4.7", "icon": "👨‍⚕️"},
        {"name_en": "Dr. Khalid Al-Mutairi", "name_ar": "د. خالد المطيري", "spec_en": "Aesthetic Dermatology", "spec_ar": "طبيب جلدية", "rating": "4.6", "icon": "👨‍⚕️"},
        {"name_en": "Dr. Fahad Al-Subaie", "name_ar": "د. فهد السبيعي", "spec_en": "Dermatology Specialist", "spec_ar": "طبيب جلدية", "rating": "4.7", "icon": "👨‍⚕️"}
    ]

    # إذا لم يتم اختيار طبيب بعد، نعرض البطاقات العشر الأنيقة
    if st.session_state.selected_doctor is None:
        for idx, doc in enumerate(doctors_list):
            d_name = doc["name_en"] if is_en else doc["name_ar"]
            d_spec = doc["spec_en"] if is_en else doc["spec_ar"]
            c_info, c_btn = st.columns([3.5, 1])
            with c_info:
                st.markdown(f"""
                <div class="clean-card" style="padding: 1rem 1.4rem; margin-bottom: 0.6rem; display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <div style="font-size: 1.15rem; font-weight: 800; color: #2D1E24;">{doc['icon']} {d_name}</div>
                        <div style="font-size: 0.95rem; color: #6E5D64;">{d_spec} • ⭐ {doc['rating']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with c_btn:
                st.write("")
                if st.button("💬 Chat" if is_en else "💬 محادثة", key=f"doc_btn_{idx}", use_container_width=True):
                    st.session_state.selected_doctor = doc
                    st.rerun()

    # عند الضغط على زر محادثة لأي طبيب، تفتح شاشة المحادثة والرد الآلي بنفس اللغة المختارة
    else:
        doc = st.session_state.selected_doctor
        d_name = doc["name_en"] if is_en else doc["name_ar"]
        if st.button("⬅️ Back to Doctors List" if is_en else "⬅️ العودة لقائمة الأطباء"):
            st.session_state.selected_doctor = None
            st.rerun()

        st.warning(
            f"⚠️ **{d_name}** is currently offline. You have been automatically connected to **DermaSense Smart AI Assistant**."
            if is_en else
            f"⚠️ **{d_name}** غير متوفر حالياً. تم تحويلكِ تلقائياً إلى **مساعد DermaSense الذكي**."
        )

        welcome_msg = "Welcome to DermaSense Smart Clinic 🌸 How can I help with your skin today?" if is_en else "أهلاً بكِ في عيادة DermaSense الذكية 🌸 كيف أقدر أساعدكِ في العناية ببشرتكِ اليوم؟"
        with st.chat_message("assistant"):
            st.write(welcome_msg)

        for msg in st.session_state.chat_messages[1:]:
            with st.chat_message(msg["role"]):
                st.write(msg["text"])

        prompt = st.chat_input("Type your question here..." if is_en else "اكتبي سؤالكِ هنا...")
        if prompt:
            st.session_state.chat_messages.append({"role": "user", "text": prompt})
            q = prompt.lower()

            if is_en:
                reply = "To maintain healthy skin: use a gentle cleanser, barrier-repair moisturizer, and daily SPF 50+ sunscreen. Try the AI Skin Analysis tab for a tailored weekly routine 🌸"
                if "acne" in q or "pimple" in q:
                    reply = "For Acne: Use a 2% Salicylic Acid cleanser twice daily, pair with an oil-free moisturizer, and avoid picking blemishes."
                elif "dark" in q or "spot" in q:
                    reply = "For Dark Spots: Apply Vitamin C serum in the morning with SPF 50+ sunscreen, and Alpha Arbutin at night."
                elif "pore" in q:
                    reply = "For Enlarged Pores: 10% Niacinamide daily and BHA exfoliation twice a week help refine pore appearance."
                elif "wrinkle" in q or "line" in q:
                    reply = "For Fine Lines: Combine Hyaluronic Acid in the morning with low-strength Retinol at night and daily SPF 50+."
            else:
                reply = "للحفاظ على صحة ونضارة بشرتكِ: التزمي بغسول لطيف، مرطب يدعم حاجز البشرة، وواقي شمس SPF 50+ صباحاً. يمكنكِ أيضاً استخدام قسم فحص الوجه للحصول على جدول أسبوعي مخصص 🌸"
                if "حبوب" in q or "حب الشباب" in q:
                    reply = "لعلاج حب الشباب: استخدمي غسول حمض الساليسيليك 2% مرتين يومياً مع مرطب خالٍ من الزيوت وتجنبي لمس الحبوب."
                elif "تصبغات" in q or "بقع" in q:
                    reply = "لتفتيح التصبغات: استخدمي سيروم فيتامين C صباحاً مع واقي شمس SPF 50+، وسيروم ألفا أربوتين مساءً."
                elif "مسام" in q:
                    reply = "لتقليل مظهر المسام الواسعة: سيروم النياسيناميد 10% يومياً مع مقشر BHA مرتين أسبوعياً يعطي نتائج ممتازة."
                elif "تجاعيد" in q or "خطوط" in q:
                    reply = "للخطوط الدقيقة: اجمعي بين الهيالورونيك أسيد صباحاً والريتينول تدريجياً مساءً مع الالتزام بواقي الشمس."

            st.session_state.chat_messages.append({"role": "assistant", "text": reply})
            st.rerun()

elif page_idx == 4:
    st.subheader("🛍️ DermaSense Curated Store" if is_en else "🛍️ متجر DermaSense للعناية")
    cols = st.columns(3, gap="medium")
    for idx, prod in enumerate(PRODUCTS):
        with cols[idx % 3]:
            st.info(f"**{prod['name']}** ({prod['cat']})\n\n{prod['desc']}\n\n**Price:** {prod['price']} SAR")
            if st.button("🛒 Add to Cart" if is_en else "🛒 أضيفي للسلة", key=f"add_{idx}", use_container_width=True):
                st.session_state.cart.append(prod)
                st.toast(f"Added {prod['name']} to cart 🌸")
                st.rerun()

    if st.session_state.cart:
        st.divider()
        total = sum(item["price"] for item in st.session_state.cart)
        st.success(f"🛒 **Cart ({len(st.session_state.cart)} items) — Total: {total} SAR**")
        if st.button("✅ Checkout Now" if is_en else "✅ تأكيد الطلب"):
            st.session_state.cart = []
            st.balloons()
            st.success("Order placed successfully! 🌸")

elif page_idx == 5:
    st.subheader("📜 Diagnostic Scan History" if is_en else "📜 سجل الفحوصات")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        if st.button("🗑️ Clear History" if is_en else "🗑️ مسح السجل"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No scans recorded yet. Go to **AI Skin Analysis** to perform your first scan." if is_en else "لا توجد فحوصات مسجلة حالياً.")

elif page_idx == 6:
    st.markdown(f"""
    <div class="luxury-header">
        <h1>{"ℹ️ About DermaSense AI" if is_en else "ℹ️ عن مشروع DermaSense AI"}</h1>
        <p>{"Empowering Smart, Personalized Skincare Through Artificial Intelligence" if is_en else "تمكين العناية الذكية والمخصصة بالبشرة باستخدام الذكاء الاصطناعي"}</p>
    </div>
    """, unsafe_allow_html=True)

    if is_en:
        st.markdown("""
        <div class="clean-card" style="line-height: 1.8;">
            <h3 style="color:#6D1D3A;">🌸 Project Idea & Vision</h3>
            <p><b>DermaSense AI</b> is an intelligent skincare assistant designed to bridge the gap between everyday skin concerns and accurate, personalized skincare routines. Many people struggle to identify their exact skin issues or choose suitable active ingredients, which can lead to irritation or ineffective care.</p>
            <p>By simply uploading a close-up photo and selecting their basic skin type and sensitivity level, users receive an instant AI-powered assessment along with a <b>customized treatment regimen, a 7-day weekly skincare schedule, a supportive nutrition plan, hydration tracking, and access to dermatology consultations</b>.</p>
        </div>

        <div class="clean-card" style="line-height: 1.8;">
            <h3 style="color:#6D1D3A;">🎯 Key Objectives</h3>
            <ul>
                <li><b>Early & Accessible Assessment:</b> Provide rapid, image-based detection of 5 common skin conditions (<i>Acne, Blackheads, Dark Spots, Enlarged Pores, and Wrinkles</i>).</li>
                <li><b>Personalized Care Plans:</b> Combine visual AI diagnosis with user skin type (<i>Oily, Dry, Normal, Combination</i>) for safe, tailored routines.</li>
                <li><b>Holistic Wellness Support:</b> Integrate daily water intake tracking, nutritional guidance, and smart dermatology assistance in one unified platform.</li>
            </ul>
        </div>

        <div class="clean-card" style="line-height: 1.8;">
            <h3 style="color:#6D1D3A;">🔬 Technical Architecture (CSC 418)</h3>
            <ul>
                <li><b>Dataset:</b> Skin Issues Balanced Dataset (3,000 close-up dermatological images across 5 classes).</li>
                <li><b>Feature Extraction:</b> Pre-trained <code>MobileNetV2</code> extracting visual texture and pore representations.</li>
                <li><b>Machine Learning Models:</b> Evaluated core course algorithms — <b>Support Vector Machine (SVM)</b> achieved <b>93.17%</b> test accuracy, outperforming <b>Decision Tree</b> (<b>74.33%</b>).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="clean-card" style="line-height: 1.8; direction: rtl; text-align: right;">
            <h3 style="color:#6D1D3A;">🌸 فكرة المشروع ورؤيته</h3>
            <p><b>DermaSense AI</b> هو نظام ذكي للعناية بالبشرة صُمّم لمساعدة المستخدمين على فهم مشاكل بشرتهم واختيار الروتين المناسب لها بدقة وأمان. يعاني الكثيرون من صعوبة تحديد مشكلة البشرة بدقة أو اختيار المنتجات والمكونات الفعّالة المناسبة لنوع بشرتهم، مما قد يسبب تهيج البشرة أو نتائج غير مرضية.</p>
            <p>من خلال رفع صورة مقربة للبشرة وتحديد نوعها الأساسي ودرجة حساسيتها، يقدم التطبيق تشخيصاً أولياً مدعوماً بالذكاء الاصطناعي مع <b>روتين علاجي مخصص، جدول عناية أسبوعي متكامل، نظام غذائي داعم لصحة البشرة، متابعة شرب الماء اليومي، وعيادة استشارات ذكية</b>.</p>
        </div>

        <div class="clean-card" style="line-height: 1.8; direction: rtl; text-align: right;">
            <h3 style="color:#6D1D3A;">🎯 أهداف المشروع</h3>
            <ul>
                <li><b>تقييم ذكي وسريع:</b> الكشف المبدئي عن 5 حالات جلدية شائعة (<i>حب الشباب، الرؤوس السوداء، التصبغات، المسام الواسعة، والتجاعيد</i>).</li>
                <li><b>تخصيص الروتين اليومي:</b> دمج تحليل الصورة مع نوع البشرة (<i>دهنية، جافة، عادية، مختلطة</i>) لضمان توصيات آمنة وفعّالة.</li>
                <li><b>عناية شاملة ومتكاملة:</b> جمع الفحص الذكي، التغذية، شرب الماء، والاستشارات في منصة واحدة سهلة الاستخدام.</li>
            </ul>
        </div>

        <div class="clean-card" style="line-height: 1.8; direction: rtl; text-align: right;">
            <h3 style="color:#6D1D3A;">🔬 البنية التقنية للمشروع (CSC 418)</h3>
            <ul>
                <li><b>البيانات:</b> 3,000 صورة مقربة وموزونة لـ 5 مشاكل جلدية من منصة Kaggle.</li>
                <li><b>استخراج الميزات:</b> شبكة <code>MobileNetV2</code> لاستخلاص خصائص نسيج البشرة والمسام.</li>
                <li><b>نماذج تعلم الآلة:</b> تفوق نموذج <b>SVM</b> بدقة <b>93.17%</b> مقارنة بنموذج <b>Decision Tree</b> (<b>74.33%</b>).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)