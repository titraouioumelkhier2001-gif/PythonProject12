# This is a sample Python script.

# Press Maj+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/

import os
import sqlite3
import warnings
import json
from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ==============================
# ثوابت
# ==============================
DB_PATH    = "retail.db"
MODELS_DIR = "models"
LOGO_PATH  = "logo.png"
LOG_PATH   = "error_log.json"
os.makedirs(MODELS_DIR, exist_ok=True)

PLOT_CFG = dict(plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(t=50, b=20, l=20, r=20))

MONTH_AR = {
    1:"يناير",2:"فبراير",3:"مارس",4:"أبريل",
    5:"مايو",6:"يونيو",7:"يوليو",8:"أغسطس",
    9:"سبتمبر",10:"أكتوبر",11:"نوفمبر",12:"ديسمبر"
}

PRODUCTS = [
    ('حليب','ألبان',120),('خبز','مخبوزات',20),('سكر','مواد أساسية',90),
    ('أرز','مواد أساسية',250),('مكرونة','مواد أساسية',80),('زيت','مواد أساسية',650),
    ('بيض','ألبان',380),('جبن','ألبان',250),('لبن','ألبان',170),
    ('دجاج','لحوم',900),('لحم','لحوم',2800),('بطاطا','خضر',70),
    ('طماطم','خضر',80),('بصل','خضر',60),('تفاح','فواكه',400),
    ('موز','فواكه',400),('برتقال','فواكه',140),('تمر','فواكه',300),
    ('شاي','مشروبات',400),('قهوة','مشروبات',250),('عصير','مشروبات',190),
    ('مياه','مشروبات',50),('شوكولاتة','حلويات',250),('بسكويت','حلويات',130),
    ('عسل','مواد أساسية',370),('ملح','مواد أساسية',30),('فلفل','توابل',200),
    ('كمون','توابل',180),('صلصة','مواد أساسية',300),('تونة','معلبات',250),
]

CATEGORY_DEMAND = {
    'ألبان':30,'مخبوزات':40,'مواد أساسية':25,'لحوم':15,
    'خضر':35,'فواكه':20,'مشروبات':28,'حلويات':18,'توابل':10,'معلبات':12,
}

FEATURES = [
    "month","dayofweek","dayofyear","week",
    "is_weekend","is_ramadan",
    "lag_1","lag_7","lag_30",
    "rolling_7","rolling_14","rolling_30",
    "std_7","stock_lag1"
]

COLOR_MAP = {
    "🔴 خطر نفاذ":"#DC2626","🟠 تراكم":"#D97706",
    "🟡 تحذير":"#CA8A04","🟢 آمن":"#16A34A",
}


# ==============================
# اللغات
# ==============================
LANGS = {"العربية": "ar", "Français": "fr", "English": "en"}

PAGES = ["🏠 الرئيسية", "📊 التحليل الاستكشافي", "🔮 التنبؤ بالمبيعات",
         "🛒 قرار الشراء", "📋 التقرير الشهري",
         "🧠 أداء النماذج", "⚡ التعلم من الأخطاء", "➕ إدخال بيانات"]

PAGE_LABELS = {
    "🏠 الرئيسية":            {"ar": "🏠 الرئيسية",           "fr": "🏠 Accueil",                "en": "🏠 Home"},
    "📊 التحليل الاستكشافي":  {"ar": "📊 التحليل الاستكشافي", "fr": "📊 Analyse exploratoire",   "en": "📊 Exploratory analysis"},
    "🔮 التنبؤ بالمبيعات":    {"ar": "🔮 التنبؤ بالمبيعات",   "fr": "🔮 Prévision des ventes",   "en": "🔮 Sales forecasting"},
    "🛒 قرار الشراء":         {"ar": "🛒 قرار الشراء",        "fr": "🛒 Décision d'achat",       "en": "🛒 Purchase decision"},
    "📋 التقرير الشهري":      {"ar": "📋 التقرير الشهري",     "fr": "📋 Rapport mensuel",        "en": "📋 Monthly report"},
    "🧠 أداء النماذج":        {"ar": "🧠 أداء النماذج",       "fr": "🧠 Performance des modèles", "en": "🧠 Model performance"},
    "⚡ التعلم من الأخطاء":   {"ar": "⚡ التعلم من الأخطاء",  "fr": "⚡ Apprentissage des erreurs", "en": "⚡ Learning from errors"},
    "➕ إدخال بيانات":        {"ar": "➕ إدخال بيانات",       "fr": "➕ Saisie des données",     "en": "➕ Data entry"},
}

TR = {
    "⚙️ إعدادات":            {"fr": "⚙️ Paramètres",            "en": "⚙️ Settings"},
    "هامش الأمان":            {"fr": "Marge de sécurité",        "en": "Safety margin"},
    "حد التراكم":             {"fr": "Seuil de surstock",        "en": "Overstock threshold"},
    "وقت التوريد (أيام)":     {"fr": "Délai de livraison (jours)", "en": "Lead time (days)"},
    "🤖 النموذج الحالي":      {"fr": "🤖 Modèle actuel",         "en": "🤖 Current model"},
    "🔄 إعادة تدريب الآن":    {"fr": "🔄 Réentraîner maintenant", "en": "🔄 Retrain now"},
    "جارٍ إعادة التدريب...":  {"fr": "Réentraînement en cours...", "en": "Retraining..."},
    "✅ تم إعادة التدريب!":   {"fr": "✅ Réentraînement terminé !", "en": "✅ Retraining done!"},
    "⚠️ خطأ متراكم":          {"fr": "⚠️ Erreur cumulée",        "en": "⚠️ Accumulated error"},
    "يُنصح بإعادة التدريب":   {"fr": "Réentraînement conseillé", "en": "Retraining recommended"},
}


def tr(text):
    lang = LANGS.get(st.session_state.get("lang_name", "العربية"), "ar")
    if lang == "ar":
        return text
    return TR.get(text, {}).get(lang, text)


TR.update({
    "آخر تحديث":   {"fr": "Dernière mise à jour", "en": "Last update"},
    "منتج":        {"fr": "produits",             "en": "products"},
    "يوم":         {"fr": "jours",                "en": "days"},
    "النموذج":     {"fr": "Modèle",               "en": "Model"},
    "⚠️ النموذج يحتاج إعادة تدريب — متوسط الخطأ الأخير":
                   {"fr": "⚠️ Le modèle doit être réentraîné — erreur moyenne récente",
                    "en": "⚠️ The model needs retraining — recent average error"},
    "إجمالي المبيعات":   {"fr": "Ventes totales",        "en": "Total sales"},
    "وحدة 2024":         {"fr": "unités 2024",           "en": "units 2024"},
    "إجمالي الإيرادات":  {"fr": "Chiffre d'affaires",    "en": "Total revenue"},
    "د.ج 2024":          {"fr": "DA 2024",               "en": "DZD 2024"},
    "أيام نفاذ المخزون": {"fr": "Jours de rupture",      "en": "Stockout days"},
    "يوم × منتج":        {"fr": "jour × produit",        "en": "day × product"},
    "أيام تراكم المخزون": {"fr": "Jours de surstock",    "en": "Overstock days"},
    "📈 تطور المبيعات اليومية": {"fr": "📈 Évolution des ventes quotidiennes",
                                "en": "📈 Daily sales trend"},
    "🏆 أفضل 10 منتجات":        {"fr": "🏆 Top 10 produits", "en": "🏆 Top 10 products"},
    "📦 الإيرادات حسب الفئة":   {"fr": "📦 Revenus par catégorie",
                                "en": "📦 Revenue by category"},
    "🚨 تنبيهات المخزون":       {"fr": "🚨 Alertes de stock", "en": "🚨 Stock alerts"},
    "مخزون منخفض": {"fr": "stock faible", "en": "low stock"},
    "تراكم":       {"fr": "surstock",     "en": "overstock"},
    "وحدة":        {"fr": "unités",       "en": "units"},
    "✅ جميع المنتجات في حالة آمنة": {"fr": "✅ Tous les produits sont en situation sûre",
                                    "en": "✅ All products are in a safe state"},
    "التاريخ":     {"fr": "Date",         "en": "Date"},
    "المبيعات":    {"fr": "Ventes",       "en": "Sales"},
    "المنتج":      {"fr": "Produit",      "en": "Product"},
})

TR.update({
    # المنتجات
    "حليب": {"fr": "Lait", "en": "Milk"},
    "خبز": {"fr": "Pain", "en": "Bread"},
    "سكر": {"fr": "Sucre", "en": "Sugar"},
    "أرز": {"fr": "Riz", "en": "Rice"},
    "مكرونة": {"fr": "Pâtes", "en": "Pasta"},
    "زيت": {"fr": "Huile", "en": "Oil"},
    "بيض": {"fr": "Œufs", "en": "Eggs"},
    "جبن": {"fr": "Fromage", "en": "Cheese"},
    "لبن": {"fr": "Lben", "en": "Buttermilk"},
    "دجاج": {"fr": "Poulet", "en": "Chicken"},
    "لحم": {"fr": "Viande", "en": "Meat"},
    "بطاطا": {"fr": "Pommes de terre", "en": "Potatoes"},
    "طماطم": {"fr": "Tomates", "en": "Tomatoes"},
    "بصل": {"fr": "Oignons", "en": "Onions"},
    "تفاح": {"fr": "Pommes", "en": "Apples"},
    "موز": {"fr": "Bananes", "en": "Bananas"},
    "برتقال": {"fr": "Oranges", "en": "Oranges"},
    "تمر": {"fr": "Dattes", "en": "Dates"},
    "شاي": {"fr": "Thé", "en": "Tea"},
    "قهوة": {"fr": "Café", "en": "Coffee"},
    "عصير": {"fr": "Jus", "en": "Juice"},
    "مياه": {"fr": "Eau", "en": "Water"},
    "شوكولاتة": {"fr": "Chocolat", "en": "Chocolate"},
    "بسكويت": {"fr": "Biscuits", "en": "Biscuits"},
    "عسل": {"fr": "Miel", "en": "Honey"},
    "ملح": {"fr": "Sel", "en": "Salt"},
    "فلفل": {"fr": "Poivre", "en": "Pepper"},
    "كمون": {"fr": "Cumin", "en": "Cumin"},
    "صلصة": {"fr": "Sauce", "en": "Sauce"},
    "تونة": {"fr": "Thon", "en": "Tuna"},
    # الفئات
    "ألبان": {"fr": "Produits laitiers", "en": "Dairy"},
    "مخبوزات": {"fr": "Boulangerie", "en": "Bakery"},
    "مواد أساسية": {"fr": "Produits de base", "en": "Staples"},
    "لحوم": {"fr": "Viandes", "en": "Meats"},
    "خضر": {"fr": "Légumes", "en": "Vegetables"},
    "فواكه": {"fr": "Fruits", "en": "Fruits"},
    "مشروبات": {"fr": "Boissons", "en": "Beverages"},
    "حلويات": {"fr": "Confiseries", "en": "Sweets"},
    "توابل": {"fr": "Épices", "en": "Spices"},
    "معلبات": {"fr": "Conserves", "en": "Canned goods"},
})

TR.update({
    "📊 التحليل الاستكشافي": {"fr": "📊 Analyse exploratoire", "en": "📊 Exploratory analysis"},
    "📅 زمني":   {"fr": "📅 Temporel",    "en": "📅 Time"},
    "📦 مخزون":  {"fr": "📦 Stock",       "en": "📦 Inventory"},
    "🗂️ فئات":   {"fr": "🗂️ Catégories",  "en": "🗂️ Categories"},
    "عرض حسب":   {"fr": "Afficher par",   "en": "View by"},
    "يومي":      {"fr": "Quotidien",      "en": "Daily"},
    "أسبوعي":    {"fr": "Hebdomadaire",   "en": "Weekly"},
    "شهري":      {"fr": "Mensuel",        "en": "Monthly"},
    "الشهر":     {"fr": "Mois",           "en": "Month"},
    "متوسط المبيعات حسب يوم الأسبوع": {"fr": "Ventes moyennes par jour de la semaine",
                                       "en": "Average sales by day of the week"},
    "الاثنين":   {"fr": "Lundi",    "en": "Monday"},
    "الثلاثاء":  {"fr": "Mardi",    "en": "Tuesday"},
    "الأربعاء":  {"fr": "Mercredi", "en": "Wednesday"},
    "الخميس":    {"fr": "Jeudi",    "en": "Thursday"},
    "الجمعة":    {"fr": "Vendredi", "en": "Friday"},
    "السبت":     {"fr": "Samedi",   "en": "Saturday"},
    "الأحد":     {"fr": "Dimanche", "en": "Sunday"},
    "أيام نفاذ المخزون شهرياً":  {"fr": "Jours de rupture par mois",  "en": "Monthly stockout days"},
    "أيام تراكم المخزون شهرياً": {"fr": "Jours de surstock par mois", "en": "Monthly overstock days"},
    "تطور المخزون لمنتج محدد":   {"fr": "Évolution du stock d'un produit",
                                  "en": "Stock trend for a product"},
    "المخزون":   {"fr": "Stock",    "en": "Stock"},
    "الإيراد وأيام النفاذ حسب الفئة": {"fr": "Revenus et jours de rupture par catégorie",
                                       "en": "Revenue and stockout days by category"},
    "الإيراد":       {"fr": "Revenu",           "en": "Revenue"},
    "أيام النفاذ":   {"fr": "Jours de rupture", "en": "Stockout days"},
    "الفئة":         {"fr": "Catégorie",        "en": "Category"},
    # الأشهر
    "يناير": {"fr": "Janvier",   "en": "January"},
    "فبراير": {"fr": "Février",  "en": "February"},
    "مارس":  {"fr": "Mars",      "en": "March"},
    "أبريل": {"fr": "Avril",     "en": "April"},
    "مايو":  {"fr": "Mai",       "en": "May"},
    "يونيو": {"fr": "Juin",      "en": "June"},
    "يوليو": {"fr": "Juillet",   "en": "July"},
    "أغسطس": {"fr": "Août",      "en": "August"},
    "سبتمبر": {"fr": "Septembre", "en": "September"},
    "أكتوبر": {"fr": "Octobre",  "en": "October"},
    "نوفمبر": {"fr": "Novembre", "en": "November"},
    "ديسمبر": {"fr": "Décembre", "en": "December"},
})

TR.update({
    "🔮 التنبؤ بالمبيعات":          {"fr": "🔮 Prévision des ventes", "en": "🔮 Sales forecasting"},
    "النموذج المستخدم":             {"fr": "Modèle utilisé",          "en": "Model used"},
    "مع تصحيح الأخطاء التكيفي":     {"fr": "avec correction adaptative des erreurs",
                                     "en": "with adaptive error correction"},
    "اختر منتجاً":                  {"fr": "Choisir un produit",      "en": "Select a product"},
    "🧠 تصحيح الخطأ التكيفي مُطبَّق": {"fr": "🧠 Correction adaptative appliquée",
                                       "en": "🧠 Adaptive correction applied"},
    "وحدة/يوم":                     {"fr": "unités/jour",             "en": "units/day"},
    "(بناءً على الأخطاء السابقة)":  {"fr": "(selon les erreurs passées)",
                                     "en": "(based on past errors)"},
    "🔴 خطر نفاذ": {"fr": "🔴 Risque de rupture", "en": "🔴 Stockout risk"},
    "🟠 تراكم":    {"fr": "🟠 Surstock",          "en": "🟠 Overstock"},
    "🟡 تحذير":    {"fr": "🟡 Attention",         "en": "🟡 Warning"},
    "🟢 آمن":      {"fr": "🟢 Sûr",               "en": "🟢 Safe"},
    "التوقع":      {"fr": "Prévision",            "en": "Forecast"},
    "الفجوة":      {"fr": "Écart",                "en": "Gap"},
    "المخزون الحالي": {"fr": "Stock actuel",      "en": "Current stock"},
    "إجمالي التوقع":  {"fr": "Prévision totale",  "en": "Total forecast"},
    "7 أيام":         {"fr": "7 jours",           "en": "7 days"},
    "متوسط يومي":     {"fr": "Moyenne quotidienne", "en": "Daily average"},
    "تصحيح الخطأ":    {"fr": "Correction d'erreur", "en": "Error correction"},
    "وحدة تكيفي":     {"fr": "unités adaptatif",  "en": "adaptive units"},
    "التوقع اليومي":  {"fr": "Prévision quotidienne", "en": "Daily forecast"},
    "المخزون ÷ 7":    {"fr": "Stock ÷ 7",         "en": "Stock ÷ 7"},
    "مقارنة جميع المنتجات": {"fr": "Comparaison de tous les produits",
                             "en": "Comparison of all products"},
    "جارٍ الحساب...":  {"fr": "Calcul en cours...", "en": "Calculating..."},
    "التوقع 7 أيام":   {"fr": "Prévision 7 jours",  "en": "7-day forecast"},
    "الحالة":          {"fr": "Statut",             "en": "Status"},
    "ي":               {"fr": "J",                  "en": "D"},
})


TR.update({
    "🛒 قرار الشراء الذكي":   {"fr": "🛒 Décision d'achat intelligente", "en": "🛒 Smart purchase decision"},
    "إجمالي الطلبات":         {"fr": "Total des commandes", "en": "Total orders"},
    "إجمالي التكلفة":         {"fr": "Coût total",          "en": "Total cost"},
    "خسائر النفاذ":           {"fr": "Pertes de rupture",   "en": "Stockout losses"},
    "منتجات عاجلة":           {"fr": "Produits urgents",    "en": "Urgent products"},
    "د.ج":                    {"fr": "DA",                  "en": "DZD"},
    "فلترة حسب الأولوية":     {"fr": "Filtrer par priorité", "en": "Filter by priority"},
    "الكمية المطلوب طلبها":   {"fr": "Quantité à commander", "en": "Quantity to order"},
    "⬇️ تحميل جدول القرارات CSV": {"fr": "⬇️ Télécharger les décisions CSV",
                                  "en": "⬇️ Download decisions CSV"},
    "🔴 عاجل جداً": {"fr": "🔴 Très urgent", "en": "🔴 Very urgent"},
    "🟡 مطلوب":     {"fr": "🟡 Requis",      "en": "🟡 Required"},
    "السعر":          {"fr": "Prix",              "en": "Price"},
    "الكمية للطلب":   {"fr": "Qté à commander",   "en": "Order qty"},
    "التكلفة":        {"fr": "Coût",              "en": "Cost"},
    "خسارة النفاذ":   {"fr": "Perte de rupture",  "en": "Stockout loss"},
    "تكلفة التراكم":  {"fr": "Coût de surstock",  "en": "Overstock cost"},
    "الأولوية":       {"fr": "Priorité",          "en": "Priority"},
})

# ==============================
# إعدادات الصفحة
# ==============================
st.set_page_config(
    page_title="Khoukha Stock",
    page_icon="🏪", layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');
    * { font-family:'Cairo',sans-serif !important; direction:rtl; }
    .main { background:#F8FAFC; }
    .kpi-card {
        background:white; border-radius:16px; padding:1.25rem 1.5rem;
        border-right:5px solid; box-shadow:0 2px 8px rgba(0,0,0,0.06); margin-bottom:1rem;
    }
    .kpi-label{font-size:13px;color:#6B7280;margin:0;}
    .kpi-value{font-size:26px;font-weight:700;margin:4px 0 0;}
    .kpi-sub  {font-size:11px;color:#9CA3AF;margin:2px 0 0;}
    .kpi-blue  {border-color:#2563EB;} .kpi-blue   .kpi-value{color:#2563EB;}
    .kpi-green {border-color:#16A34A;} .kpi-green  .kpi-value{color:#16A34A;}
    .kpi-red   {border-color:#DC2626;} .kpi-red    .kpi-value{color:#DC2626;}
    .kpi-orange{border-color:#D97706;} .kpi-orange .kpi-value{color:#D97706;}
    .kpi-purple{border-color:#7C3AED;} .kpi-purple .kpi-value{color:#7C3AED;}
    .section-title{
        font-size:18px;font-weight:700;color:#1F2937;
        border-bottom:2px solid #E5E7EB;padding-bottom:8px;margin:1.5rem 0 1rem;
    }
    div[data-testid="stSidebar"]{background:#1E293B;}
    div[data-testid="stSidebar"] *{color:#E2E8F0 !important;}
    .stButton>button{
        background:#2563EB;color:white;border:none;border-radius:10px;
        padding:0.5rem 2rem;font-weight:600;width:100%;
    }
    .stButton>button:hover{background:#1D4ED8;}
    .alert-box{padding:0.75rem 1rem;border-radius:10px;margin:0.5rem 0;font-size:13px;font-weight:600;}
    .alert-red   {background:#FEF2F2;color:#991B1B;border-right:4px solid #DC2626;}
    .alert-orange{background:#FFFBEB;color:#92400E;border-right:4px solid #D97706;}
    .alert-green {background:#F0FDF4;color:#14532D;border-right:4px solid #16A34A;}
    .alert-yellow{background:#FEFCE8;color:#713F12;border-right:4px solid #CA8A04;}
    .alert-blue  {background:#EFF6FF;color:#1E40AF;border-right:4px solid #2563EB;}
    .model-badge{
        display:inline-block;padding:4px 12px;border-radius:999px;
        font-size:12px;font-weight:600;margin:2px;
    }
</style>
""", unsafe_allow_html=True)


# ==============================
# قاعدة البيانات
# ==============================
def init_database():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS products(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, category TEXT, price REAL
        );
        CREATE TABLE IF NOT EXISTS sales(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL, date TEXT NOT NULL, quantity INTEGER DEFAULT 0,
            FOREIGN KEY(product_id) REFERENCES products(id)
        );
        CREATE TABLE IF NOT EXISTS purchases(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL, date TEXT NOT NULL, quantity INTEGER DEFAULT 0,
            FOREIGN KEY(product_id) REFERENCES products(id)
        );
        CREATE TABLE IF NOT EXISTS stock_daily(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL, date TEXT NOT NULL, stock INTEGER DEFAULT 0,
            FOREIGN KEY(product_id) REFERENCES products(id)
        );
        CREATE TABLE IF NOT EXISTS predictions_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER, date TEXT, predicted REAL,
            actual REAL, error REAL, model_used TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS model_versions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version INTEGER, mae REAL, rmse REAL, r2 REAL,
            trained_at TEXT DEFAULT CURRENT_TIMESTAMP,
            n_samples INTEGER, notes TEXT
        );
    """)
    # إضافة عمود الباركود إذا لم يكن موجوداً
    try:
        conn.execute("ALTER TABLE products ADD COLUMN barcode TEXT")
    except sqlite3.OperationalError:
        pass  # العمود موجود من قبل
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM products")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO products(name,category,price) VALUES(?,?,?)", PRODUCTS
        )
    conn.commit()
    conn.close()


def generate_data():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM sales")
    if cur.fetchone()[0] > 0:
        conn.close()
        return

    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=365, freq="D")
    cur.execute("SELECT id, category FROM products")
    prods = cur.fetchall()
    all_s, all_p, all_st = [], [], []

    for (pid, cat) in prods:
        stock = 200
        base  = CATEGORY_DEMAND.get(cat, 20) + np.random.randint(-5, 6)
        for i, d in enumerate(dates):
            yearly  = 8  * np.sin(2*np.pi*i/365)
            ramadan = 15 if 80<=i<=110 else 0
            weekend = 6  if d.dayofweek in [3,4] else 0
            trend   = i  * 0.015
            noise   = np.random.normal(0, 2.5)
            demand  = max(0, int(round(base+yearly+ramadan+weekend+trend+noise)))
            sold    = min(stock, demand)
            stock  -= sold
            purchase = 0
            if stock < 50:
                purchase = np.random.randint(100, 201)
                stock   += purchase
            ds = d.strftime("%Y-%m-%d")
            all_s.append((pid, ds, sold))
            all_p.append((pid, ds, purchase))
            all_st.append((pid, ds, stock))

    cur.executemany("INSERT INTO sales(product_id,date,quantity) VALUES(?,?,?)", all_s)
    cur.executemany("INSERT INTO purchases(product_id,date,quantity) VALUES(?,?,?)", all_p)
    cur.executemany("INSERT INTO stock_daily(product_id,date,stock) VALUES(?,?,?)", all_st)
    conn.commit()
    conn.close()


# ==============================
# Feature Engineering
# ==============================
def build_features(df):
    df = df.sort_values(["product_id","date"]).reset_index(drop=True)
    g  = df.groupby("product_id")["sales"]
    df["month"]      = df["date"].dt.month
    df["dayofweek"]  = df["date"].dt.dayofweek
    df["dayofyear"]  = df["date"].dt.dayofyear
    df["week"]       = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["dayofweek"].isin([3,4]).astype(int)
    df["is_ramadan"] = df["dayofyear"].between(80,110).astype(int)
    df["lag_1"]      = g.shift(1)
    df["lag_7"]      = g.shift(7)
    df["lag_30"]     = g.shift(30)
    df["rolling_7"]  = g.transform(lambda x: x.shift(1).rolling(7,  min_periods=1).mean())
    df["rolling_14"] = g.transform(lambda x: x.shift(1).rolling(14, min_periods=1).mean())
    df["rolling_30"] = g.transform(lambda x: x.shift(1).rolling(30, min_periods=1).mean())
    df["std_7"]      = g.transform(lambda x: x.shift(1).rolling(7,  min_periods=1).std().fillna(0))
    df["stock_lag1"] = df.groupby("product_id")["stock"].shift(1)
    return df.dropna()


# ==============================
# بناء LSTM
# ==============================
def build_lstm_model(seq_len=14):
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam

        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(seq_len, 1)),
            Dropout(0.2),
            BatchNormalization(),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1)
        ])
        model.compile(optimizer=Adam(0.001), loss="mse", metrics=["mae"])
        return model
    except Exception:
        return None


def prepare_lstm_data(series, seq_len=14):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1, 1))
    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i-seq_len:i, 0])
        y.append(scaled[i, 0])
    return np.array(X), np.array(y), scaler


def train_lstm_on_series(series, seq_len=14, epochs=30):
    if len(series) < seq_len + 10:
        return None, None
    try:
        X, y, scaler = prepare_lstm_data(series, seq_len)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        model = build_lstm_model(seq_len)
        if model is None:
            return None, None
        model.fit(X, y, epochs=epochs, batch_size=16, verbose=0,
                  validation_split=0.1)
        return model, scaler
    except Exception:
        return None, None


# ==============================
# تدريب كل النماذج
# ==============================
def train_all_models(df_feat):
    X = df_feat[FEATURES]
    y = df_feat["sales"]
    split_date = "2024-10-01"
    train = df_feat[df_feat["date"] <  split_date]
    test  = df_feat[df_feat["date"] >= split_date]
    X_tr, y_tr = train[FEATURES], train["sales"]
    X_te, y_te = test[FEATURES],  test["sales"]

    results = {}

    # 1. Baseline
    baseline_pred = X_te["lag_1"]
    results["Baseline"] = {
        "mae":  mean_absolute_error(y_te, baseline_pred),
        "rmse": np.sqrt(mean_squared_error(y_te, baseline_pred)),
        "r2":   r2_score(y_te, baseline_pred),
    }

    # 2. RandomForest
    rf = RandomForestRegressor(n_estimators=300, max_depth=10,
                               min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    rf_pred = rf.predict(X_te)
    results["RandomForest"] = {
        "mae":  mean_absolute_error(y_te, rf_pred),
        "rmse": np.sqrt(mean_squared_error(y_te, rf_pred)),
        "r2":   r2_score(y_te, rf_pred),
        "model": rf
    }
    joblib.dump(rf, f"{MODELS_DIR}/rf_model.pkl")

    # 3. XGBoost
    xgb = XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=6,
                        subsample=0.8, colsample_bytree=0.8,
                        reg_alpha=0.1, reg_lambda=1.0,
                        random_state=42, verbosity=0)
    xgb.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    xgb_pred = xgb.predict(X_te)
    results["XGBoost"] = {
        "mae":  mean_absolute_error(y_te, xgb_pred),
        "rmse": np.sqrt(mean_squared_error(y_te, xgb_pred)),
        "r2":   r2_score(y_te, xgb_pred),
        "model": xgb
    }
    joblib.dump(xgb, f"{MODELS_DIR}/xgb_model.pkl")

    # 4. SVM
    from sklearn.preprocessing import StandardScaler
    sc   = StandardScaler()
    X_sc = sc.fit_transform(X_tr)
    X_te_sc = sc.transform(X_te)
    svm = SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1)
    svm.fit(X_sc, y_tr)
    svm_pred = svm.predict(X_te_sc)
    results["SVM"] = {
        "mae":  mean_absolute_error(y_te, svm_pred),
        "rmse": np.sqrt(mean_squared_error(y_te, svm_pred)),
        "r2":   r2_score(y_te, svm_pred),
        "model": svm, "scaler": sc
    }
    joblib.dump(svm, f"{MODELS_DIR}/svm_model.pkl")
    joblib.dump(sc,  f"{MODELS_DIR}/svm_scaler.pkl")

    # 5. Ensemble (RF + XGB + SVM)
    ensemble_pred = (rf_pred + xgb_pred + svm_pred) / 3
    results["Ensemble"] = {
        "mae":  mean_absolute_error(y_te, ensemble_pred),
        "rmse": np.sqrt(mean_squared_error(y_te, ensemble_pred)),
        "r2":   r2_score(y_te, ensemble_pred),
    }

    # 6. LSTM (على المبيعات الإجمالية اليومية)
    daily_sales = df_feat.groupby("date")["sales"].sum().values.astype(float)
    lstm_model, lstm_scaler = train_lstm_on_series(daily_sales, seq_len=14, epochs=20)
    if lstm_model and lstm_scaler:
        try:
            X_l, y_l, _ = prepare_lstm_data(daily_sales, seq_len=14)
            X_l = X_l.reshape(X_l.shape[0], X_l.shape[1], 1)
            split_l = int(len(X_l)*0.8)
            lstm_pred_sc = lstm_model.predict(X_l[split_l:], verbose=0)
            lstm_pred    = lstm_scaler.inverse_transform(lstm_pred_sc).flatten()
            y_l_actual   = lstm_scaler.inverse_transform(y_l[split_l:].reshape(-1,1)).flatten()
            results["LSTM"] = {
                "mae":  mean_absolute_error(y_l_actual, lstm_pred),
                "rmse": np.sqrt(mean_squared_error(y_l_actual, lstm_pred)),
                "r2":   r2_score(y_l_actual, lstm_pred),
                "model": lstm_model, "scaler": lstm_scaler
            }
            lstm_model.save(f"{MODELS_DIR}/lstm_model.keras")
            joblib.dump(lstm_scaler, f"{MODELS_DIR}/lstm_scaler.pkl")
        except Exception:
            results["LSTM"] = {"mae": 999, "rmse": 999, "r2": 0}
    else:
        results["LSTM"] = {"mae": 999, "rmse": 999, "r2": 0}

    # اختيار أفضل نموذج (أقل MAE)
    best_name = min(
        [k for k in results if k not in ["Baseline","Ensemble","LSTM"]],
        key=lambda k: results[k]["mae"]
    )
    best_model = results[best_name]["model"]
    joblib.dump(best_model, f"{MODELS_DIR}/best_model.pkl")

    # حفظ النتائج
    metrics_df = pd.DataFrame([
        {"النموذج": k, "MAE": v["mae"], "RMSE": v["rmse"], "R²": v["r2"]}
        for k, v in results.items()
    ])
    metrics_df.to_csv(f"{MODELS_DIR}/model_metrics.csv", index=False)

    # تسجيل الإصدار في قاعدة البيانات
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT MAX(version) FROM model_versions")
    last_v = cur.fetchone()[0] or 0
    cur.execute(
        "INSERT INTO model_versions(version,mae,rmse,r2,n_samples,notes) VALUES(?,?,?,?,?,?)",
        (last_v+1, results[best_name]["mae"], results[best_name]["rmse"],
         results[best_name]["r2"], len(df_feat), f"أفضل نموذج: {best_name}")
    )
    conn.commit()
    conn.close()

    return results, best_name, best_model


# ==============================
# نظام التعلم من الأخطاء
# ==============================
def _d(x):
    """توحيد صيغة التاريخ"""
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def log_prediction(product_id, pred_date, predicted, model_used):
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    d = _d(pred_date)
    cur.execute("""SELECT id, actual FROM predictions_log
                   WHERE product_id=? AND date=? ORDER BY id DESC LIMIT 1""",
                (product_id, d))
    row = cur.fetchone()
    if row is None:
        cur.execute("""INSERT INTO predictions_log(product_id,date,predicted,model_used)
                       VALUES(?,?,?,?)""",
                    (product_id, d, float(predicted), model_used))
    elif row[1] is None:      # تنبؤ لم يُقارَن بعد: نحدّثه فقط
        cur.execute("UPDATE predictions_log SET predicted=?, model_used=? WHERE id=?",
                    (float(predicted), model_used, row[0]))
    conn.commit()
    conn.close()


def update_actual_and_error(product_id, actual_date, actual_value):
    """يربط المبيعات الفعلية بالتنبؤ ويرجع (المتوقع, الخطأ) أو None"""
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("""SELECT id, predicted FROM predictions_log
                   WHERE product_id=? AND date=? ORDER BY id DESC LIMIT 1""",
                (product_id, _d(actual_date)))
    row = cur.fetchone()
    result = None
    if row:
        err = abs(row[1] - float(actual_value))
        cur.execute("UPDATE predictions_log SET actual=?, error=? WHERE id=?",
                    (float(actual_value), err, row[0]))
        result = (row[1], err)
    conn.commit()
    conn.close()
    return result
def get_error_analysis():
    conn = sqlite3.connect(DB_PATH)
    try:
        df_log = pd.read_sql("""
            SELECT pl.product_id, p.name, pl.date, pl.predicted,
                   pl.actual, pl.error, pl.model_used
            FROM predictions_log pl
            JOIN products p ON pl.product_id = p.id
            WHERE pl.actual IS NOT NULL
            ORDER BY pl.created_at DESC
        """, conn)
    except Exception:
        df_log = pd.DataFrame()
    conn.close()
    return df_log


def should_retrain(threshold_mae=5.0):
    """يقرر إذا كان النموذج يحتاج إعادة تدريب بناءً على الأخطاء الأخيرة"""
    df_log = get_error_analysis()
    if len(df_log) < 10:
        return False, 0
    recent_mae = df_log["error"].tail(20).mean()
    return recent_mae > threshold_mae, round(recent_mae, 2)


def adaptive_predict(df, product_id, model, model_name, safety_stock):
    """تنبؤ تكيفي يأخذ في الاعتبار الأخطاء السابقة"""
    df_p       = df[df["product_id"]==product_id].sort_values("date")
    last_row   = df_p.iloc[-1]
    last_date  = last_row["date"]
    last_stock = last_row["stock"]
    last_sales = list(df_p["sales"].values[-30:])

    # جلب متوسط الخطأ السابق لهذا المنتج
    df_log = get_error_analysis()
    correction = 0.0
    if len(df_log) > 0:
        prod_log = df_log[df_log["product_id"]==product_id]
        if len(prod_log) >= 3:
            # تصحيح التحيز (Bias Correction)
            bias = (prod_log["actual"] - prod_log["predicted"]).tail(5).mean()
            correction = bias * 0.3  # تطبيق 30% من التصحيح

    preds = []
    for i in range(7):
        fd  = last_date + pd.Timedelta(days=i+1)
        doy = fd.timetuple().tm_yday
        dow = fd.dayofweek
        X   = pd.DataFrame([{
            "month": fd.month, "dayofweek": dow, "dayofyear": doy,
            "week": fd.isocalendar().week, "is_weekend": int(dow in [3,4]),
            "is_ramadan": int(80<=doy<=110),
            "lag_1":  last_sales[-1],
            "lag_7":  last_sales[-7]  if len(last_sales)>=7  else np.mean(last_sales),
            "lag_30": last_sales[-30] if len(last_sales)>=30 else np.mean(last_sales),
            "rolling_7":  np.mean(last_sales[-7:]),
            "rolling_14": np.mean(last_sales[-14:]) if len(last_sales)>=14 else np.mean(last_sales),
            "rolling_30": np.mean(last_sales[-30:]) if len(last_sales)>=30 else np.mean(last_sales),
            "std_7": np.std(last_sales[-7:]), "stock_lag1": last_stock,
        }])

        # تنبؤ + تصحيح الخطأ
        raw_pred = float(model.predict(X)[0])
        p = max(0, round(raw_pred + correction, 1))
        preds.append(p)
        last_sales.append(p)

        # تسجيل التنبؤ
        log_prediction(product_id, fd, p, model_name)

    return preds, float(last_stock), last_date, correction


# ==============================
# تهيئة النظام
# ==============================
@st.cache_resource
def initialize():
    init_database()
    generate_data()

    conn = sqlite3.connect(DB_PATH)
    df_raw = pd.read_sql("""
        SELECT s.product_id, s.date, s.quantity AS sales,
               sd.stock, p.name, p.category, p.price
        FROM sales s
        JOIN stock_daily sd ON s.product_id=sd.product_id AND s.date=sd.date
        JOIN products    p  ON s.product_id=p.id
        ORDER BY s.product_id, s.date
    """, conn, parse_dates=["date"])
    conn.close()

    df_feat = build_features(df_raw)

    best_path = f"{MODELS_DIR}/best_model.pkl"
    metrics_path = f"{MODELS_DIR}/model_metrics.csv"

    if os.path.exists(best_path) and os.path.exists(metrics_path):
        best_model   = joblib.load(best_path)
        metrics_df   = pd.read_csv(metrics_path)
        # قراءة اسم أفضل نموذج
        conn2 = sqlite3.connect(DB_PATH)
        cur2  = conn2.cursor()
        cur2.execute("SELECT notes FROM model_versions ORDER BY id DESC LIMIT 1")
        row = cur2.fetchone()
        conn2.close()
        best_name = row[0].replace("أفضل نموذج: ","") if row else "XGBoost"
        all_results = {}
        for _, r in metrics_df.iterrows():
            all_results[r["النموذج"]] = {
                "mae": r["MAE"], "rmse": r["RMSE"], "r2": r["R²"]
            }
    else:
        all_results, best_name, best_model = train_all_models(df_feat)
        metrics_df = pd.DataFrame([
            {"النموذج": k, "MAE": v["mae"], "RMSE": v["rmse"], "R²": v["r2"]}
            for k, v in all_results.items()
        ])

    return best_model, best_name, all_results, metrics_df


@st.cache_data
def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("""
        SELECT s.product_id, s.date, s.quantity AS sales,
               pu.quantity AS purchase, sd.stock,
               p.name, p.category, p.price
        FROM sales s
        JOIN purchases   pu ON s.product_id=pu.product_id AND s.date=pu.date
        JOIN stock_daily sd ON s.product_id=sd.product_id AND s.date=sd.date
        JOIN products    p  ON s.product_id=p.id
        ORDER BY s.product_id, s.date
    """, conn, parse_dates=["date"])
    products = pd.read_sql("SELECT * FROM products ORDER BY id", conn)
    conn.close()
    df["month"]        = df["date"].dt.month
    df["dayofweek"]    = df["date"].dt.dayofweek
    df["revenue"]      = df["sales"] * df["price"]
    df["is_stockout"]  = (df["stock"] == 0).astype(int)
    df["is_overstock"] = (df["stock"] > 180).astype(int)
    df["month_ar"]     = df["month"].map(MONTH_AR)
    return df, products


def retrain_models():
    """إعادة تدريب كاملة من قاعدة البيانات الحالية"""
    st.cache_data.clear()
    st.cache_resource.clear()

    conn = sqlite3.connect(DB_PATH)
    df_raw = pd.read_sql("""
        SELECT s.product_id, s.date, s.quantity AS sales,
               sd.stock, p.name, p.category, p.price
        FROM sales s
        JOIN stock_daily sd ON s.product_id=sd.product_id AND s.date=sd.date
        JOIN products    p  ON s.product_id=p.id
        ORDER BY s.product_id, s.date
    """, conn, parse_dates=["date"])
    conn.close()

    df_feat = build_features(df_raw)
    # حذف النماذج القديمة
    for f in ["best_model.pkl","rf_model.pkl","xgb_model.pkl",
              "svm_model.pkl","model_metrics.csv"]:
        try: os.remove(f"{MODELS_DIR}/{f}")
        except: pass

    return train_all_models(df_feat)


def build_all_forecasts(df, products, model, model_name, safety_stock, overstock_thr):
    rows = []
    for pid in df["product_id"].unique():
        preds, s, _, corr = adaptive_predict(df, pid, model, model_name, safety_stock)
        nm    = products[products["id"]==pid]["name"].values[0]
        cat   = products[products["id"]==pid]["category"].values[0]
        price = float(products[products["id"]==pid]["price"].values[0])
        tf    = sum(preds); avd = np.mean(preds); gap = s - tf
        if gap < 0:              status = "🔴 خطر نفاذ"
        elif s > overstock_thr:  status = "🟠 تراكم"
        elif gap < safety_stock: status = "🟡 تحذير"
        else:                    status = "🟢 آمن"
        rows.append({
            "product_id": pid, "المنتج": nm, "الفئة": cat, "السعر": price,
            "المخزون": int(s), "التوقع": round(tf,1),
            "متوسط يومي": round(avd,1), "الفجوة": round(gap,1),
            "تصحيح الخطأ": round(corr,2), "الحالة": status, "preds": preds,
        })
    return pd.DataFrame(rows)


def build_monthly(df, overstock_thr):
    avg_s = df.groupby("product_id")["sales"].mean().rename("avg_sales")
    d = df.join(avg_s, on="product_id")
    d["lost_revenue"] = d.apply(lambda r: r["avg_sales"]*r["price"] if r["stock"]==0 else 0, axis=1)
    d["holding_cost"] = d.apply(lambda r: max(0,r["stock"]-overstock_thr)*r["price"]*0.02/30, axis=1)
    m = d.groupby(["month","month_ar"]).agg(
        total_sales    = ("sales",        "sum"),
        total_revenue  = ("revenue",      "sum"),
        avg_stock      = ("stock",        "mean"),
        stockout_days  = ("is_stockout",  "sum"),
        overstock_days = ("is_overstock", "sum"),
        lost_revenue   = ("lost_revenue", "sum"),
        holding_cost   = ("holding_cost", "sum"),
    ).reset_index().sort_values("month")
    m["net_profit"] = m["total_revenue"] - m["holding_cost"] - m["lost_revenue"]
    m["total_loss"] = m["lost_revenue"] + m["holding_cost"]
    m["profit_pct"] = (m["net_profit"] / (m["total_revenue"]+1) * 100).round(1)
    return m


# ==============================
# UI Helpers
# ==============================
def kpi_card(label, value, sub, color):
    st.markdown(f"""
    <div class="kpi-card kpi-{color}">
        <p class="kpi-label">{label}</p>
        <p class="kpi-value">{value}</p>
        <p class="kpi-sub">{sub}</p>
    </div>""", unsafe_allow_html=True)

def alert(text, level="green"):
    st.markdown(f'<div class="alert-box alert-{level}">{text}</div>',
                unsafe_allow_html=True)

TR.update({
    "المجموع":                      {"fr": "Total",                     "en": "Total"},
    "جدول قرارات الشراء":           {"fr": "Décisions d'achat",         "en": "Purchase decisions"},
    "⬇️ تحميل جدول القرارات Excel": {"fr": "⬇️ Télécharger les décisions Excel",
                                     "en": "⬇️ Download decisions Excel"},
})

TR.update({
    "📋 التقرير الشهري":          {"fr": "📋 Rapport mensuel",       "en": "📋 Monthly report"},
    "التقرير الشهري":             {"fr": "Rapport mensuel",          "en": "Monthly report"},
    "إجمالي خسارة النفاذ":        {"fr": "Pertes de rupture totales", "en": "Total stockout loss"},
    "إجمالي تكلفة التراكم":       {"fr": "Coût de surstock total",   "en": "Total overstock cost"},
    "تطور المبيعات والمخزون شهرياً": {"fr": "Évolution mensuelle des ventes et du stock",
                                      "en": "Monthly sales and stock trend"},
    "متوسط المخزون":              {"fr": "Stock moyen",              "en": "Average stock"},
    "أيام التراكم":               {"fr": "Jours de surstock",        "en": "Overstock days"},
    "أيام النفاذ والتراكم شهرياً": {"fr": "Jours de rupture et de surstock par mois",
                                    "en": "Monthly stockout and overstock days"},
    "الإيراد / الربح / الخسائر (×1000)": {"fr": "Revenu / Bénéfice / Pertes (×1000)",
                                          "en": "Revenue / Profit / Losses (×1000)"},
    "صافي الربح":                 {"fr": "Bénéfice net",             "en": "Net profit"},
    "الخسائر":                    {"fr": "Pertes",                   "en": "Losses"},
    "هامش الربح الشهري %":        {"fr": "Marge bénéficiaire mensuelle %", "en": "Monthly profit margin %"},
    "هامش الربح%":                {"fr": "Marge %",                  "en": "Margin %"},
    "⬇️ تحميل التقرير Excel":     {"fr": "⬇️ Télécharger le rapport Excel", "en": "⬇️ Download report Excel"},
})

TR.update({
    "🧠 أداء النماذج":   {"fr": "🧠 Performance des modèles", "en": "🧠 Model performance"},
    "مقارنة بين ML + Deep Learning + SVM": {"fr": "Comparaison entre ML + Deep Learning + SVM",
                                            "en": "Comparison of ML + Deep Learning + SVM"},
    "مقارنة النماذج":    {"fr": "Comparaison des modèles",    "en": "Model comparison"},
    "✅ النموذج المختار": {"fr": "✅ Modèle choisi",           "en": "✅ Selected model"},
    "(أقل MAE)":         {"fr": "(MAE le plus faible)",       "en": "(lowest MAE)"},
    "مقارنة MAE بين النماذج (أقل = أفضل)": {"fr": "Comparaison du MAE entre modèles (plus bas = mieux)",
                                            "en": "MAE comparison between models (lower = better)"},
    "مقارنة R² بين النماذج (أعلى = أفضل)": {"fr": "Comparaison du R² entre modèles (plus haut = mieux)",
                                            "en": "R² comparison between models (higher = better)"},
    "سجل إصدارات النموذج":     {"fr": "Historique des versions du modèle", "en": "Model version history"},
    "لا توجد إصدارات مسجّلة بعد": {"fr": "Aucune version enregistrée pour l'instant",
                                    "en": "No versions recorded yet"},
    "إعادة تدريب يدوي":        {"fr": "Réentraînement manuel",   "en": "Manual retraining"},
    "🔄 إعادة تدريب جميع النماذج من الصفر": {"fr": "🔄 Réentraîner tous les modèles à zéro",
                                              "en": "🔄 Retrain all models from scratch"},
    "✅ تم إعادة التدريب! أفضل نموذج": {"fr": "✅ Réentraînement terminé ! Meilleur modèle",
                                        "en": "✅ Retraining done! Best model"},
    "الإصدار":        {"fr": "Version",            "en": "Version"},
    "عدد العينات":    {"fr": "Nb d'échantillons",  "en": "Samples"},
    "ملاحظات":        {"fr": "Notes",              "en": "Notes"},
    "تاريخ التدريب":  {"fr": "Date d'entraînement", "en": "Trained at"},
    "أفضل نموذج":     {"fr": "Meilleur modèle",    "en": "Best model"},
})

TR.update({
    "⚡ نظام التعلم من الأخطاء": {"fr": "⚡ Système d'apprentissage des erreurs",
                                 "en": "⚡ Error learning system"},
    "تتبع التنبؤات والأخطاء وإعادة التدريب التكيفي": {
        "fr": "Suivi des prévisions, des erreurs et du réentraînement adaptatif",
        "en": "Tracking predictions, errors and adaptive retraining"},
    "لا توجد بيانات أخطاء بعد. قم بإدخال بيانات فعلية لمقارنتها بالتنبؤات.": {
        "fr": "Aucune donnée d'erreur pour l'instant. Saisissez des ventes réelles pour les comparer aux prévisions.",
        "en": "No error data yet. Enter actual sales to compare them with the predictions."},
    "متوسط الخطأ (MAE)": {"fr": "Erreur moyenne (MAE)", "en": "Mean error (MAE)"},
    "أكبر خطأ":          {"fr": "Plus grande erreur",   "en": "Largest error"},
    "أصغر خطأ":          {"fr": "Plus petite erreur",   "en": "Smallest error"},
    "عدد التنبؤات":      {"fr": "Nombre de prévisions", "en": "Number of predictions"},
    "سجل":               {"fr": "enregistrements",      "en": "records"},
    "⚠️ الخطأ الأخير":   {"fr": "⚠️ Erreur récente",    "en": "⚠️ Recent error"},
    "تجاوز الحد. يُنصح بإعادة التدريب!": {"fr": "a dépassé le seuil. Réentraînement conseillé !",
                                          "en": "exceeded the limit. Retraining is recommended!"},
    "✅ النموذج يعمل بشكل جيد — متوسط الخطأ الأخير": {
        "fr": "✅ Le modèle fonctionne bien — erreur moyenne récente",
        "en": "✅ The model works well — recent average error"},
    "تطور الخطأ عبر الزمن لكل منتج": {"fr": "Évolution de l'erreur dans le temps par produit",
                                      "en": "Error trend over time by product"},
    "الفعلي مقابل المتوقع": {"fr": "Réel vs prévu",  "en": "Actual vs predicted"},
    "فعلي":               {"fr": "Réel",              "en": "Actual"},
    "متوقع":              {"fr": "Prévu",             "en": "Predicted"},
    "أكثر المنتجات خطأً": {"fr": "Produits les plus erronés", "en": "Products with the most error"},
    "متوسط الخطأ لكل منتج": {"fr": "Erreur moyenne par produit", "en": "Mean error per product"},
    "الخطأ":              {"fr": "Erreur",            "en": "Error"},
    "النموذج المستعمل":   {"fr": "Modèle utilisé",    "en": "Model used"},
    "إدخال قيمة فعلية لتصحيح التنبؤ": {"fr": "Saisir une valeur réelle pour corriger la prévision",
                                       "en": "Enter an actual value to correct the prediction"},
    "تاريخ التنبؤ":       {"fr": "Date de la prévision", "en": "Prediction date"},
    "المبيعات الفعلية":   {"fr": "Ventes réelles",    "en": "Actual sales"},
    "✅ تسجيل القيمة الفعلية": {"fr": "✅ Enregistrer la valeur réelle", "en": "✅ Save actual value"},
    "✅ تم تسجيل القيمة الفعلية لـ": {"fr": "✅ Valeur réelle enregistrée pour",
                                      "en": "✅ Actual value saved for"},
    "بتاريخ":             {"fr": "à la date du",      "en": "on"},
    "⚠️ لا يوجد تنبؤ مسجّل لهذا المنتج في هذا التاريخ": {
        "fr": "⚠️ Aucune prévision enregistrée pour ce produit à cette date",
        "en": "⚠️ No prediction recorded for this product on this date"},
})

def ensure_barcode_column():
    """إضافة عمود الباركود إذا لم يكن موجوداً"""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("ALTER TABLE products ADD COLUMN barcode TEXT")
        conn.commit()
    except sqlite3.OperationalError:
        pass
    conn.close()


def find_product_by_barcode(code):
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("SELECT id FROM products WHERE barcode=?", (str(code).strip(),))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else None


def set_barcode(pid, code):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE products SET barcode=? WHERE id=?", (str(code).strip(), pid))
    conn.commit()
    conn.close()


TR.update({
    "➕ إدخال البيانات":        {"fr": "➕ Saisie des données",   "en": "➕ Data entry"},
    "📥 مبيعات / مشتريات":      {"fr": "📥 Ventes / Achats",      "en": "📥 Sales / Purchases"},
    "🆕 منتج جديد":             {"fr": "🆕 Nouveau produit",      "en": "🆕 New product"},
    "🗑️ حذف منتج":              {"fr": "🗑️ Supprimer un produit", "en": "🗑️ Delete a product"},
    "🔖 الباركود (اختياري)":    {"fr": "🔖 Code-barres (facultatif)", "en": "🔖 Barcode (optional)"},
    "اكتب الرقم أو مرّر الماسح الضوئي ثم Enter": {
        "fr": "Saisissez le numéro ou utilisez le lecteur, puis Entrée",
        "en": "Type the number or use the scanner, then press Enter"},
    "✅ تم التعرف على المنتج":  {"fr": "✅ Produit reconnu",      "en": "✅ Product recognized"},
    "⚠️ هذا الباركود غير مرتبط بأي منتج. اختر المنتج ثم اربطه.": {
        "fr": "⚠️ Ce code-barres n'est lié à aucun produit. Choisissez le produit puis liez-le.",
        "en": "⚠️ This barcode is not linked to any product. Choose the product, then link it."},
    "🔗 ربط الباركود بهذا المنتج": {"fr": "🔗 Lier le code-barres à ce produit",
                                    "en": "🔗 Link barcode to this product"},
    "✅ تم ربط الباركود بالمنتج": {"fr": "✅ Code-barres lié au produit", "en": "✅ Barcode linked to product"},
    "كمية المبيعات":   {"fr": "Quantité vendue",   "en": "Quantity sold"},
    "كمية الشراء":     {"fr": "Quantité achetée",  "en": "Quantity purchased"},
    "💾 حفظ البيانات": {"fr": "💾 Enregistrer",    "en": "💾 Save data"},
    "✅ تم الحفظ":     {"fr": "✅ Enregistré",     "en": "✅ Saved"},
    "تم تسجيله في التعلم من الأخطاء": {"fr": "enregistré dans l'apprentissage des erreurs",
                                       "en": "recorded in error learning"},
    "لا يوجد تنبؤ مسجّل لهذا اليوم، لذلك لم يُسجَّل خطأ.": {
        "fr": "Aucune prévision enregistrée pour ce jour, donc aucune erreur n'a été calculée.",
        "en": "No prediction was recorded for this day, so no error was calculated."},
    "⚠️ الخطأ المتراكم":   {"fr": "⚠️ Erreur cumulée", "en": "⚠️ Accumulated error"},
    "مرتفع، يُنصح بإعادة التدريب.": {"fr": "élevée, réentraînement conseillé.",
                                     "en": "high, retraining is recommended."},
    "اسم المنتج":         {"fr": "Nom du produit",       "en": "Product name"},
    "السعر (د.ج)":        {"fr": "Prix (DA)",            "en": "Price (DZD)"},
    "المخزون الابتدائي":  {"fr": "Stock initial",        "en": "Initial stock"},
    "➕ إضافة المنتج":    {"fr": "➕ Ajouter le produit", "en": "➕ Add product"},
    "✅ تم إضافة المنتج": {"fr": "✅ Produit ajouté",     "en": "✅ Product added"},
    "⚠️ يرجى إدخال اسم المنتج": {"fr": "⚠️ Veuillez saisir le nom du produit",
                                 "en": "⚠️ Please enter the product name"},
    "⚠️ هذا الباركود مستعمل لمنتج آخر": {"fr": "⚠️ Ce code-barres est déjà utilisé par un autre produit",
                                         "en": "⚠️ This barcode is already used by another product"},
    "المنتج المراد حذفه": {"fr": "Produit à supprimer", "en": "Product to delete"},
    "⚠️ الحذف نهائي: يُحذف المنتج مع كل مبيعاته ومشترياته ومخزونه وسجل أخطائه.": {
        "fr": "⚠️ Suppression définitive : le produit est supprimé avec ses ventes, achats, stock et historique d'erreurs.",
        "en": "⚠️ Deletion is permanent: the product is removed with its sales, purchases, stock and error history."},
    "أؤكد أني أريد حذف هذا المنتج نهائياً": {"fr": "Je confirme vouloir supprimer ce produit définitivement",
                                             "en": "I confirm I want to delete this product permanently"},
    "🗑️ حذف المنتج":      {"fr": "🗑️ Supprimer le produit", "en": "🗑️ Delete product"},
    "✅ تم حذف المنتج":   {"fr": "✅ Produit supprimé",      "en": "✅ Product deleted"},
    "⚠️ ضع علامة التأكيد أولاً": {"fr": "⚠️ Cochez d'abord la confirmation",
                                  "en": "⚠️ Tick the confirmation first"},
})


def to_excel_bytes(data, sheet_name="Sheet1", total_cols=()):
    """تحويل جدول إلى ملف Excel منظم"""
    from io import BytesIO
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    sheet_name = sheet_name[:31]
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        data.to_excel(writer, index=False, sheet_name=sheet_name)
        ws = writer.sheets[sheet_name]
        ws.sheet_view.rightToLeft = (st.session_state.get("lang", "ar") == "ar")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        center = Alignment(horizontal="center", vertical="center")
        thin   = Side(style="thin", color="D1D5DB")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        # صف العناوين
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="1E3A8A")
            c.alignment = center
            c.border = border

        # تلوين الأولوية + تنسيق الأرقام
        fills = {"🔴": "FEE2E2", "🟡": "FEF9C3", "🟠": "FFEDD5", "🟢": "DCFCE7"}
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = center
                c.border = border
                if isinstance(c.value, float):
                    c.number_format = "#,##0.0"
                elif isinstance(c.value, int):
                    c.number_format = "#,##0"
                elif isinstance(c.value, str) and c.value[:1] in fills:
                    c.fill = PatternFill("solid", fgColor=fills[c.value[:1]])

        # عرض الأعمدة
        for i, col in enumerate(data.columns, start=1):
            longest = max([len(str(col))] + [len(str(v)) for v in data.iloc[:, i-1]])
            ws.column_dimensions[get_column_letter(i)].width = min(longest + 4, 40)

        # صف المجموع
        if total_cols:
            last = ws.max_row
            tot  = last + 1
            ws.cell(row=tot, column=1, value=tr("المجموع"))
            for i, col in enumerate(data.columns, start=1):
                if col in total_cols:
                    L = get_column_letter(i)
                    ws.cell(row=tot, column=i, value=f"=SUM({L}2:{L}{last})")
            for c in ws[tot]:
                c.font = Font(bold=True)
                c.fill = PatternFill("solid", fgColor="E5E7EB")
                c.alignment = center
                c.border = border
                c.number_format = "#,##0"
    return buf.getvalue()



def page_header(title, subtitle=""):
    c1, c2 = st.columns([1, 6])
    with c1:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=90)
    with c2:
        st.markdown(f"## {title}")
        if subtitle: st.caption(subtitle)
    st.markdown("---")


# ==============================
# تهيئة
# ==============================
with st.spinner("🔄 جارٍ تهيئة النظام وتدريب النماذج..."):
    model, model_name, all_results, metrics_df = initialize()

df, products = load_data()
CAT_BACK = {tr(c): c for c in products["category"].unique()}   # للرجوع إلى العربية عند الحفظ
df = df.assign(name=df["name"].map(tr), category=df["category"].map(tr),
               month_ar=df["month_ar"].map(tr))
products = products.assign(name=products["name"].map(tr), category=products["category"].map(tr))
needs_retrain, recent_mae = should_retrain(threshold_mae=6.0)

# ==============================
# Sidebar
# ==============================
with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, use_container_width=True)
    st.markdown(
        "<p style='text-align:center;font-size:11px;color:#1E3A8A;"
        "margin:0 0 12px'>An AI platform for inventory management "
        "and sales forecasting using machine learning and deep learning.</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align:center;font-size:16px;font-weight:700;"
        "color:#F1F5F9;margin:4px 0 0'>Khoukha Stock</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    lang_name = st.selectbox("🌐 Langue / Language / اللغة", list(LANGS.keys()), key="lang_name")
    st.session_state["lang"] = LANGS[lang_name]
    if st.session_state["lang"] != "ar":
        st.markdown("<style>* { direction: ltr !important; }</style>",
                    unsafe_allow_html=True)

    page = st.radio(
        "page",
        PAGES,
        format_func=lambda p: PAGE_LABELS[p][st.session_state["lang"]],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(f"**{tr('⚙️ إعدادات')}**")
    safety_stock = st.slider(tr("هامش الأمان"), 10, 100, 30)
    overstock_thr = st.slider(tr("حد التراكم"), 100, 300, 180)
    lead_time = st.slider(tr("وقت التوريد (أيام)"), 1, 7, 2)
    st.markdown("---")

    # معلومات النموذج الحالي
    st.markdown(f"**{tr('🤖 النموذج الحالي')}**")
    st.markdown(f"<span class='model-badge' style='background:#EFF6FF;color:#1E40AF'>"
                f"✅ {model_name}</span>", unsafe_allow_html=True)

    if "XGBoost" in all_results:
        st.metric("MAE", f"{all_results.get(model_name,{}).get('mae',0):.2f}")
        st.metric("R²",  f"{all_results.get(model_name,{}).get('r2',0):.4f}")

    if needs_retrain:
        st.warning(f"{tr('⚠️ خطأ متراكم')}: {recent_mae:.1f}\n{tr('يُنصح بإعادة التدريب')}")
        if st.button(tr("🔄 إعادة تدريب الآن")):
            with st.spinner(tr("جارٍ إعادة التدريب...")):
                all_results, model_name, model = retrain_models()
            st.success(tr("✅ تم إعادة التدريب!"))
            st.rerun()

    st.markdown("---")
    st.caption("v2.0 — ML + LSTM + SVM")


# ==============================
# 🏠 الرئيسية
# ==============================
if page == "🏠 الرئيسية":
    if page == "🏠 الرئيسية":
        page_header(
            "🏪 Khoukha Stock",
            f"{tr('آخر تحديث')}: {df['date'].max().strftime('%Y-%m-%d')} | "
            f"{df['product_id'].nunique()} {tr('منتج')} | {df['date'].nunique()} {tr('يوم')} | "
            f"{tr('النموذج')}: {model_name}"
        )

        if needs_retrain:
            alert(f"{tr('⚠️ النموذج يحتاج إعادة تدريب — متوسط الخطأ الأخير')}: {recent_mae:.1f}", "orange")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card(tr("إجمالي المبيعات"), f"{df['sales'].sum():,.0f}", tr("وحدة 2024"), "blue")
        with c2:
            kpi_card(tr("إجمالي الإيرادات"), f"{df['revenue'].sum() / 1e6:.2f}M", tr("د.ج 2024"), "green")
        with c3:
            kpi_card(tr("أيام نفاذ المخزون"), f"{df['is_stockout'].sum():,}", tr("يوم × منتج"), "red")
        with c4:
            kpi_card(tr("أيام تراكم المخزون"), f"{df['is_overstock'].sum():,}", tr("يوم × منتج"), "orange")

        st.markdown(f'<p class="section-title">{tr("📈 تطور المبيعات اليومية")}</p>', unsafe_allow_html=True)
        daily = df.groupby("date")["sales"].sum().reset_index()
        fig = px.area(daily, x="date", y="sales", color_discrete_sequence=["#2563EB"],
                      labels={"date": tr("التاريخ"), "sales": tr("المبيعات")})
        fig.update_layout(**PLOT_CFG, height=300)
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<p class="section-title">{tr("🏆 أفضل 10 منتجات")}</p>', unsafe_allow_html=True)
            top10 = df.groupby("name")["sales"].sum().nlargest(10).reset_index()
            fig2 = px.bar(top10, x="sales", y="name", orientation="h",
                          color_discrete_sequence=["#2563EB"],
                          labels={"sales": tr("المبيعات"), "name": tr("المنتج")})
            fig2.update_layout(**PLOT_CFG, height=360)
            st.plotly_chart(fig2, use_container_width=True)

        with c2:
            st.markdown(f'<p class="section-title">{tr("📦 الإيرادات حسب الفئة")}</p>', unsafe_allow_html=True)
            cat = df.groupby("category")["revenue"].sum().reset_index()
            fig3 = px.pie(cat, values="revenue", names="category",
                          color_discrete_sequence=px.colors.qualitative.Set2)
            fig3.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=360)
            st.plotly_chart(fig3, use_container_width=True)

        st.markdown(f'<p class="section-title">{tr("🚨 تنبيهات المخزون")}</p>', unsafe_allow_html=True)
        latest = df.sort_values("date").groupby("product_id").last().reset_index()
        found = False
        for _, r in latest[latest["stock"] < safety_stock].iterrows():
            alert(f"⚠️ {r['name']} — {tr('مخزون منخفض')}: {int(r['stock'])} {tr('وحدة')}", "red");
            found = True
        for _, r in latest[latest["stock"] > overstock_thr].iterrows():
            alert(f"📦 {r['name']} — {tr('تراكم')}: {int(r['stock'])} {tr('وحدة')}", "orange");
            found = True
        if not found:
            alert(tr("✅ جميع المنتجات في حالة آمنة"), "green")
# ==============================
# 📊 التحليل الاستكشافي
# ==============================
elif page == "📊 التحليل الاستكشافي":
    page_header(tr("📊 التحليل الاستكشافي"))
    tab1, tab2, tab3 = st.tabs([tr("📅 زمني"), tr("📦 مخزون"), tr("🗂️ فئات")])

    with tab1:
        view = st.selectbox(tr("عرض حسب"), ["يومي","أسبوعي","شهري"], format_func=tr)
        if view == "يومي":
            data = df.groupby("date")["sales"].sum().reset_index(); xc,yc="date","sales"
        elif view == "أسبوعي":
            df["week_start"] = df["date"].dt.to_period("W").apply(lambda x: x.start_time)
            data = df.groupby("week_start")["sales"].sum().reset_index(); xc,yc="week_start","sales"
        else:
            data = df.groupby(["month","month_ar"])["sales"].sum().reset_index().sort_values("month")
            xc,yc="month_ar","sales"
        x_title = tr("الشهر") if xc == "month_ar" else tr("التاريخ")
        fig_v = px.bar(data, x=xc, y=yc, color_discrete_sequence=["#2563EB"],
                       labels={xc: x_title, yc: tr("المبيعات")})
        fig_v.update_layout(**PLOT_CFG, height=400)
        st.plotly_chart(fig_v, use_container_width=True)

        DAYS_AR = ["الاثنين","الثلاثاء","الأربعاء","الخميس","الجمعة","السبت","الأحد"]
        weekly  = df.groupby("dayofweek")["sales"].mean().reset_index()
        weekly["day_ar"] = weekly["dayofweek"].apply(lambda x: tr(DAYS_AR[x]))
        fig_w = px.bar(weekly, x="day_ar", y="sales", color_discrete_sequence=["#16A34A"],
                       title=tr("متوسط المبيعات حسب يوم الأسبوع"),
                       labels={"day_ar": "", "sales": tr("المبيعات")})
        fig_w.update_layout(**PLOT_CFG, height=320)
        st.plotly_chart(fig_w, use_container_width=True)

    with tab2:
        mb = df.groupby(["month","month_ar"]).agg(
            stockout_days  = ("is_stockout",  "sum"),
            overstock_days = ("is_overstock", "sum"),
        ).reset_index().sort_values("month")
        c1,c2 = st.columns(2)
        with c1:
            fig_so = px.bar(mb, x="month_ar", y="stockout_days",
                            title=tr("أيام نفاذ المخزون شهرياً"),
                            color_discrete_sequence=["#DC2626"],
                            labels={"month_ar": tr("الشهر"), "stockout_days": tr("أيام نفاذ المخزون")})
            fig_so.update_layout(**PLOT_CFG, height=350)
            st.plotly_chart(fig_so, use_container_width=True)
        with c2:
            fig_ov = px.bar(mb, x="month_ar", y="overstock_days",
                            title=tr("أيام تراكم المخزون شهرياً"),
                            color_discrete_sequence=["#D97706"],
                            labels={"month_ar": tr("الشهر"), "overstock_days": tr("أيام تراكم المخزون")})
            fig_ov.update_layout(**PLOT_CFG, height=350)
            st.plotly_chart(fig_ov, use_container_width=True)

        sel = st.selectbox(tr("تطور المخزون لمنتج محدد"), products["name"].tolist(), key="eda_p")
        pid = int(products[products["name"]==sel]["id"].values[0])
        ds  = df[df["product_id"]==pid]
        fig_stk = go.Figure()
        fig_stk.add_trace(go.Scatter(x=ds["date"],y=ds["stock"],fill="tozeroy",
                                     name=tr("المخزون"),line=dict(color="#2563EB",width=2)))
        fig_stk.add_trace(go.Scatter(x=ds["date"],y=ds["sales"],
                                     name=tr("المبيعات"),line=dict(color="#DC2626",width=1.5)))
        fig_stk.add_hline(y=safety_stock,line_dash="dash",line_color="#6B7280",
                          annotation_text=f"{tr('هامش الأمان')} ({safety_stock})")
        fig_stk.update_layout(**PLOT_CFG, height=380)
        st.plotly_chart(fig_stk, use_container_width=True)

    with tab3:
        cd = df.groupby("category").agg(
            revenue=("revenue","sum"),stockout=("is_stockout","sum")).reset_index()
        fig_c = px.bar(cd, x="category", y="revenue", color="stockout",
                       title=tr("الإيراد وأيام النفاذ حسب الفئة"),
                       color_continuous_scale="Reds",
                       labels={"revenue": tr("الإيراد"), "stockout": tr("أيام النفاذ"),
                               "category": tr("الفئة")})
        fig_c.update_layout(**PLOT_CFG, height=420)
        st.plotly_chart(fig_c, use_container_width=True)


# ==============================
# 🔮 التنبؤ بالمبيعات
# ==============================
elif page == "🔮 التنبؤ بالمبيعات":
    page_header(tr("🔮 التنبؤ بالمبيعات"),
                f"{tr('النموذج المستخدم')}: {model_name} | {tr('مع تصحيح الأخطاء التكيفي')}")

    sel = st.selectbox(tr("اختر منتجاً"), products["name"].tolist())
    pid = int(products[products["name"]==sel]["id"].values[0])
    preds, last_stock, last_date, corr = adaptive_predict(df, pid, model, model_name, safety_stock)

    tf  = sum(preds); avd = np.mean(preds); gap = last_stock - tf

    if gap < 0:                    status,slevel = "🔴 خطر نفاذ","red"
    elif last_stock>overstock_thr: status,slevel = "🟠 تراكم","orange"
    elif gap < safety_stock:       status,slevel = "🟡 تحذير","yellow"
    else:                          status,slevel = "🟢 آمن","green"

    if corr != 0:
        alert(f"{tr('🧠 تصحيح الخطأ التكيفي مُطبَّق')}: {corr:+.1f} {tr('وحدة/يوم')} {tr('(بناءً على الأخطاء السابقة)')}", "blue")

    alert(f"{tr(status)} — {tr('المخزون')}: {int(last_stock)} | {tr('التوقع')}: {tf:.1f} | {tr('الفجوة')}: {gap:.1f}", slevel)

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card(tr("المخزون الحالي"), f"{int(last_stock)}", tr("وحدة"),       "blue")
    with c2: kpi_card(tr("إجمالي التوقع"),  f"{tf:.1f}",         tr("7 أيام"),      "green" if gap>0 else "red")
    with c3: kpi_card(tr("متوسط يومي"),     f"{avd:.1f}",        tr("وحدة/يوم"),    "blue")
    with c4: kpi_card(tr("تصحيح الخطأ"),    f"{corr:+.1f}",      tr("وحدة تكيفي"),  "purple")

    days  = [(last_date+pd.Timedelta(days=i+1)).strftime("%a %d/%m") for i in range(7)]
    fig_f = go.Figure()
    fig_f.add_trace(go.Bar(
        x=days, y=preds,
        marker_color=["#DC2626" if p>last_stock/7 else "#2563EB" for p in preds],
        text=[f"{p:.1f}" for p in preds], textposition="outside", name=tr("التوقع")
    ))
    fig_f.add_hline(y=last_stock/7, line_dash="dot", line_color="#16A34A",
                    annotation_text=tr("المخزون ÷ 7"))
    fig_f.update_layout(**PLOT_CFG, title=f"{tr('التوقع اليومي')} — {sel} ({model_name})", height=380)
    st.plotly_chart(fig_f, use_container_width=True)

    st.markdown(f'<p class="section-title">{tr("مقارنة جميع المنتجات")}</p>', unsafe_allow_html=True)
    with st.spinner(tr("جارٍ الحساب...")):
        all_df = build_all_forecasts(df, products, model, model_name, safety_stock, overstock_thr)

    all_s = all_df.sort_values("الفجوة")
    fig_all = go.Figure()
    fig_all.add_trace(go.Bar(name=tr("المخزون"), x=all_s["المنتج"], y=all_s["المخزون"],
                             marker_color="#2563EB", opacity=0.8))
    fig_all.add_trace(go.Bar(name=tr("التوقع 7 أيام"), x=all_s["المنتج"], y=all_s["التوقع"],
                             marker_color="#DC2626", opacity=0.8))
    fig_all.update_layout(**PLOT_CFG, barmode="group", xaxis_tickangle=-45, height=460,
                          legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig_all, use_container_width=True)

    days_lbl = [f"{tr('ي')}{i}" for i in range(1, 8)]
    n_cols   = 5
    n_rows   = int(np.ceil(len(all_df)/n_cols))
    fig_grid = make_subplots(rows=n_rows, cols=n_cols,
                             subplot_titles=list(all_df["المنتج"]))
    for idx, row in all_df.reset_index(drop=True).iterrows():
        r = idx//n_cols+1; c = idx%n_cols+1
        color = COLOR_MAP.get(row["الحالة"],"#6B7280")
        fig_grid.add_trace(
            go.Scatter(x=days_lbl, y=row["preds"], mode="lines+markers",
                       line=dict(color=color,width=2), marker=dict(size=5),
                       showlegend=False),
            row=r, col=c
        )
    fig_grid.update_layout(height=n_rows*200, paper_bgcolor="white",
                           plot_bgcolor="white", margin=dict(t=60,b=20,l=20,r=20))
    st.plotly_chart(fig_grid, use_container_width=True)

    show = all_s[["المنتج","الفئة","المخزون","التوقع","متوسط يومي",
                  "تصحيح الخطأ","الفجوة","الحالة"]].copy()
    show["الحالة"] = show["الحالة"].map(tr)
    show = show.rename(columns=tr)
    st.dataframe(show, use_container_width=True, hide_index=True)

# ==============================
# 🛒 قرار الشراء
# ==============================
elif page == "🛒 قرار الشراء":
    page_header(tr("🛒 قرار الشراء الذكي"))

    with st.spinner(tr("جارٍ الحساب...")):
        all_df = build_all_forecasts(df, products, model, model_name, safety_stock, overstock_thr)

    decisions = []
    for _, row in all_df.iterrows():
        s=row["المخزون"]; tf=row["التوقع"]; avd=row["متوسط يومي"]; price=row["السعر"]
        qty  = max(0, round(tf + safety_stock + avd*lead_time - s))
        cost = round(qty*price, 2)
        lost = round(max(0, tf-s)*price, 2)
        hold = round(max(0, s-tf-safety_stock)*price*0.02, 2)
        if s < avd*lead_time:  pri = "🔴 عاجل جداً"
        elif qty > 0:           pri = "🟡 مطلوب"
        elif s > overstock_thr: pri = "🟠 تراكم"
        else:                   pri = "🟢 آمن"
        decisions.append({
            "المنتج":row["المنتج"],"الفئة":row["الفئة"],"السعر":price,
            "المخزون":s,"التوقع":tf,"الكمية للطلب":int(qty),
            "التكلفة":cost,"خسارة النفاذ":lost,"تكلفة التراكم":hold,"الأولوية":pri,
        })

    dec = pd.DataFrame(decisions)
    dec["_s"] = dec["الأولوية"].map({"🔴 عاجل جداً":0,"🟡 مطلوب":1,"🟠 تراكم":2,"🟢 آمن":3})
    dec = dec.sort_values(["_s","التكلفة"],ascending=[True,False]).drop(columns="_s")

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card(tr("إجمالي الطلبات"), f"{dec['الكمية للطلب'].sum():,}",  tr("وحدة"), "blue")
    with c2: kpi_card(tr("إجمالي التكلفة"), f"{dec['التكلفة'].sum():,.0f}",     tr("د.ج"),  "orange")
    with c3: kpi_card(tr("خسائر النفاذ"),   f"{dec['خسارة النفاذ'].sum():,.0f}", tr("د.ج"),  "red")
    with c4: kpi_card(tr("منتجات عاجلة"),   f"{(dec['الأولوية']=='🔴 عاجل جداً').sum()}", tr("منتج"), "red")

    fp = st.multiselect(tr("فلترة حسب الأولوية"), dec["الأولوية"].unique().tolist(),
                        default=dec["الأولوية"].unique().tolist(), format_func=tr)
    shown = dec[dec["الأولوية"].isin(fp)].copy()
    shown["الأولوية"] = shown["الأولوية"].map(tr)
    st.dataframe(shown.rename(columns=tr), use_container_width=True, hide_index=True)

    COLOR_PRI = {"🔴 عاجل جداً":"#DC2626","🟡 مطلوب":"#CA8A04",
                 "🟠 تراكم":"#D97706","🟢 آمن":"#16A34A"}
    oo = dec[dec["الكمية للطلب"]>0].sort_values("الكمية للطلب")
    fig_d = go.Figure(go.Bar(
        x=oo["الكمية للطلب"],y=oo["المنتج"],orientation="h",
        marker_color=[COLOR_PRI.get(p,"#6B7280") for p in oo["الأولوية"]],
        text=oo["الكمية للطلب"],textposition="outside"
    ))
    fig_d.update_layout(**PLOT_CFG,title=tr("الكمية المطلوب طلبها"),height=520)
    st.plotly_chart(fig_d, use_container_width=True)

    out = dec.copy()
    out["الأولوية"] = out["الأولوية"].map(tr)
    out = out.rename(columns=tr)
    xls = to_excel_bytes(
        out,
        sheet_name=tr("جدول قرارات الشراء"),
        total_cols=[tr("الكمية للطلب"), tr("التكلفة"), tr("خسارة النفاذ"), tr("تكلفة التراكم")]
    )
    st.download_button(
        tr("⬇️ تحميل جدول القرارات Excel"),
        xls,
        "purchase_decisions.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# ==============================
# 📋 التقرير الشهري
# ==============================
elif page == "📋 التقرير الشهري":
    page_header(tr("📋 التقرير الشهري"))
    m = build_monthly(df, overstock_thr)

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card(tr("إجمالي المبيعات"),      f"{m['total_sales'].sum():,.0f}",       tr("وحدة"), "blue")
    with c2: kpi_card(tr("إجمالي الإيرادات"),     f"{m['total_revenue'].sum()/1e6:.2f}M", tr("د.ج"),  "green")
    with c3: kpi_card(tr("إجمالي خسارة النفاذ"),  f"{m['lost_revenue'].sum():,.0f}",      tr("د.ج"),  "red")
    with c4: kpi_card(tr("إجمالي تكلفة التراكم"), f"{m['holding_cost'].sum():,.0f}",      tr("د.ج"),  "orange")

    fig1 = make_subplots(specs=[[{"secondary_y":True}]])
    fig1.add_trace(go.Bar(x=m["month_ar"],y=m["total_sales"],name=tr("المبيعات"),
                          marker_color="#2563EB",opacity=0.8), secondary_y=False)
    fig1.add_trace(go.Scatter(x=m["month_ar"],y=m["avg_stock"],name=tr("متوسط المخزون"),
                              line=dict(color="#16A34A",width=3),mode="lines+markers"),
                   secondary_y=True)
    fig1.update_layout(**PLOT_CFG,title=tr("تطور المبيعات والمخزون شهرياً"),height=400)
    fig1.update_yaxes(title_text=tr("المبيعات"),secondary_y=False)
    fig1.update_yaxes(title_text=tr("المخزون"), secondary_y=True)
    st.plotly_chart(fig1, use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=m["month_ar"],y=m["stockout_days"],
                              name=tr("أيام النفاذ"),marker_color="#DC2626"))
        fig2.add_trace(go.Bar(x=m["month_ar"],y=m["overstock_days"],
                              name=tr("أيام التراكم"),marker_color="#D97706"))
        fig2.update_layout(**PLOT_CFG,barmode="group",
                           title=tr("أيام النفاذ والتراكم شهرياً"),height=380)
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(x=m["month_ar"],y=m["total_revenue"]/1e3,
                              name=tr("الإيراد"),marker_color="#2563EB",opacity=0.8))
        fig3.add_trace(go.Bar(x=m["month_ar"],y=m["net_profit"]/1e3,
                              name=tr("صافي الربح"),marker_color="#16A34A",opacity=0.8))
        fig3.add_trace(go.Bar(x=m["month_ar"],y=m["total_loss"]/1e3,
                              name=tr("الخسائر"),marker_color="#DC2626",opacity=0.8))
        fig3.update_layout(**PLOT_CFG,barmode="group",
                           title=tr("الإيراد / الربح / الخسائر (×1000)"),height=380)
        st.plotly_chart(fig3, use_container_width=True)

    fig5 = go.Figure(go.Bar(
        x=m["month_ar"],y=m["profit_pct"],
        marker_color=["#16A34A" if v>=0 else "#DC2626" for v in m["profit_pct"]],
        text=m["profit_pct"].apply(lambda x: f"{x:.1f}%"),textposition="outside"
    ))
    fig5.update_layout(**PLOT_CFG,title=tr("هامش الربح الشهري %"),height=320)
    st.plotly_chart(fig5, use_container_width=True)

    tbl = m[["month_ar","total_sales","avg_stock","stockout_days","overstock_days",
             "total_revenue","lost_revenue","holding_cost","net_profit","profit_pct"]].copy()
    tbl.columns = [tr(c) for c in ["الشهر","المبيعات","متوسط المخزون","أيام النفاذ","أيام التراكم",
                                   "الإيراد","خسارة النفاذ","تكلفة التراكم","صافي الربح","هامش الربح%"]]
    st.dataframe(tbl.style.format({
        tr("المبيعات"):"{:,.0f}", tr("متوسط المخزون"):"{:.1f}", tr("الإيراد"):"{:,.0f}",
        tr("خسارة النفاذ"):"{:,.0f}", tr("تكلفة التراكم"):"{:,.0f}",
        tr("صافي الربح"):"{:,.0f}", tr("هامش الربح%"):"{:.1f}%",
    }), use_container_width=True, hide_index=True)

    xls2 = to_excel_bytes(
        tbl,
        sheet_name=tr("التقرير الشهري"),
        total_cols=[tr("المبيعات"), tr("أيام النفاذ"), tr("أيام التراكم"), tr("الإيراد"),
                    tr("خسارة النفاذ"), tr("تكلفة التراكم"), tr("صافي الربح")]
    )
    st.download_button(
        tr("⬇️ تحميل التقرير Excel"),
        xls2,
        "monthly_report.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
# ==============================
# 🧠 أداء النماذج
# ==============================
elif page == "🧠 أداء النماذج":
    page_header(tr("🧠 أداء النماذج"), tr("مقارنة بين ML + Deep Learning + SVM"))

    st.markdown(f'<p class="section-title">{tr("مقارنة النماذج")}</p>', unsafe_allow_html=True)

    def highlight_best(s):
        is_min = s == s.min()
        return ["background-color:#D1FAE5;font-weight:bold" if v else "" for v in is_min]

    display_metrics = metrics_df.copy()
    if "النموذج" in display_metrics.columns:
        display_metrics = display_metrics.set_index("النموذج")
    display_metrics.index.name = tr("النموذج")

    st.dataframe(
        display_metrics.style
        .apply(highlight_best, subset=["MAE","RMSE"])
        .format({"MAE":"{:.3f}","RMSE":"{:.3f}","R²":"{:.4f}"}),
        use_container_width=True
    )

    alert(f"{tr('✅ النموذج المختار')}: {model_name} {tr('(أقل MAE)')}", "green")

    fig_cmp = go.Figure()
    colors_cmp = ["#16A34A" if n==model_name else "#2563EB"
                  for n in metrics_df["النموذج"]]
    fig_cmp.add_trace(go.Bar(
        x=metrics_df["النموذج"], y=metrics_df["MAE"],
        marker_color=colors_cmp,
        text=metrics_df["MAE"].apply(lambda x: f"{x:.3f}"),
        textposition="outside"
    ))
    fig_cmp.update_layout(**PLOT_CFG,
                          title=tr("مقارنة MAE بين النماذج (أقل = أفضل)"),
                          xaxis_title=tr("النموذج"), yaxis_title="MAE", height=400)
    st.plotly_chart(fig_cmp, use_container_width=True)

    fig_r2 = go.Figure()
    fig_r2.add_trace(go.Bar(
        x=metrics_df["النموذج"], y=metrics_df["R²"],
        marker_color=["#16A34A" if n==model_name else "#7C3AED"
                      for n in metrics_df["النموذج"]],
        text=metrics_df["R²"].apply(lambda x: f"{x:.4f}"),
        textposition="outside"
    ))
    fig_r2.update_layout(**PLOT_CFG,
                         title=tr("مقارنة R² بين النماذج (أعلى = أفضل)"),
                         xaxis_title=tr("النموذج"), yaxis_title="R²", height=400)
    st.plotly_chart(fig_r2, use_container_width=True)

    st.markdown(f'<p class="section-title">{tr("سجل إصدارات النموذج")}</p>', unsafe_allow_html=True)
    conn = sqlite3.connect(DB_PATH)
    versions = pd.read_sql("SELECT * FROM model_versions ORDER BY id DESC", conn)
    conn.close()
    if len(versions) > 0:
        v = versions[["version","mae","rmse","r2","n_samples","notes","trained_at"]].copy()
        v["notes"] = v["notes"].str.replace("أفضل نموذج", tr("أفضل نموذج"), regex=False)
        v.columns = [tr("الإصدار"), "MAE", "RMSE", "R²", tr("عدد العينات"),
                     tr("ملاحظات"), tr("تاريخ التدريب")]
        st.dataframe(v, use_container_width=True, hide_index=True)
    else:
        alert(tr("لا توجد إصدارات مسجّلة بعد"), "blue")

    st.markdown(f'<p class="section-title">{tr("إعادة تدريب يدوي")}</p>', unsafe_allow_html=True)
    if st.button(tr("🔄 إعادة تدريب جميع النماذج من الصفر")):
        with st.spinner(tr("جارٍ إعادة التدريب...")):
            new_results, new_name, new_model = retrain_models()
        st.success(f"{tr('✅ تم إعادة التدريب! أفضل نموذج')}: {new_name}")
        st.rerun()

# ==============================
# ⚡ التعلم من الأخطاء
# ==============================
elif page == "⚡ التعلم من الأخطاء":
    page_header(tr("⚡ نظام التعلم من الأخطاء"),
                tr("تتبع التنبؤات والأخطاء وإعادة التدريب التكيفي"))

    df_log = get_error_analysis()
    if len(df_log) > 0:
        df_log["name"] = df_log["name"].map(tr)

    flash_err = st.session_state.pop("flash_err", None)
    if flash_err:
        alert(*flash_err)

    if len(df_log) == 0:
        alert(tr("لا توجد بيانات أخطاء بعد. قم بإدخال بيانات فعلية لمقارنتها بالتنبؤات."), "blue")
    else:
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi_card(tr("متوسط الخطأ (MAE)"), f"{df_log['error'].mean():.2f}", tr("وحدة"), "orange")
        with c2: kpi_card(tr("أكبر خطأ"),          f"{df_log['error'].max():.2f}",  tr("وحدة"), "red")
        with c3: kpi_card(tr("أصغر خطأ"),          f"{df_log['error'].min():.2f}",  tr("وحدة"), "green")
        with c4: kpi_card(tr("عدد التنبؤات"),       f"{len(df_log)}",               tr("سجل"),  "blue")

        if needs_retrain:
            alert(f"{tr('⚠️ الخطأ الأخير')} ({recent_mae:.1f}) {tr('تجاوز الحد. يُنصح بإعادة التدريب!')}", "orange")
        else:
            alert(f"{tr('✅ النموذج يعمل بشكل جيد — متوسط الخطأ الأخير')}: {recent_mae:.1f}", "green")

        fig_err = px.line(df_log, x="date", y="error", color="name",
                          title=tr("تطور الخطأ عبر الزمن لكل منتج"),
                          labels={"date": tr("التاريخ"), "error": tr("الخطأ"), "name": tr("المنتج")})
        fig_err.update_layout(**PLOT_CFG, height=400)
        st.plotly_chart(fig_err, use_container_width=True)

        fig_av = go.Figure()
        fig_av.add_trace(go.Scatter(x=df_log["date"], y=df_log["actual"],
                                    mode="markers", name=tr("فعلي"),
                                    marker=dict(color="#16A34A", size=8)))
        fig_av.add_trace(go.Scatter(x=df_log["date"], y=df_log["predicted"],
                                    mode="markers", name=tr("متوقع"),
                                    marker=dict(color="#2563EB", size=6, symbol="x")))
        fig_av.update_layout(**PLOT_CFG, title=tr("الفعلي مقابل المتوقع"), height=380)
        st.plotly_chart(fig_av, use_container_width=True)

        st.markdown(f'<p class="section-title">{tr("أكثر المنتجات خطأً")}</p>', unsafe_allow_html=True)
        prod_err = df_log.groupby("name")["error"].mean().sort_values(ascending=False).reset_index()
        fig_pe   = px.bar(prod_err, x="error", y="name", orientation="h",
                          color_discrete_sequence=["#DC2626"],
                          title=tr("متوسط الخطأ لكل منتج"),
                          labels={"error": tr("الخطأ"), "name": tr("المنتج")})
        fig_pe.update_layout(**PLOT_CFG, height=450)
        st.plotly_chart(fig_pe, use_container_width=True)

        log_show = df_log[["name","date","predicted","actual","error","model_used"]].copy()
        log_show.columns = [tr("المنتج"), tr("التاريخ"), tr("متوقع"), tr("فعلي"),
                            tr("الخطأ"), tr("النموذج المستعمل")]
        st.dataframe(log_show, use_container_width=True, hide_index=True)

    st.markdown(f'<p class="section-title">{tr("إدخال قيمة فعلية لتصحيح التنبؤ")}</p>',
                unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1:
        sel_p2 = st.selectbox(tr("المنتج"), products["name"].tolist(), key="err_p")
        pid2   = int(products[products["name"]==sel_p2]["id"].values[0])
    with c2:
        err_date = st.date_input(tr("تاريخ التنبؤ"), key="err_d")
    with c3:
        actual_val = st.number_input(tr("المبيعات الفعلية"), min_value=0, value=0, key="err_v")

    if st.button(tr("✅ تسجيل القيمة الفعلية")):
        res = update_actual_and_error(pid2, err_date, actual_val)
        if res:
            st.session_state["flash_err"] = (
                f"{tr('✅ تم تسجيل القيمة الفعلية لـ')} {sel_p2} {tr('بتاريخ')} {err_date} — "
                f"{tr('متوقع')}: {res[0]:.1f} | {tr('فعلي')}: {int(actual_val)} | {tr('الخطأ')}: {res[1]:.1f}",
                "green")
        else:
            st.session_state["flash_err"] = (
                tr("⚠️ لا يوجد تنبؤ مسجّل لهذا المنتج في هذا التاريخ"), "orange")
        st.rerun()

# ==============================
# ➕ إدخال بيانات
# ==============================
elif page == "➕ إدخال بيانات":
    page_header(tr("➕ إدخال البيانات"))
    ensure_barcode_column()

    flash = st.session_state.pop("flash", None)
    if flash:
        alert(*flash)

    tab1, tab2, tab3 = st.tabs([tr("📥 مبيعات / مشتريات"), tr("🆕 منتج جديد"), tr("🗑️ حذف منتج")])

    # ---------- 1) مبيعات ومشتريات (مع الباركود) ----------
    with tab1:
        code = st.text_input(tr("🔖 الباركود (اختياري)"), key="bc_in",
                             help=tr("اكتب الرقم أو مرّر الماسح الضوئي ثم Enter"))
        found_pid = find_product_by_barcode(code) if code.strip() else None

        if found_pid is not None and (products["id"] == found_pid).any():
            sel_p = products[products["id"] == found_pid]["name"].values[0]
            alert(f"{tr('✅ تم التعرف على المنتج')}: {sel_p}", "green")
        else:
            sel_p = st.selectbox(tr("المنتج"), products["name"].tolist(), key="ip")
            if code.strip():
                alert(tr("⚠️ هذا الباركود غير مرتبط بأي منتج. اختر المنتج ثم اربطه."), "yellow")
                if st.button(tr("🔗 ربط الباركود بهذا المنتج")):
                    pid_link = int(products[products["name"] == sel_p]["id"].values[0])
                    set_barcode(pid_link, code)
                    st.cache_data.clear()
                    st.session_state["flash"] = (f"{tr('✅ تم ربط الباركود بالمنتج')}: {sel_p}", "green")
                    st.rerun()

        c1, c2, c3 = st.columns(3)
        with c1: inp_d = st.date_input(tr("التاريخ"), value=date.today(), key="id_")
        with c2: inp_s = st.number_input(tr("كمية المبيعات"), min_value=0, value=0, key="is_")
        with c3: inp_p = st.number_input(tr("كمية الشراء"),   min_value=0, value=0, key="iq_")

        if st.button(tr("💾 حفظ البيانات")):
            pid2 = int(products[products["name"] == sel_p]["id"].values[0])
            # نتأكد أن التنبؤ مسجّل قبل الحفظ ليتم الربط
            try:
                adaptive_predict(df, pid2, model, model_name, safety_stock)
            except Exception:
                pass
            save_day(pid2, inp_d, int(inp_s), int(inp_p))
            res = update_actual_and_error(pid2, inp_d, int(inp_s))
            st.cache_data.clear()

            if res:
                msg = (f"{tr('✅ تم الحفظ')} — {tr('متوقع')}: {res[0]:.1f} | "
                       f"{tr('فعلي')}: {int(inp_s)} | {tr('الخطأ')}: {res[1]:.1f} — "
                       f"{tr('تم تسجيله في التعلم من الأخطاء')}")
                level = "green"
            else:
                msg = f"{tr('✅ تم الحفظ')}. {tr('لا يوجد تنبؤ مسجّل لهذا اليوم، لذلك لم يُسجَّل خطأ.')}"
                level = "green"

            needs_r, curr_mae = should_retrain(threshold_mae=6.0)
            if needs_r:
                msg += f" {tr('⚠️ الخطأ المتراكم')} ({curr_mae:.1f}) {tr('مرتفع، يُنصح بإعادة التدريب.')}"
                level = "orange"
            st.session_state["flash"] = (msg, level)
            st.rerun()

    # ---------- 2) منتج جديد ----------
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            nn = st.text_input(tr("اسم المنتج"), key="nn")
            nc = st.selectbox(tr("الفئة"), products["category"].unique().tolist(), key="nc")
            nb = st.text_input(tr("🔖 الباركود (اختياري)"), key="nb")
        with c2:
            np_ = st.number_input(tr("السعر (د.ج)"),       min_value=0.0, value=100.0, key="np_")
            ns_ = st.number_input(tr("المخزون الابتدائي"), min_value=0,   value=100,   key="ns_")

        if st.button(tr("➕ إضافة المنتج")):
            if not nn.strip():
                alert(tr("⚠️ يرجى إدخال اسم المنتج"), "red")
            elif nb.strip() and find_product_by_barcode(nb) is not None:
                alert(tr("⚠️ هذا الباركود مستعمل لمنتج آخر"), "red")
            else:
                conn3 = sqlite3.connect(DB_PATH)
                cur3  = conn3.cursor()
                cur3.execute("INSERT INTO products(name,category,price,barcode) VALUES(?,?,?,?)",
                             (nn.strip(), CAT_BACK.get(nc, nc), np_, nb.strip() or None))
                npid = cur3.lastrowid
                cur3.execute("INSERT INTO stock_daily(product_id,date,stock) VALUES(?,?,?)",
                             (npid, str(date.today()), ns_))
                conn3.commit(); conn3.close()
                st.cache_data.clear()
                st.session_state["flash"] = (f"{tr('✅ تم إضافة المنتج')}: {nn}", "green")
                st.rerun()

    # ---------- 3) حذف منتج ----------
    with tab3:
        sel_d = st.selectbox(tr("المنتج المراد حذفه"), products["name"].tolist(), key="dp")
        pid_d = int(products[products["name"] == sel_d]["id"].values[0])
        alert(tr("⚠️ الحذف نهائي: يُحذف المنتج مع كل مبيعاته ومشترياته ومخزونه وسجل أخطائه."), "red")
        ok = st.checkbox(tr("أؤكد أني أريد حذف هذا المنتج نهائياً"), key="del_ok")
        if st.button(tr("🗑️ حذف المنتج")):
            if ok:
                delete_product(pid_d)
                st.cache_data.clear()
                st.session_state["flash"] = (f"{tr('✅ تم حذف المنتج')}: {sel_d}", "green")
                st.rerun()
            else:
                alert(tr("⚠️ ضع علامة التأكيد أولاً"), "orange")
