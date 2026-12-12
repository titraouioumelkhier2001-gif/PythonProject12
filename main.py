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

    page = st.radio(
        "اختر الصفحة",
        ["🏠 الرئيسية","📊 التحليل الاستكشافي","🔮 التنبؤ بالمبيعات",
         "🛒 قرار الشراء","📋 التقرير الشهري",
         "🧠 أداء النماذج","⚡ التعلم من الأخطاء","➕ إدخال بيانات"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**⚙️ إعدادات**")
    safety_stock  = st.slider("هامش الأمان",        10, 100, 30)
    overstock_thr = st.slider("حد التراكم",         100, 300, 180)
    lead_time     = st.slider("وقت التوريد (أيام)", 1,   7,   2)
    st.markdown("---")

    # معلومات النموذج الحالي
    st.markdown("**🤖 النموذج الحالي**")
    st.markdown(f"<span class='model-badge' style='background:#EFF6FF;color:#1E40AF'>"
                f"✅ {model_name}</span>", unsafe_allow_html=True)

    if "XGBoost" in all_results:
        st.metric("MAE", f"{all_results.get(model_name,{}).get('mae',0):.2f}")
        st.metric("R²",  f"{all_results.get(model_name,{}).get('r2',0):.4f}")

    if needs_retrain:
        st.warning(f"⚠️ خطأ متراكم: {recent_mae:.1f}\nيُنصح بإعادة التدريب")
        if st.button("🔄 إعادة تدريب الآن"):
            with st.spinner("جارٍ إعادة التدريب..."):
                all_results, model_name, model = retrain_models()
            st.success("✅ تم إعادة التدريب!")
            st.rerun()

    st.markdown("---")
    st.caption("v2.0 — ML + LSTM + SVM")


# ==============================
# 🏠 الرئيسية
# ==============================
if page == "🏠 الرئيسية":
    page_header(
         "🏪 Khoukha Stock",
        f"آخر تحديث: {df['date'].max().strftime('%Y-%m-%d')} | "
        f"{df['product_id'].nunique()} منتج | {df['date'].nunique()} يوم | "
        f"النموذج: {model_name}"
    )

    if needs_retrain:
        alert(f"⚠️ النموذج يحتاج إعادة تدريب — متوسط الخطأ الأخير: {recent_mae:.1f}", "orange")

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card("إجمالي المبيعات",    f"{df['sales'].sum():,.0f}",       "وحدة 2024",  "blue")
    with c2: kpi_card("إجمالي الإيرادات",   f"{df['revenue'].sum()/1e6:.2f}M", "د.ج 2024",   "green")
    with c3: kpi_card("أيام نفاذ المخزون",  f"{df['is_stockout'].sum():,}",    "يوم × منتج", "red")
    with c4: kpi_card("أيام تراكم المخزون", f"{df['is_overstock'].sum():,}",   "يوم × منتج", "orange")

    st.markdown('<p class="section-title">📈 تطور المبيعات اليومية</p>', unsafe_allow_html=True)
    daily = df.groupby("date")["sales"].sum().reset_index()
    fig   = px.area(daily, x="date", y="sales", color_discrete_sequence=["#2563EB"])
    fig.update_layout(**PLOT_CFG, height=300)
    st.plotly_chart(fig, use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        st.markdown('<p class="section-title">🏆 أفضل 10 منتجات</p>', unsafe_allow_html=True)
        top10 = df.groupby("name")["sales"].sum().nlargest(10).reset_index()
        fig2  = px.bar(top10, x="sales", y="name", orientation="h",
                       color_discrete_sequence=["#2563EB"])
        fig2.update_layout(**PLOT_CFG, height=360)
        st.plotly_chart(fig2, use_container_width=True)

    with c2:
        st.markdown('<p class="section-title">📦 الإيرادات حسب الفئة</p>', unsafe_allow_html=True)
        cat  = df.groupby("category")["revenue"].sum().reset_index()
        fig3 = px.pie(cat, values="revenue", names="category",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig3.update_layout(margin=dict(t=10,b=10,l=10,r=10), height=360)
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown('<p class="section-title">🚨 تنبيهات المخزون</p>', unsafe_allow_html=True)
    latest = df.sort_values("date").groupby("product_id").last().reset_index()
    found  = False
    for _, r in latest[latest["stock"] < safety_stock].iterrows():
        alert(f"⚠️ {r['name']} — مخزون منخفض: {int(r['stock'])} وحدة", "red"); found=True
    for _, r in latest[latest["stock"] > overstock_thr].iterrows():
        alert(f"📦 {r['name']} — تراكم: {int(r['stock'])} وحدة", "orange"); found=True
    if not found:
        alert("✅ جميع المنتجات في حالة آمنة", "green")


# ==============================
# 📊 التحليل الاستكشافي
# ==============================
elif page == "📊 التحليل الاستكشافي":
    page_header("📊 التحليل الاستكشافي")
    tab1, tab2, tab3 = st.tabs(["📥 مبيعات / مشتريات","🆕 منتج جديد","🗑️ حذف منتج"])

    with tab1:
        view = st.selectbox("عرض حسب", ["يومي","أسبوعي","شهري"])
        if view == "يومي":
            data = df.groupby("date")["sales"].sum().reset_index(); xc,yc="date","sales"
        elif view == "أسبوعي":
            df["week_start"] = df["date"].dt.to_period("W").apply(lambda x: x.start_time)
            data = df.groupby("week_start")["sales"].sum().reset_index(); xc,yc="week_start","sales"
        else:
            data = df.groupby(["month","month_ar"])["sales"].sum().reset_index().sort_values("month")
            xc,yc="month_ar","sales"
        fig_v = px.bar(data, x=xc, y=yc, color_discrete_sequence=["#2563EB"])
        fig_v.update_layout(**PLOT_CFG, height=400)
        st.plotly_chart(fig_v, use_container_width=True)

        DAYS_AR = ["الاثنين","الثلاثاء","الأربعاء","الخميس","الجمعة","السبت","الأحد"]
        weekly  = df.groupby("dayofweek")["sales"].mean().reset_index()
        weekly["day_ar"] = weekly["dayofweek"].apply(lambda x: DAYS_AR[x])
        fig_w = px.bar(weekly, x="day_ar", y="sales", color_discrete_sequence=["#16A34A"],
                       title="متوسط المبيعات حسب يوم الأسبوع")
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
                            title="أيام نفاذ المخزون شهرياً",
                            color_discrete_sequence=["#DC2626"])
            fig_so.update_layout(**PLOT_CFG, height=350)
            st.plotly_chart(fig_so, use_container_width=True)
        with c2:
            fig_ov = px.bar(mb, x="month_ar", y="overstock_days",
                            title="أيام تراكم المخزون شهرياً",
                            color_discrete_sequence=["#D97706"])
            fig_ov.update_layout(**PLOT_CFG, height=350)
            st.plotly_chart(fig_ov, use_container_width=True)

        sel = st.selectbox("تطور المخزون لمنتج محدد", products["name"].tolist(), key="eda_p")
        pid = int(products[products["name"]==sel]["id"].values[0])
        ds  = df[df["product_id"]==pid]
        fig_stk = go.Figure()
        fig_stk.add_trace(go.Scatter(x=ds["date"],y=ds["stock"],fill="tozeroy",
                                     name="المخزون",line=dict(color="#2563EB",width=2)))
        fig_stk.add_trace(go.Scatter(x=ds["date"],y=ds["sales"],
                                     name="المبيعات",line=dict(color="#DC2626",width=1.5)))
        fig_stk.add_hline(y=safety_stock,line_dash="dash",line_color="#6B7280",
                          annotation_text=f"هامش الأمان ({safety_stock})")
        fig_stk.update_layout(**PLOT_CFG, height=380)
        st.plotly_chart(fig_stk, use_container_width=True)

    with tab3:
        cd = df.groupby("category").agg(
            revenue=("revenue","sum"),stockout=("is_stockout","sum")).reset_index()
        fig_c = px.bar(cd, x="category", y="revenue", color="stockout",
                       title="الإيراد وأيام النفاذ حسب الفئة",
                       color_continuous_scale="Reds",
                       labels={"revenue":"الإيراد","stockout":"أيام النفاذ"})
        fig_c.update_layout(**PLOT_CFG, height=420)
        st.plotly_chart(fig_c, use_container_width=True)


# ==============================
# 🔮 التنبؤ بالمبيعات
# ==============================
elif page == "🔮 التنبؤ بالمبيعات":
    page_header("🔮 التنبؤ بالمبيعات",
                f"النموذج المستخدم: {model_name} | مع تصحيح الأخطاء التكيفي")

    sel = st.selectbox("اختر منتجاً", products["name"].tolist())
    pid = int(products[products["name"]==sel]["id"].values[0])
    preds, last_stock, last_date, corr = adaptive_predict(df, pid, model, model_name, safety_stock)

    tf  = sum(preds); avd = np.mean(preds); gap = last_stock - tf

    if gap < 0:              status,slevel = "🔴 خطر نفاذ","red"
    elif last_stock>overstock_thr: status,slevel = "🟠 تراكم","orange"
    elif gap < safety_stock: status,slevel = "🟡 تحذير","yellow"
    else:                    status,slevel = "🟢 آمن","green"

    if corr != 0:
        alert(f"🧠 تصحيح الخطأ التكيفي مُطبَّق: {corr:+.1f} وحدة/يوم (بناءً على الأخطاء السابقة)", "blue")

    alert(f"{status} — المخزون: {int(last_stock)} | التوقع: {tf:.1f} | الفجوة: {gap:.1f}", slevel)

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card("المخزون الحالي", f"{int(last_stock)}", "وحدة",        "blue")
    with c2: kpi_card("إجمالي التوقع",  f"{tf:.1f}",         "7 أيام",       "green" if gap>0 else "red")
    with c3: kpi_card("متوسط يومي",     f"{avd:.1f}",        "وحدة/يوم",     "blue")
    with c4: kpi_card("تصحيح الخطأ",   f"{corr:+.1f}",      "وحدة تكيفي",   "purple")

    days  = [(last_date+pd.Timedelta(days=i+1)).strftime("%a %d/%m") for i in range(7)]
    fig_f = go.Figure()
    fig_f.add_trace(go.Bar(
        x=days, y=preds,
        marker_color=["#DC2626" if p>last_stock/7 else "#2563EB" for p in preds],
        text=[f"{p:.1f}" for p in preds], textposition="outside", name="التوقع"
    ))
    fig_f.add_hline(y=last_stock/7, line_dash="dot", line_color="#16A34A",
                    annotation_text="المخزون ÷ 7")
    fig_f.update_layout(**PLOT_CFG, title=f"التوقع اليومي — {sel} ({model_name})", height=380)
    st.plotly_chart(fig_f, use_container_width=True)

    st.markdown('<p class="section-title">مقارنة جميع المنتجات</p>', unsafe_allow_html=True)
    with st.spinner("جارٍ الحساب..."):
        all_df = build_all_forecasts(df, products, model, model_name, safety_stock, overstock_thr)

    all_s = all_df.sort_values("الفجوة")
    fig_all = go.Figure()
    fig_all.add_trace(go.Bar(name="المخزون",x=all_s["المنتج"],y=all_s["المخزون"],
                              marker_color="#2563EB",opacity=0.8))
    fig_all.add_trace(go.Bar(name="التوقع 7 أيام",x=all_s["المنتج"],y=all_s["التوقع"],
                              marker_color="#DC2626",opacity=0.8))
    fig_all.update_layout(**PLOT_CFG, barmode="group", xaxis_tickangle=-45, height=460,
                           legend=dict(orientation="h",yanchor="bottom",y=1.02))
    st.plotly_chart(fig_all, use_container_width=True)

    days_lbl = ["ي1","ي2","ي3","ي4","ي5","ي6","ي7"]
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
    st.dataframe(all_s[["المنتج","الفئة","المخزون","التوقع","متوسط يومي",
                          "تصحيح الخطأ","الفجوة","الحالة"]],
                 use_container_width=True, hide_index=True)


# ==============================
# 🛒 قرار الشراء
# ==============================
elif page == "🛒 قرار الشراء":
    page_header("🛒 قرار الشراء الذكي")

    with st.spinner("جارٍ الحساب..."):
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
    with c1: kpi_card("إجمالي الطلبات",f"{dec['الكمية للطلب'].sum():,}",   "وحدة","blue")
    with c2: kpi_card("إجمالي التكلفة",f"{dec['التكلفة'].sum():,.0f}",       "د.ج", "orange")
    with c3: kpi_card("خسائر النفاذ",  f"{dec['خسارة النفاذ'].sum():,.0f}", "د.ج", "red")
    with c4: kpi_card("منتجات عاجلة",  f"{(dec['الأولوية']=='🔴 عاجل جداً').sum()}","منتج","red")

    fp = st.multiselect("فلترة حسب الأولوية", dec["الأولوية"].unique().tolist(),
                         default=dec["الأولوية"].unique().tolist())
    st.dataframe(dec[dec["الأولوية"].isin(fp)], use_container_width=True, hide_index=True)

    COLOR_PRI = {"🔴 عاجل جداً":"#DC2626","🟡 مطلوب":"#CA8A04",
                 "🟠 تراكم":"#D97706","🟢 آمن":"#16A34A"}
    oo = dec[dec["الكمية للطلب"]>0].sort_values("الكمية للطلب")
    fig_d = go.Figure(go.Bar(
        x=oo["الكمية للطلب"],y=oo["المنتج"],orientation="h",
        marker_color=[COLOR_PRI.get(p,"#6B7280") for p in oo["الأولوية"]],
        text=oo["الكمية للطلب"],textposition="outside"
    ))
    fig_d.update_layout(**PLOT_CFG,title="الكمية المطلوب طلبها",height=520)
    st.plotly_chart(fig_d, use_container_width=True)

    csv = dec.to_csv(index=False,encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button("⬇️ تحميل جدول القرارات CSV",csv,"قرارات_الشراء.csv","text/csv")


# ==============================
# 📋 التقرير الشهري
# ==============================
elif page == "📋 التقرير الشهري":
    page_header("📋 التقرير الشهري")
    m = build_monthly(df, overstock_thr)

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card("إجمالي المبيعات",      f"{m['total_sales'].sum():,.0f}",      "وحدة","blue")
    with c2: kpi_card("إجمالي الإيرادات",     f"{m['total_revenue'].sum()/1e6:.2f}M","د.ج", "green")
    with c3: kpi_card("إجمالي خسارة النفاذ",  f"{m['lost_revenue'].sum():,.0f}",     "د.ج", "red")
    with c4: kpi_card("إجمالي تكلفة التراكم", f"{m['holding_cost'].sum():,.0f}",     "د.ج", "orange")

    fig1 = make_subplots(specs=[[{"secondary_y":True}]])
    fig1.add_trace(go.Bar(x=m["month_ar"],y=m["total_sales"],name="المبيعات",
                          marker_color="#2563EB",opacity=0.8), secondary_y=False)
    fig1.add_trace(go.Scatter(x=m["month_ar"],y=m["avg_stock"],name="متوسط المخزون",
                              line=dict(color="#16A34A",width=3),mode="lines+markers"),
                   secondary_y=True)
    fig1.update_layout(**PLOT_CFG,title="تطور المبيعات والمخزون شهرياً",height=400)
    fig1.update_yaxes(title_text="المبيعات",secondary_y=False)
    fig1.update_yaxes(title_text="المخزون", secondary_y=True)
    st.plotly_chart(fig1, use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=m["month_ar"],y=m["stockout_days"],
                               name="أيام النفاذ",marker_color="#DC2626"))
        fig2.add_trace(go.Bar(x=m["month_ar"],y=m["overstock_days"],
                               name="أيام التراكم",marker_color="#D97706"))
        fig2.update_layout(**PLOT_CFG,barmode="group",
                            title="أيام النفاذ والتراكم شهرياً",height=380)
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(x=m["month_ar"],y=m["total_revenue"]/1e3,
                               name="الإيراد",marker_color="#2563EB",opacity=0.8))
        fig3.add_trace(go.Bar(x=m["month_ar"],y=m["net_profit"]/1e3,
                               name="صافي الربح",marker_color="#16A34A",opacity=0.8))
        fig3.add_trace(go.Bar(x=m["month_ar"],y=m["total_loss"]/1e3,
                               name="الخسائر",marker_color="#DC2626",opacity=0.8))
        fig3.update_layout(**PLOT_CFG,barmode="group",
                            title="الإيراد / الربح / الخسائر (×1000)",height=380)
        st.plotly_chart(fig3, use_container_width=True)

    fig5 = go.Figure(go.Bar(
        x=m["month_ar"],y=m["profit_pct"],
        marker_color=["#16A34A" if v>=0 else "#DC2626" for v in m["profit_pct"]],
        text=m["profit_pct"].apply(lambda x: f"{x:.1f}%"),textposition="outside"
    ))
    fig5.update_layout(**PLOT_CFG,title="هامش الربح الشهري %",height=320)
    st.plotly_chart(fig5, use_container_width=True)

    tbl = m[["month_ar","total_sales","avg_stock","stockout_days","overstock_days",
              "total_revenue","lost_revenue","holding_cost","net_profit","profit_pct"]].copy()
    tbl.columns = ["الشهر","المبيعات","متوسط المخزون","أيام النفاذ","أيام التراكم",
                   "الإيراد","خسارة النفاذ","تكلفة التراكم","صافي الربح","هامش الربح%"]
    st.dataframe(tbl.style.format({
        "المبيعات":"{:,.0f}","متوسط المخزون":"{:.1f}","الإيراد":"{:,.0f}",
        "خسارة النفاذ":"{:,.0f}","تكلفة التراكم":"{:,.0f}",
        "صافي الربح":"{:,.0f}","هامش الربح%":"{:.1f}%",
    }), use_container_width=True, hide_index=True)

    from io import BytesIO
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        tbl.to_excel(writer, index=False, sheet_name="التقرير الشهري")
        ws = writer.sheets["التقرير الشهري"]
        ws.sheet_view.rightToLeft = True  # اتجاه الورقة من اليمين لليسار
        ws.freeze_panes = "A2"  # تثبيت صف العناوين

        center = Alignment(horizontal="center", vertical="center")
        head_fill = PatternFill("solid", fgColor="1E3A8A")
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = head_fill
            c.alignment = center

        for i, col in enumerate(tbl.columns, start=1):
            ws.column_dimensions[get_column_letter(i)].width = max(14, len(str(col)) + 4)

        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = center
                if isinstance(c.value, float):
                    c.number_format = "#,##0.0"
                elif isinstance(c.value, int):
                    c.number_format = "#,##0"

    st.download_button(
        "⬇️ تحميل التقرير Excel",
        buf.getvalue(),
        "التقرير_الشهري.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

# ==============================
# 🧠 أداء النماذج
# ==============================
elif page == "🧠 أداء النماذج":
    page_header("🧠 أداء النماذج", "مقارنة بين ML + Deep Learning + SVM")

    # جدول المقارنة
    st.markdown('<p class="section-title">مقارنة النماذج</p>', unsafe_allow_html=True)

    # تلوين أفضل نموذج
    def highlight_best(s):
        is_min = s == s.min()
        return ["background-color:#D1FAE5;font-weight:bold" if v else "" for v in is_min]

    display_metrics = metrics_df.copy()
    if "النموذج" in display_metrics.columns:
        display_metrics = display_metrics.set_index("النموذج")

    st.dataframe(
        display_metrics.style
        .apply(highlight_best, subset=["MAE","RMSE"])
        .format({"MAE":"{:.3f}","RMSE":"{:.3f}","R²":"{:.4f}"}),
        use_container_width=True
    )

    alert(f"✅ النموذج المختار: {model_name} (أقل MAE)", "green")

    # رسم مقارنة MAE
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
                           title="مقارنة MAE بين النماذج (أقل = أفضل)",
                           xaxis_title="النموذج", yaxis_title="MAE", height=400)
    st.plotly_chart(fig_cmp, use_container_width=True)

    # رسم R²
    fig_r2 = go.Figure()
    fig_r2.add_trace(go.Bar(
        x=metrics_df["النموذج"], y=metrics_df["R²"],
        marker_color=["#16A34A" if n==model_name else "#7C3AED"
                      for n in metrics_df["النموذج"]],
        text=metrics_df["R²"].apply(lambda x: f"{x:.4f}"),
        textposition="outside"
    ))
    fig_r2.update_layout(**PLOT_CFG,
                          title="مقارنة R² بين النماذج (أعلى = أفضل)",
                          xaxis_title="النموذج", yaxis_title="R²", height=400)
    st.plotly_chart(fig_r2, use_container_width=True)

    # إصدارات النموذج
    st.markdown('<p class="section-title">سجل إصدارات النموذج</p>', unsafe_allow_html=True)
    conn = sqlite3.connect(DB_PATH)
    versions = pd.read_sql("SELECT * FROM model_versions ORDER BY id DESC", conn)
    conn.close()
    if len(versions) > 0:
        st.dataframe(versions[["version","mae","rmse","r2","n_samples","notes","trained_at"]],
                     use_container_width=True, hide_index=True)
    else:
        alert("لا توجد إصدارات مسجّلة بعد", "blue")

    # زر إعادة تدريب يدوي
    st.markdown('<p class="section-title">إعادة تدريب يدوي</p>', unsafe_allow_html=True)
    if st.button("🔄 إعادة تدريب جميع النماذج من الصفر"):
        with st.spinner("جارٍ إعادة التدريب..."):
            new_results, new_name, new_model = retrain_models()
        st.success(f"✅ تم إعادة التدريب! أفضل نموذج: {new_name}")
        st.rerun()


# ==============================
# ⚡ التعلم من الأخطاء
# ==============================
elif page == "⚡ التعلم من الأخطاء":
    page_header("⚡ نظام التعلم من الأخطاء",
                "تتبع التنبؤات والأخطاء وإعادة التدريب التكيفي")

    df_log = get_error_analysis()

    if len(df_log) == 0:
        alert("لا توجد بيانات أخطاء بعد. قم بإدخال بيانات فعلية لمقارنتها بالتنبؤات.", "blue")
    else:
        # KPIs الأخطاء
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi_card("متوسط الخطأ (MAE)", f"{df_log['error'].mean():.2f}", "وحدة", "orange")
        with c2: kpi_card("أكبر خطأ",           f"{df_log['error'].max():.2f}",  "وحدة", "red")
        with c3: kpi_card("أصغر خطأ",           f"{df_log['error'].min():.2f}",  "وحدة", "green")
        with c4: kpi_card("عدد التنبؤات",        f"{len(df_log)}",               "سجل",  "blue")

        if needs_retrain:
            alert(f"⚠️ الخطأ الأخير ({recent_mae:.1f}) تجاوز الحد. يُنصح بإعادة التدريب!", "orange")
        else:
            alert(f"✅ النموذج يعمل بشكل جيد — متوسط الخطأ الأخير: {recent_mae:.1f}", "green")

        # رسم تطور الخطأ
        fig_err = px.line(df_log, x="date", y="error", color="name",
                          title="تطور الخطأ عبر الزمن لكل منتج")
        fig_err.update_layout(**PLOT_CFG, height=400)
        st.plotly_chart(fig_err, use_container_width=True)

        # رسم: فعلي vs متوقع
        fig_av = go.Figure()
        fig_av.add_trace(go.Scatter(x=df_log["date"], y=df_log["actual"],
                                    mode="markers", name="فعلي",
                                    marker=dict(color="#16A34A", size=8)))
        fig_av.add_trace(go.Scatter(x=df_log["date"], y=df_log["predicted"],
                                    mode="markers", name="متوقع",
                                    marker=dict(color="#2563EB", size=6, symbol="x")))
        fig_av.update_layout(**PLOT_CFG, title="الفعلي مقابل المتوقع", height=380)
        st.plotly_chart(fig_av, use_container_width=True)

        # أكثر المنتجات خطأ
        st.markdown('<p class="section-title">أكثر المنتجات خطأً</p>', unsafe_allow_html=True)
        prod_err = df_log.groupby("name")["error"].mean().sort_values(ascending=False).reset_index()
        fig_pe   = px.bar(prod_err, x="error", y="name", orientation="h",
                          color_discrete_sequence=["#DC2626"],
                          title="متوسط الخطأ لكل منتج")
        fig_pe.update_layout(**PLOT_CFG, height=450)
        st.plotly_chart(fig_pe, use_container_width=True)

        st.dataframe(df_log[["name","date","predicted","actual","error","model_used"]],
                     use_container_width=True, hide_index=True)

    # إدخال القيمة الفعلية لمقارنتها
    st.markdown('<p class="section-title">إدخال قيمة فعلية لتصحيح التنبؤ</p>',
                unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1:
        sel_p2 = st.selectbox("المنتج", products["name"].tolist(), key="err_p")
        pid2   = int(products[products["name"]==sel_p2]["id"].values[0])
    with c2:
        err_date = st.date_input("تاريخ التنبؤ", key="err_d")
    with c3:
        actual_val = st.number_input("المبيعات الفعلية", min_value=0, value=0, key="err_v")

    if st.button("✅ تسجيل القيمة الفعلية"):
        update_actual_and_error(pid2, err_date, actual_val)
        alert(f"✅ تم تسجيل القيمة الفعلية لـ {sel_p2} بتاريخ {err_date}", "green")
        st.rerun()


# ==============================
# ➕ إدخال بيانات
# ==============================
elif page == "➕ إدخال بيانات":
    page_header("➕ إدخال بيانات جديدة")
    tab1, tab2, tab3 = st.tabs(["📥 مبيعات / مشتريات", "🆕 منتج جديد", "🗑️ حذف منتج"])
    with tab1:
        c1,c2 = st.columns(2)
        with c1:
            sel_p = st.selectbox("المنتج",   products["name"].tolist(), key="ip")
            inp_d = st.date_input("التاريخ", value=date.today(),        key="id_")
        with c2:
            inp_s = st.number_input("كمية المبيعات", min_value=0, value=0, key="is_")
            inp_p = st.number_input("كمية الشراء",   min_value=0, value=0, key="iq_")

        if st.button("💾 حفظ البيانات"):
            pid2  = int(products[products["name"]==sel_p]["id"].values[0])
            conn2 = sqlite3.connect(DB_PATH)
            cur2  = conn2.cursor()
            cur2.execute("INSERT INTO sales(product_id,date,quantity) VALUES(?,?,?)",
                         (pid2,str(inp_d),int(inp_s)))
            cur2.execute("INSERT INTO purchases(product_id,date,quantity) VALUES(?,?,?)",
                         (pid2,str(inp_d),int(inp_p)))
            cur2.execute("SELECT stock FROM stock_daily WHERE product_id=? ORDER BY date DESC LIMIT 1",
                         (pid2,))
            last = cur2.fetchone()
            ns   = max(0,(last[0] if last else 0)-inp_s+inp_p)
            cur2.execute("INSERT INTO stock_daily(product_id,date,stock) VALUES(?,?,?)",
                         (pid2,str(inp_d),ns))
            conn2.commit(); conn2.close()

            # تحديث الأخطاء السابقة تلقائياً
            update_actual_and_error(pid2, inp_d, inp_s)

            st.cache_data.clear()
            alert(f"✅ تم حفظ بيانات {sel_p} بتاريخ {inp_d} وتحديث سجل الأخطاء", "green")

            # تحقق من ضرورة إعادة التدريب
            needs_r, curr_mae = should_retrain(threshold_mae=6.0)
            if needs_r:
                alert(f"⚠️ الخطأ المتراكم ({curr_mae:.1f}) مرتفع — يُنصح بإعادة التدريب من صفحة النماذج", "orange")
            st.rerun()

    with tab2:
        c1,c2 = st.columns(2)
        with c1:
            nn = st.text_input("اسم المنتج", key="nn")
            nc = st.selectbox("الفئة", products["category"].unique().tolist(), key="nc")
        with c2:
            np_ = st.number_input("السعر (د.ج)",       min_value=0.0, value=100.0, key="np_")
            ns_ = st.number_input("المخزون الابتدائي", min_value=0,   value=100,   key="ns_")

        if st.button("➕ إضافة المنتج"):
            if nn.strip():
                conn3 = sqlite3.connect(DB_PATH)
                cur3  = conn3.cursor()
                cur3.execute("INSERT INTO products(name,category,price) VALUES(?,?,?)",
                             (nn.strip(),nc,np_))
                npid = cur3.lastrowid
                cur3.execute("INSERT INTO stock_daily(product_id,date,stock) VALUES(?,?,?)",
                             (npid,str(date.today()),ns_))
                conn3.commit(); conn3.close()
                st.cache_data.clear()
                alert(f"✅ تم إضافة المنتج: {nn}", "green")
                st.rerun()
            else:
                alert("⚠️ يرجى إدخال اسم المنتج", "red")

    with tab3:
        if "deleted_msg" in st.session_state:
            alert(st.session_state.pop("deleted_msg"), "green")

        sel_d = st.selectbox("المنتج المراد حذفه", products["name"].tolist(), key="dp")
        pid_d = int(products[products["name"] == sel_d]["id"].values[0])

        alert("⚠️ الحذف نهائي: يُحذف المنتج مع كل مبيعاته ومشترياته ومخزونه وسجل أخطائه.", "red")
        ok = st.checkbox("أؤكد أني أريد حذف هذا المنتج نهائياً", key="del_ok")

        if st.button("🗑️ حذف المنتج"):
            if ok:
                delete_product(pid_d)
                st.cache_data.clear()
                st.session_state["deleted_msg"] = f"✅ تم حذف المنتج: {sel_d}"
                st.rerun()
            else:
                alert("⚠️ ضع علامة التأكيد أولاً", "orange")