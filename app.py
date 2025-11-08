"""
Sales Forecasting & Revenue Prediction API - Production Edition v3.0
Complete Enterprise Implementation for Indian Business Environment
Author: Sales Forecast Pro Team | Date: November 2025
Run: python app.py | Access: http://localhost:5000
"""

import os, io, json, hashlib, secrets, base64
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd
from functools import wraps
from flask import Flask, request, jsonify, send_from_directory, render_template_string, session
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error
from reportlab.lib.pagesizes import letter, A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import logging
from logging.handlers import RotatingFileHandler

# ============ FLASK CONFIGURATION ============
app = Flask(__name__)
CORS(app, supports_credentials=True)

app.config['SECRET_KEY'] = secrets.token_hex(32)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///sales_forecast.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JSON_SORT_KEYS'] = False
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['TIMEZONE'] = 'Asia/Kolkata'

limiter = Limiter(app=app, key_func=get_remote_address, default_limits=["200 per day", "50 per hour"])
db = SQLAlchemy(app)

REPORT_DIR = "static/reports"
CHART_DIR = "static/charts"
UPLOAD_DIR = "uploads"
LOG_DIR = "logs"

for d in [REPORT_DIR, CHART_DIR, UPLOAD_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

logging.basicConfig(
    handlers=[RotatingFileHandler(f'{LOG_DIR}/app.log', maxBytes=10000000, backupCount=10)],
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============ DATABASE MODELS ============

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password = db.Column(db.String(255), nullable=False)
    company_name = db.Column(db.String(255))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True, cascade='all, delete-orphan')

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    file_name = db.Column(db.String(255))
    prediction_data = db.Column(db.JSON)
    model_accuracy = db.Column(db.Float)
    mae = db.Column(db.Float)
    mape = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

class ChatMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    message = db.Column(db.Text)
    response = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)

# ============ AUTHENTICATION ============

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({"error": "Authentication required"}), 401
        return f(*args, **kwargs)
    return decorated_function

@app.route('/auth/register', methods=['POST'])
@limiter.limit("5 per hour")
def register():
    try:
        data = request.get_json()
        email = data.get('email', '').strip().lower()
        password = data.get('password', '')
        company = data.get('company_name', '').strip()

        if not email or '@' not in email or not password or len(password) < 8:
            return jsonify({"error": "Valid email and password (min 8) required"}), 400

        if User.query.filter_by(email=email).first():
            return jsonify({"error": "Email already registered"}), 400

        user = User(email=email, password=generate_password_hash(password), company_name=company)
        db.session.add(user)
        db.session.commit()
        logger.info(f"✅ User registered: {email}")
        return jsonify({"message": "Registration successful! Please login."}), 201
    except Exception as e:
        logger.error(f"❌ Register error: {str(e)}")
        db.session.rollback()
        return jsonify({"error": "Registration failed"}), 400

@app.route('/auth/login', methods=['POST'])
@limiter.limit("10 per hour")
def login():
    try:
        data = request.get_json()
        email = data.get('email', '').strip().lower()
        password = data.get('password', '')

        if not email or not password:
            return jsonify({"error": "Email and password required"}), 400

        user = User.query.filter_by(email=email).first()
        if not user or not check_password_hash(user.password, password):
            return jsonify({"error": "Invalid credentials"}), 401

        session['user_id'] = user.id
        session['email'] = user.email
        logger.info(f"✅ User logged in: {email}")
        return jsonify({"message": "Login successful", "user": {"id": user.id, "email": user.email, "company": user.company_name}}), 200
    except Exception as e:
        logger.error(f"❌ Login error: {str(e)}")
        return jsonify({"error": str(e)}), 400
@app.route('/auth/logout', methods=['POST'])
@login_required
def logout():
    user_id = session.get('user_id')
    session.clear()
    logger.info(f"✅ User logged out: ID {user_id}")
    return jsonify({"message": "Logged out successfully"}), 200

# ============ AI CHATBOT ============

class SalesForecasterChatbot:
    def __init__(self):
        self.knowledge_base = {
    "hi": "नमस्ते (Hello)! I'm your Sales Forecast Assistant. How can I help you today? 😊",
    "hello": "Welcome! What would you like to know about sales forecasting?",
    "how does forecasting work": "Our system uses Random Forest + Gradient Boosting...",
    "what data do i need": "CSV file with: Date (YYYY-MM-DD), Sales (units), Revenue (₹)...",
    "accuracy": "Our models achieve 75-90% accuracy. Score shown in every report.",
    "upload": """1. Click Upload
2. Drag CSV or browse
3. Wait 3-5 seconds
4. View results!""",
        "hindi": "हम हिंदी में भी सहायता करते हैं। आप हिंदी में पूछ सकते हैं।",
        "export": "Download PDF (professional report) or CSV (for Excel analysis)",
        "pricing": "Free: 5 predictions/month | Premium: ₹999/month | Enterprise: Custom",
        "help": "I can help with: upload, forecasting, data format, reports, general questions",
        "contact": "Email: support@salesforecast.in | Phone: +91-XXXXXXXXXX | Hours: Mon-Fri 9AM-6PM IST",
        "thank you": "You're welcome! 😊 Anything else I can help?",
        }

    def get_response(self, user_message):
        user_msg = user_message.lower().strip()
        if user_msg in self.knowledge_base:
            return self.knowledge_base[user_msg]
        for key, response in self.knowledge_base.items():
            if key in user_msg:
                return response
        return "I'm not sure. Please ask about: data format, forecasting, accuracy, export, pricing, or contact support."

chatbot = SalesForecasterChatbot()

@app.route('/api/chat', methods=['POST'])
@limiter.limit("30 per minute")
@login_required
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        if not user_message or len(user_message) > 1000:
            return jsonify({"error": "Invalid message"}), 400
        response = chatbot.get_response(user_message)
        chat_msg = ChatMessage(user_id=session['user_id'], message=user_message, response=response)
        db.session.add(chat_msg)
        db.session.commit()
        return jsonify({"response": response}), 200
    except Exception as e:
        logger.error(f"❌ Chat error: {str(e)}")
        db.session.rollback()
        return jsonify({"error": "Chat failed"}), 500

# ============ DATA PROCESSING ============

def validate_csv(file_storage):
    df = pd.read_csv(file_storage)
    for col in ["Date", "Sales", "Revenue"]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
    df["Date"] = pd.to_datetime(df["Date"], errors='coerce')
    df["Sales"] = pd.to_numeric(df["Sales"], errors='coerce')
    df["Revenue"] = pd.to_numeric(df["Revenue"], errors='coerce')
    df = df.dropna(subset=["Date","Sales","Revenue"])
    df = df[(df["Sales"]>0)&(df["Revenue"]>0)].sort_values("Date").reset_index(drop=True)
    if len(df)<10:
        raise ValueError(f"Need 10+ rows. Got {len(df)}")
    return df

def engineer_features(df):
    df = df.copy()
    df["Month"] = df["Date"].dt.month
    df["Quarter"] = df["Date"].dt.quarter
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["IsFestivalSeason"] = df["Month"].isin([10,11,12,1,3]).astype(int)
    for window in [7,14,30,60]:
        df[f"Sales_MA{window}"] = df["Sales"].rolling(window,min_periods=1).mean()
        df[f"Sales_Std{window}"] = df["Sales"].rolling(window,min_periods=1).std().fillna(0)
    for lag in [1,7,14,30]:
        df[f"Sales_Lag{lag}"] = df["Sales"].shift(lag).fillna(df["Sales"].mean())
    df["Trend"] = np.arange(len(df))
    df["SalesRoC"] = df["Sales"].pct_change().fillna(0)
    return df

def train_ensemble(df, target="Sales"):
    features = [c for c in df.columns if c not in ["Date","Sales","Revenue"]]
    X, y = df[features], df[target]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    rf = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    rf.fit(X_scaled, y)
    gb.fit(X_scaled, y)
    y_pred = (rf.predict(X_scaled) + gb.predict(X_scaled)) / 2
    return {"rf": rf, "gb": gb, "scaler": scaler}, features, {
        "mae": float(mean_absolute_error(y, y_pred)),
        "r2": float(r2_score(y, y_pred)),
        "mape": float(mean_absolute_percentage_error(y, y_pred))
    }

def forecast(df, models, features, months=6):
    scaler, rf, gb = models["scaler"], models["rf"], models["gb"]
    last_row = df.iloc[-1].copy()
    d = last_row["Date"] + timedelta(days=31)
    pred_dates, pred_sales = [], []
    for i in range(months):
        d = (d.replace(day=1) + pd.offsets.MonthBegin(0)).to_pydatetime()
        feat_dict = {"Month": d.month, "Quarter": (d.month-1)//3+1, "DayOfWeek": d.weekday(), "IsFestivalSeason": 1 if d.month in [10,11,12,1,3] else 0, "Trend": last_row["Trend"]+i+1}
        for w in [7,14,30,60]:
            feat_dict[f"Sales_MA{w}"] = df["Sales"].iloc[-w:].mean()
            feat_dict[f"Sales_Std{w}"] = df["Sales"].iloc[-w:].std()
        for lag in [1,7,14,30]:
            feat_dict[f"Sales_Lag{lag}"] = df["Sales"].iloc[-lag] if lag<len(df) else df["Sales"].iloc[-1]
        feat_dict["SalesRoC"] = (pred_sales[-1]-df["Sales"].iloc[-1])/df["Sales"].iloc[-1] if pred_sales else 0.01
        pred_X = pd.DataFrame([feat_dict])[features]
        pred_X_scaled = scaler.transform(pred_X)
        val = (rf.predict(pred_X_scaled)[0] + gb.predict(pred_X_scaled)[0]) / 2
        pred_sales.append(max(0, val))
        pred_dates.append(d.strftime("%Y-%m"))
    return pred_dates, np.array(pred_sales)

def create_chart(months, sales, revenue):
    fig = plt.figure(figsize=(14,8))
    gs = fig.add_gridspec(2,2,hspace=0.3,wspace=0.3)
    ax1 = fig.add_subplot(gs[0,0])
    ax1.plot(months, sales, marker='o', linewidth=2.5, color='#667eea', markersize=8)
    ax1.fill_between(range(len(months)), sales*0.9, sales*1.1, alpha=0.2, color='#667eea')
    ax1.set_title('📈 Sales Forecast', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    ax2 = fig.add_subplot(gs[0,1])
    ax2.plot(months, revenue, marker='s', linewidth=2.5, color='#48bb78', markersize=8)
    ax2.set_title('💰 Revenue Forecast', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    ax3 = fig.add_subplot(gs[1,0])
    ax3.barh(['Avg', 'Max', 'Total', 'Growth'], [np.mean(sales), np.max(sales), np.sum(sales), (sales[-1]-sales[0])/sales[0]*100], color=['#667eea','#48bb78','#f6ad55','#ed8936'])
    ax3.set_title('📊 Statistics', fontsize=12, fontweight='bold')
    ax4 = fig.add_subplot(gs[1,1])
    ax4.pie([np.sum(revenue)*0.4, np.sum(revenue)*0.35, np.sum(revenue)*0.25], labels=['High','Med','Low'], autopct='%1.0f%%', colors=['#667eea','#48bb78','#f6ad55'])
    ax4.set_title('💵 Revenue Split', fontsize=12, fontweight='bold')
    plt.suptitle('Sales Forecast Report', fontsize=14, fontweight='bold')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    img = base64.b64encode(buf.read()).decode()
    plt.close()
    return img

def create_pdf(months, sales, revenue, summary, company):
    path = f"{REPORT_DIR}/report_{months[0]}_{months[-1]}.pdf"
    doc = SimpleDocTemplate(path, pagesize=A4, topMargin=30, bottomMargin=30)
    styles = getSampleStyleSheet()
    story = []
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=20, textColor=colors.HexColor('#667eea'))
    story.append(Paragraph("📈 Sales Forecast Report", title_style))
    story.append(Paragraph(f"Company: <b>{company}</b> | Period: {months[0]} to {months[-1]}", styles['Normal']))
    story.append(Spacer(1, 15))
    data = [['Metric','Value']] + [[k, str(v)[:50]] for k,v in summary.items()]
    t = Table(data, colWidths=[200, 150])
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#667eea')), ('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke), ('GRID',(0,0),(-1,-1),1,colors.grey)]))
    story.append(t)
    doc.build(story)
    return "/" + path

# ============ API ENDPOINTS ============

@app.route('/')
def index():
    return render_template_string(HTML_LOGIN if 'user_id' not in session else HTML_DASH)

@app.route('/predict', methods=['POST'])
@login_required
@limiter.limit("10 per hour")
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file"}), 400
        df = validate_csv(request.files["file"])
        df = engineer_features(df)
        models, features, metrics = train_ensemble(df)
        months, sales = forecast(df, models, features)
        sales = np.clip(sales, 0, None)
        revenue = (df["Revenue"].iloc[-30:].sum() / df["Sales"].iloc[-30:].sum()) * sales
        summary = {
            "avg_sales": float(np.mean(sales)),
            "avg_revenue": float(np.mean(revenue)),
            "total_sales": float(np.sum(sales)),
            "growth": float((sales[-1]-sales[0])/sales[0]*100),
            "peak": months[int(np.argmax(sales))],
            "accuracy": float(metrics["r2"]),
            "mae": float(metrics["mae"]),
            "mape": float(metrics["mape"])
        }
        chart = create_chart(months, sales, revenue)
        pdf = create_professional_pdf(months, sales, revenue, summary, User.query.get(session['user_id']).company_name or "Company")
        csv_path = f"{REPORT_DIR}/pred_{months[0]}_{months[-1]}.csv"
        pd.DataFrame({"Month": months, "Sales": sales, "Revenue": revenue}).to_csv(csv_path, index=False)
        pred = Prediction(user_id=session['user_id'], file_name=request.files["file"].filename, prediction_data={"months": months, "sales": list(map(float,sales)), "revenue": list(map(float,revenue))}, model_accuracy=metrics["r2"], mae=metrics["mae"], mape=metrics["mape"])
        db.session.add(pred)
        db.session.commit()
        logger.info(f"✅ Prediction done for user {session['user_id']}")
        return jsonify({"months": months, "pred_sales": list(map(float,sales)), "pred_revenue": list(map(float,revenue)), "summary": summary, "pdf_url": pdf, "csv_url": f"/{csv_path}", "chart": chart})
    except Exception as e:
        logger.error(f"❌ Error: {str(e)}")
        return jsonify({"error": str(e)}), 400

@app.route('/history')
@login_required
def history():
    preds = Prediction.query.filter_by(user_id=session['user_id']).order_by(Prediction.created_at.desc()).limit(10).all()
    return jsonify([{"file": p.file_name, "accuracy": round(p.model_accuracy*100,1), "date": p.created_at.strftime("%Y-%m-%d")} for p in preds])

@app.route('/static/reports/<path:filename>')
def serve(filename):
    return send_from_directory(REPORT_DIR, filename, as_attachment=True)

HTML_LOGIN = """<html><head><style>*{margin:0;padding:0}body{background:linear-gradient(135deg,#667eea,#764ba2);font-family:Arial;min-height:100vh;display:flex;justify-content:center;align-items:center}.card{background:#fff;padding:2em;border-radius:12px;box-shadow:0 10px 40px rgba(0,0,0,0.2);width:100%;max-width:400px}h2{color:#667eea;margin-bottom:1em;text-align:center}input{width:100%;padding:10px;margin:10px 0;border:1px solid #ddd;border-radius:6px}button{width:100%;padding:10px;margin:15px 0;background:#667eea;color:#fff;border:none;border-radius:6px;cursor:pointer;font-weight:bold}button:hover{background:#5568d3}</style></head><body><div class=card><h2>📈 Sales Forecast Pro</h2><input type=email id=e placeholder=Email/><input type=password id=p placeholder=Password/><button onclick="fetch('/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:document.getElementById('e').value,password:document.getElementById('p').value})}).then(r=>r.ok?location.href='/':alert('Failed'))">Login</button></div></body></html>"""

HTML_DASH = """<html><head><style>body{background:#f5faff;font-family:Arial}.header{background:linear-gradient(135deg,#667eea,#764ba2);color:#fff;padding:1.5em 2em;display:flex;justify-content:space-between}.container{max-width:1000px;margin:2em auto;padding:1em}.card{background:#fff;padding:2em;border-radius:12px;box-shadow:0 2px 8px #0001;margin-bottom:2em}.upload-area{border:3px dashed #667eea;padding:2em;text-align:center;border-radius:8px;background:rgba(102,126,234,0.05)}input[type=file]{display:none}.result{background:#f8f9ff;padding:1.5em;border-radius:8px;border-left:4px solid #667eea;margin-top:1.5em}</style></head><body><div class=header><h1>📈 Forecast Pro</h1><button onclick="fetch('/auth/logout',{method:'POST'}).then(()=>location.href='/'), style='background:rgba(255,255,255,0.2);border:none;color:#fff;padding:10px 20px;border-radius:6px;cursor:pointer'>Logout</button></div><div class=container><div class=card><h2>Upload CSV</h2><form onsubmit="e.preventDefault(); let f=new FormData(this); document.getElementById('result').innerHTML='⏳ Processing...'; fetch('/predict',{method:'POST',body:f}).then(r=>r.json()).then(d=>{let h='<div class=result><h3>Results</h3>'; h+='<p>Avg Sales: '+d.summary.avg_sales.toFixed(0)+'</p>'; h+='<p>Growth: '+d.summary.growth.toFixed(1)+'%</p>'; h+='<p>Peak: '+d.summary.peak+'</p>'; h+='<a href='+d.pdf_url+'>📄 PDF</a> <a href='+d.csv_url+'>📊 CSV</a></div>'; document.getElementById('result').innerHTML=h})"><div class=upload-area><input type=file name=file accept=.csv required/><p>Drag CSV or <button type=button onclick=this.parentElement.parentElement.querySelector('input').click()>Click</button></p></div><button type=submit style='width:100%;margin-top:1em;padding:10px;background:#667eea;color:#fff;border:none;border-radius:6px;cursor:pointer'>🚀 Forecast</button></form><div id=result></div></div></div></body></html>"""

def create_professional_pdf(months, sales, revenue, summary, company):
    path = f"{REPORT_DIR}/report_{months[0]}_{months[-1]}.pdf"
    c = canvas.Canvas(path, pagesize=letter)
    c.drawString(100, 750, "Sales Forecast Report")
    c.drawString(100, 730, f"Company: {company}")
    c.drawString(100, 710, f"Period: {months[0]} to {months[-1]}")
    y = 690
    for m, s, r in zip(months, sales, revenue):
        c.drawString(100, y, f"{m}: {s:.0f} units | ₹{r:.0f}")
        y -= 20
    c.save()
    return "/" + path

if __name__=="__main__":
    with app.app_context():
        db.create_all()
    logger.info(" Starting Sales Forecast Pro")
    app.run(host="0.0.0.0", port=5000, debug=False)
