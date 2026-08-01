import os
import json
import joblib
import numpy as np
import smtplib
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import train_model

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes and origins

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
models_path = os.path.join(MODEL_DIR, 'models.pkl')
last_prediction_path = os.path.join(MODEL_DIR, 'last_prediction.json')

scaler = None
models = None
last_prediction = None
model_loading_thread = None
model_ready_event = threading.Event()

# Configuration for Real-Time Notifications
SMTP_SERVER = os.environ.get('SMTP_SERVER', 'smtp.gmail.com')
SMTP_PORT = int(os.environ.get('SMTP_PORT', 587))
SENDER_EMAIL = os.environ.get('SENDER_EMAIL', 'gov.sec.command@gmail.com')
SENDER_PASSWORD = os.environ.get('SENDER_PASSWORD', 'your_app_password_here')

TWILIO_ACCOUNT_SID = os.environ.get('TWILIO_ACCOUNT_SID', '')
TWILIO_AUTH_TOKEN = os.environ.get('TWILIO_AUTH_TOKEN', '')
TWILIO_PHONE_NUMBER = os.environ.get('TWILIO_PHONE_NUMBER', '')

def ensure_model_directory():
    os.makedirs(MODEL_DIR, exist_ok=True)


def load_or_train_models():
    """Loads pre-trained AI models and scalers, or trains the pipeline if missing."""
    global scaler, models
    ensure_model_directory()
    if not (os.path.exists(scaler_path) and os.path.exists(models_path)):
        print("[INFO] Model checkpoints not found. Running training pipeline...")
        scaler, models = train_model.train_and_save()
    else:
        scaler = joblib.load(scaler_path)
        models = joblib.load(models_path)
    print("[INFO] AI Infrastructure models and scaler loaded successfully.")
    model_ready_event.set()


def start_model_loader():
    global model_loading_thread
    if model_ready_event.is_set():
        return
    if not (os.path.exists(scaler_path) and os.path.exists(models_path)):
        return
    if model_loading_thread is None or not model_loading_thread.is_alive():
        model_loading_thread = threading.Thread(target=load_or_train_models, daemon=True)
        model_loading_thread.start()


def load_last_prediction_from_disk():
    global last_prediction
    if last_prediction is not None:
        return
    if os.path.exists(last_prediction_path):
        try:
            with open(last_prediction_path, 'r', encoding='utf-8') as f:
                last_prediction = json.load(f)
                print('[INFO] Loaded cached last prediction from disk.')
        except Exception as e:
            print(f'[WARNING] Unable to load last_prediction from disk: {e}')


def save_last_prediction_to_disk(payload):
    ensure_model_directory()
    try:
        with open(last_prediction_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print('[INFO] Persisted last prediction to disk.')
    except Exception as e:
        print(f'[WARNING] Failed to persist last prediction: {e}')


# Start model loading in the background only when model artifacts already exist.
start_model_loader()
load_last_prediction_from_disk()

# NOTE: Do not run `load_or_train_models()` at import time on platforms
# like Render — it may trigger long training or file I/O that prevents
# the webserver from binding to the port. Models are loaded lazily inside
# `handle_prediction_logic()` when a prediction request arrives.

def send_realtime_email(recipient_email, task_name, category, cost):
    """Sends a real-time email dispatch notification using SMTP."""
    try:
        if not SENDER_PASSWORD or SENDER_PASSWORD == 'your_app_password_here':
            print("\n[WARNING] SMTP password is still set to default ('your_app_password_here').")
            print(" -> To receive real emails in Gmail, generate a Google App Password and update SENDER_PASSWORD in app.py or set environment variables.")
            print(" -> Skipping live email send for now.\n")
            return False

        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = recipient_email
        msg['Subject'] = f"🚨 URGENT DISPATCH ORDER: {task_name} [Priority: {category}]"

        body = (
            f"GOVERNMENT SECURITY INFRASTRUCTURE COMMAND CENTER\n"
            f"====================================================\n\n"
            f"OFFICIAL REAL-TIME DISPATCH & REPAIR ORDER\n\n"
            f"Intervention Task: {task_name}\n"
            f"Priority Level: {str(category).upper()}\n"
            f"Estimated Cost Allocation: {cost}\n"
            f"Timestamp: Live System Stream\n\n"
            f"OPERATIONAL INSTRUCTIONS:\n"
            f"The neural monitoring core has flagged critical infrastructure remediation requirements for this sector. Immediate mobilization of engineering squads and required material assets is authorized under GOV.SEC emergency protocols.\n\n"
            f"Please confirm receipt and immediate deployment readiness.\n\n"
            f"---\n"
            f"Command Center Automated Dispatch System"
        )
        msg.attach(MIMEText(body, 'plain'))

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, recipient_email, msg.as_string())
        
        print(f"[SUCCESS] Real-time email dispatched to {recipient_email}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to send real-time email: {str(e)}")
        return False

def send_realtime_sms(recipient_phone, task_name, category, cost):
    """Sends a real-time SMS dispatch notification using Twilio if configured."""
    try:
        if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN:
            print("[INFO] Twilio credentials not provided. Skipping SMS dispatch.")
            return False
        
        from twilio.rest import Client
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        
        message_body = f"GOV.SEC DISPATCH: Task '{task_name}' [{str(category).upper()}]. Cost: {cost}. Immediate mobilization required."
        
        message = client.messages.create(
            body=message_body,
            from_=TWILIO_PHONE_NUMBER,
            to=recipient_phone
        )
        print(f"[SUCCESS] Real-time SMS dispatched to {recipient_phone} (SID: {message.sid})")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to send real-time SMS: {str(e)}")
        return False

def generate_mitigation_plan(data, risks):
    """Generates a dynamic engineering and congestion reduction action plan based on telemetry."""
    plan = {
        "bridge_actions": [],
        "road_actions": [],
        "flood_actions": [],
        "landslide_actions": [],
        "congestion_actions": []
    }
    
    bridge_name = data.get('bridge_name', 'Specified Bridge')
    bridge_address = data.get('bridge_address', 'Registered Location')

    corrosion = float(data.get('corrosion_index', 0.5))
    freight = float(data.get('daily_freight_tons', 5000))
    scour = float(data.get('scour_depth_m', 2.0))
    expansion_wear = float(data.get('expansion_joint_wear_pct', 30.0))
    seismic_rating = float(data.get('seismic_zone_rating', 3.0))

    if risks['bridge_overload']['probability'] > 40 or float(data.get('bridge_age_years', 20)) > 40 or corrosion > 0.7 or freight > 15000:
        plan["bridge_actions"].extend([
            f"[{bridge_name} - {bridge_address}] Enforce strict weight limits (ban heavy freight trucks > 20 tons due to high corrosion/freight load).",
            f"Deploy acoustic emission and vibration sensors (Seismic Zone Rating: {seismic_rating}) for real-time structural health monitoring.",
            f"Schedule immediate load-bearing inspection and composite fiber retrofitting (Scour depth: {scour}m, Expansion wear: {expansion_wear}%)."
        ])
    else:
        plan["bridge_actions"].append(f"[{bridge_name}] Routine structural monitoring; current load parameters, corrosion index, and span stability remain secure.")

    if risks['road_deterioration']['probability'] > 40 or float(data.get('road_material_quality', 0.8)) < 0.6:
        plan["road_actions"].extend([
            "Initiate polymer-modified asphalt resurfacing to prevent thermal cracking.",
            "Implement axle-load checkpoints to prevent overloaded vehicles from accelerating rutting.",
            "Upgrade sub-base drainage systems to mitigate water infiltration damage."
        ])
    else:
        plan["road_actions"].append("Standard surface sealing and friction testing schedule sufficient.")

    if risks['flood_impact']['probability'] > 40 or float(data.get('rainfall_mm', 50)) > 100:
        plan["flood_actions"].extend([
            "Clear storm drains, culverts, and urban drainage channels immediately.",
            "Deploy automated flood barriers and emergency mobile pumping units at low-elevation sectors.",
            "Issue early warning advisory for low-lying corridor bypasses."
        ])
    else:
        plan["flood_actions"].append("Drainage systems operating within normal capacity thresholds.")

    if risks['landslide_risk']['probability'] > 40 or float(data.get('soil_saturation', 40)) > 70:
        plan["landslide_actions"].extend([
            "Install geotextile slope stabilization mats and rockfall netting along high-elevation cuttings.",
            "Implement temporary lane closures on hillside routes during heavy precipitation.",
            "Monitor pore-water pressure via piezometers installed along critical retaining walls."
        ])
    else:
        plan["landslide_actions"].append("Slope telemetry indicates secure stability index.")

    if risks['traffic_vulnerability']['probability'] > 40 or float(data.get('traffic_density', 5000)) > 8000:
        plan["congestion_actions"].extend([
            "Activate Dynamic Toll Pricing to discourage non-essential peak-hour vehicle entries.",
            "Synchronize intelligent traffic control signals (Adaptive Signal Control Technology) to flush bottlenecks.",
            "Reroute commercial freight traffic via outer municipal ring roads.",
            "Deploy dynamic message signs (DMS) recommending public transit alternatives."
        ])
    else:
        plan["congestion_actions"].extend([
            "Maintain standard signal timing intervals.",
            "Keep green-wave corridors optimized for steady traffic flow."
        ])

    return plan

def generate_supply_chain_logistics(data, risks):
    """Module 3: Automatically calculates required inventory and performs real-time stock tracking with shortage flags."""
    bridge_prob = risks['bridge_overload']['probability']
    road_prob = risks['road_deterioration']['probability']
    flood_prob = risks['flood_impact']['probability']
    landslide_prob = risks['landslide_risk']['probability']

    polymer_kits_required = int(round(bridge_prob * 0.8 + road_prob * 0.4))
    riprap_tons_required = round(flood_prob * 0.9, 1)
    geotextile_mats_required = int(round(landslide_prob * 1.5))
    asphalt_tons = round(road_prob * 14.2, 1)
    concrete_tons = round(bridge_prob * 9.5, 1)
    heavy_machinery = int(max(2, np.ceil((bridge_prob + road_prob) / 25)))

    warehouse_stock = {
        "polymer_injection_kits": 45,
        "riprap_stones_tons": 60.0,
        "geotextile_mats": 120,
        "asphalt_tons": 500.0,
        "concrete_tons": 350.0,
        "heavy_machinery_units": 10
    }

    shortage_flags = []
    if polymer_kits_required > warehouse_stock["polymer_injection_kits"]:
        shortage_flags.append(f"CRITICAL SHORTAGE: Polymer Injection Kits required ({polymer_kits_required}) exceed available warehouse inventory ({warehouse_stock['polymer_injection_kits']}). Immediate procurement required.")
    if riprap_tons_required > warehouse_stock["riprap_stones_tons"]:
        shortage_flags.append(f"SHORTAGE WARNING: Riprap Armor Stones required ({riprap_tons_required}T) exceed stock ({warehouse_stock['riprap_stones_tons']}T).")
    if geotextile_mats_required > warehouse_stock["geotextile_mats"]:
        shortage_flags.append(f"SHORTAGE WARNING: Geotextile Slope Mats required ({geotextile_mats_required}) exceed stock ({warehouse_stock['geotextile_mats']}).")

    return {
        "required_inventory": {
            "polymer_injection_kits": polymer_kits_required,
            "riprap_stones_tons": riprap_tons_required,
            "geotextile_mats": geotextile_mats_required,
            "asphalt_tons": asphalt_tons,
            "concrete_tons": concrete_tons,
            "heavy_machinery_units": heavy_machinery
        },
        "warehouse_stock": warehouse_stock,
        "shortage_flags": shortage_flags
    }

def generate_financial_ledger(data, risks):
    """Module 5: Dynamic Financial Ledger & Budget Forecasting based on shifting risk probabilities."""
    bridge_prob = risks['bridge_overload']['probability']
    road_prob = risks['road_deterioration']['probability']
    flood_prob = risks['flood_impact']['probability']
    landslide_prob = risks['landslide_risk']['probability']
    traffic_prob = risks['traffic_vulnerability']['probability']
    
    risk_factor = (bridge_prob + road_prob + flood_prob + landslide_prob + traffic_prob) / 5.0
    total_budget_inr = round(3500000 + (risk_factor / 100.0) * 15000000, 2)

    total_weight = bridge_prob + road_prob + flood_prob + landslide_prob + traffic_prob + 1e-5
    structural_share = round(total_budget_inr * (bridge_prob / total_weight), 2)
    road_share = round(total_budget_inr * (road_prob / total_weight), 2)
    flood_share = round(total_budget_inr * (flood_prob / total_weight), 2)
    geotechnical_share = round(total_budget_inr * (landslide_prob / total_weight), 2)
    traffic_share = round(total_budget_inr * (traffic_prob / total_weight), 2)

    if risk_factor > 40:
        emergency_cost = round(total_budget_inr * 0.70, 2)
        preventative_cost = round(total_budget_inr * 0.30, 2)
        strategy_rationale = "Elevated threat index dictates heavy allocation toward urgent emergency interventions and structural retrofitting."
    else:
        emergency_cost = round(total_budget_inr * 0.25, 2)
        preventative_cost = round(total_budget_inr * 0.75, 2)
        strategy_rationale = "Nominal risk state allows optimal focus on cost-effective preventative maintenance and routine upkeep."

    return {
        "total_allocated_budget_inr": total_budget_inr,
        "departmental_shares": {
            "structural_engineering_inr": structural_share,
            "road_maintenance_inr": road_share,
            "flood_defense_inr": flood_share,
            "geotechnical_mitigation_inr": geotechnical_share,
            "traffic_control_inr": traffic_share
        },
        "cost_projections": {
            "emergency_repairs_inr": emergency_cost,
            "preventative_maintenance_inr": preventative_cost,
            "strategy_rationale": strategy_rationale
        }
    }

def generate_resource_allocation(data, risks):
    """Computes legacy repair budgets, material tonnages, and priority queues."""
    bridge_prob = risks['bridge_overload']['probability']
    road_prob = risks['road_deterioration']['probability']
    flood_prob = risks['flood_impact']['probability']
    landslide_prob = risks['landslide_risk']['probability']
    traffic_prob = risks['traffic_vulnerability']['probability']
    
    bridge_name = data.get('bridge_name', 'Target Infrastructure')

    base_cost = 35000
    risk_factor = (bridge_prob + road_prob + flood_prob + landslide_prob + traffic_prob) / 5.0
    estimated_budget_usd = base_cost + (risk_factor * 4500)
    estimated_budget_inr = round(estimated_budget_usd * 83.0, 2)
    
    priority_queue = []
    
    if bridge_prob > 40:
        priority_queue.append({"task": f"[{bridge_name}] Bridge Load Restructuring & Fiber Retrofit", "category": "Urgent", "cost": "₹45,84,000"})
    else:
        priority_queue.append({"task": f"[{bridge_name}] Routine Bridge Pier & Bearing Inspection", "category": "Routine", "cost": "₹1,89,400"})
        
    if road_prob > 40:
        priority_queue.append({"task": "Polymer Asphalt Overlay & Rutting Repair", "category": "Urgent", "cost": "₹28,63,500"})
    else:
        priority_queue.append({"task": "Micro-surfacing & Friction Test", "category": "Routine", "cost": "₹2,65,600"})
        
    if flood_prob > 40 or landslide_prob > 40:
        priority_queue.append({"task": "Drainage Unblocking & Geotextile Slope Shielding", "category": "Scheduled", "cost": "₹17,43,000"})
    else:
        priority_queue.append({"task": "Standard Culvert Cleaning", "category": "Routine", "cost": "₹99,600"})

    if traffic_prob > 40:
        priority_queue.append({"task": "Adaptive Signal Synchronization & DMS Deployment", "category": "Scheduled", "cost": "₹12,03,500"})

    return {
        "bridge_name": bridge_name,
        "bridge_address": data.get('bridge_address', ''),
        "estimated_budget_usd": estimated_budget_usd,
        "estimated_budget_inr": estimated_budget_inr,
        "priority_queue": priority_queue
    }

@app.route('/')
@app.route('/index.html')
def index():
    return render_template('index.html')

@app.route('/supply_chain')
@app.route('/supply_chain.html')
def supply_chain():
    return render_template('supply_chain.html')

@app.route('/financial_ledger')
@app.route('/financial_ledger.html')
def financial_ledger():
    return render_template('financial_ledger.html')

@app.route('/resources')
@app.route('/resources.html')
def resources():
    return render_template('resources.html')

@app.route('/geospatial')
@app.route('/map')
@app.route('/geospatial.html')
def geospatial():
    return render_template('index.html')

@app.route('/emergency')
@app.route('/emergency.html')
def emergency():
    return render_template('index.html')

def handle_prediction_logic():
    global scaler, models
    global last_prediction
    start_model_loader()

    if scaler is None or models is None:
        if os.path.exists(scaler_path) and os.path.exists(models_path):
            model_ready_event.wait(timeout=30)
        if scaler is None or models is None:
            load_or_train_models()

    data = request.get_json() or {}
    
    features = np.array([[
        float(data.get('traffic_density', 5000)),
        float(data.get('rainfall_mm', 50)),
        float(data.get('bridge_age_years', 20)),
        float(data.get('road_material_quality', 0.8)),
        float(data.get('soil_saturation', 40)),
        float(data.get('elevation_m', 200)),
        float(data.get('temperature_c', 25)),
        float(data.get('span_length_m', 100)),
        float(data.get('deck_width_m', 12)),
        float(data.get('daily_freight_tons', 5000)),
        float(data.get('foundation_type_score', 0.8)),
        float(data.get('seismic_zone_rating', 3)),
        float(data.get('corrosion_index', 0.4)),
        float(data.get('expansion_joint_wear_pct', 30)),
        float(data.get('scour_depth_m', 2.0)),
        float(data.get('cable_tension_index', 0.8)),
        float(data.get('wind_speed_kmh', 30)),
        float(data.get('drainage_capacity_index', 0.7)),
        float(data.get('load_frequency_hz', 5.0)),
        float(data.get('maintenance_history_score', 0.7)),
        float(data.get('barrier_safety_rating', 0.8))
    ]])
    
    scaled_features = scaler.transform(features)
    
    results = {}
    for target, model in models.items():
        prob = model.predict_proba(scaled_features)[0][1]
        prediction = int(model.predict(scaled_features)[0])
        results[target] = {
            "prediction": prediction,
            "probability": round(float(prob) * 100, 2)
        }
        
    mitigation_plan = generate_mitigation_plan(data, results)
    resource_allocation = generate_resource_allocation(data, results)

    supply_chain_logistics = generate_supply_chain_logistics(data, results)
    financial_ledger = generate_financial_ledger(data, results)

    payload_out = {
        "status": "success",
        "bridge_name": data.get('bridge_name', 'Unspecified Bridge'),
        "bridge_address": data.get('bridge_address', 'Unspecified Address'),
        "payload": data,
        "risks": results,
        "mitigation_plan": mitigation_plan,
        "resource_allocation": resource_allocation,
        "supply_chain_logistics": supply_chain_logistics,
        "financial_ledger": financial_ledger
    }

    # Persist last prediction on server so other pages can fetch it
    last_prediction = payload_out
    save_last_prediction_to_disk(payload_out)

    return jsonify(payload_out)


@app.route('/api/latest_prediction', methods=['GET'])
def latest_prediction():
    global last_prediction
    if last_prediction is None:
        load_last_prediction_from_disk()
    if last_prediction is None:
        return jsonify({"status": "empty", "message": "no prediction available"})
    return jsonify(last_prediction)

@app.route('/predict', methods=['POST'])
@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        return handle_prediction_logic()
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

def handle_dispatch_logic():
    req_data = request.get_json() or {}
    recipient_email = req_data.get('email')
    recipient_phone = req_data.get('phone')
    
    task_name = req_data.get('target_asset') or req_data.get('taskName') or req_data.get('bridge_name', 'General Maintenance Task')
    category = req_data.get('risk_level') or req_data.get('category', 'Routine')
    cost = req_data.get('budget') or req_data.get('cost', '₹0')

    email_status = False
    sms_status = False

    if recipient_email:
        email_status = send_realtime_email(recipient_email, task_name, category, cost)

    if recipient_phone:
        sms_status = send_realtime_sms(recipient_phone, task_name, category, cost)

    return jsonify({
        "status": "success",
        "message": "Real-time dispatch message routines processed.",
        "email_dispatched": email_status,
        "sms_dispatched": sms_status,
        "email": recipient_email,
        "phone": recipient_phone
    })

@app.route('/dispatch', methods=['POST'])
@app.route('/api/dispatch', methods=['POST'])
def dispatch_alert():
    try:
        return handle_dispatch_logic()
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)