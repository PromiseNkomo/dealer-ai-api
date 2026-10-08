from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import joblib
import pandas as pd
from datetime import datetime, timedelta
import os
import requests
import hashlib
import uuid
from contextlib import asynccontextmanager

from psycopg_pool import ConnectionPool


# ============================================================
# DATABASE
# ============================================================

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is not set. Create a PostgreSQL database on Render "
        "and add its internal connection string as DATABASE_URL."
    )

db_pool = ConnectionPool(
    DATABASE_URL,
    min_size=1,
    max_size=10,
    open=False,
)


def init_database():
    with db_pool.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id BIGSERIAL PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    token TEXT,
                    plan TEXT DEFAULT 'free',
                    usage_count INTEGER DEFAULT 0,
                    is_active INTEGER DEFAULT 0,
                    expiry_date TIMESTAMP NULL
                )
            """)
        conn.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_pool.open(wait=True)
    init_database()
    yield
    db_pool.close()


app = FastAPI(lifespan=lifespan)


# ============================================================
# CORS
# ============================================================

FRONTEND_URL = os.getenv("FRONTEND_URL", "*")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL] if FRONTEND_URL != "*" else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# BASIC ENDPOINT
# ============================================================

@app.get("/")
def root():
    return {"status": "API is running"}


# ============================================================
# DEBUG ENVIRONMENT
# ============================================================

@app.get("/debug-environment")
def debug_environment():
    import sys
    import sklearn
    import joblib
    import numpy
    import scipy
    import pandas

    return {
        "python": sys.version,
        "sklearn": sklearn.__version__,
        "joblib": joblib.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "sklearn_loss_exists": os.path.exists(
            os.path.join(os.path.dirname(sklearn.__file__), "_loss")
        )
    }


# ============================================================
# CONSTANTS
# ============================================================

EXCHANGE_RATE = 18
FREE_LIMIT = 5


# ============================================================
# DEBUG MODEL
# ============================================================

@app.get("/debug-model")
def debug_model():
    filename = "car_price_model.pkl"

    if not os.path.exists(filename):
        return {
            "exists": False,
            "message": "Model file does not exist yet."
        }

    with open(filename, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    return {
        "exists": True,
        "filename": filename,
        "size_bytes": os.path.getsize(filename),
        "sha256": file_hash
    }


# ============================================================
# HELPERS
# ============================================================

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def create_token():
    return str(uuid.uuid4())


def expiry_to_iso(expiry):
    if expiry is None:
        return None

    if isinstance(expiry, datetime):
        return expiry.isoformat()

    return str(expiry)


def get_user(token: str):
    with db_pool.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, email, password, token, plan,
                       usage_count, is_active, expiry_date
                FROM users
                WHERE token = %s
                """,
                (token,)
            )

            user = cursor.fetchone()

            if not user:
                raise HTTPException(
                    status_code=401,
                    detail="Unauthorized"
                )

            user_id = user[0]
            expiry = user[7]

            if expiry and datetime.now() > expiry:
                cursor.execute(
                    """
                    UPDATE users
                    SET is_active = 0,
                        plan = 'free'
                    WHERE id = %s
                    """,
                    (user_id,)
                )

                conn.commit()

                cursor.execute(
                    """
                    SELECT id, email, password, token, plan,
                           usage_count, is_active, expiry_date
                    FROM users
                    WHERE id = %s
                    """,
                    (user_id,)
                )

                user = cursor.fetchone()

            return user


# ============================================================
# MODELS
# ============================================================

class UserAuth(BaseModel):
    email: str
    password: str


class Vehicle(BaseModel):
    manufacturer: Optional[str] = ""
    condition: Optional[str] = ""
    fuel: Optional[str] = ""
    transmission: Optional[str] = ""
    drive: Optional[str] = ""
    type: Optional[str] = ""

    year: Optional[int] = 0
    odometer: Optional[int] = 0
    price: Optional[float] = 0


# ============================================================
# AUTH - SIGNUP
# ============================================================

@app.post("/signup")
def signup(user: UserAuth):
    try:
        with db_pool.connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO users (email, password)
                    VALUES (%s, %s)
                    """,
                    (user.email, hash_password(user.password))
                )

            conn.commit()

        return {"message": "User created"}

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="User already exists"
        )


# ============================================================
# AUTH - LOGIN
# ============================================================

@app.post("/login")
def login(user: UserAuth):
    with db_pool.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id
                FROM users
                WHERE email = %s
                  AND password = %s
                """,
                (user.email, hash_password(user.password))
            )

            u = cursor.fetchone()

            if not u:
                raise HTTPException(
                    status_code=401,
                    detail="Invalid credentials"
                )

            token = create_token()

            cursor.execute(
                """
                UPDATE users
                SET token = %s
                WHERE id = %s
                """,
                (token, u[0])
            )

        conn.commit()

    return {"token": token}


# ============================================================
# CURRENT USER
# ============================================================

@app.get("/me")
def get_me(token: str):
    user = get_user(token)

    return {
        "plan": user[4],
        "usage": user[5],
        "is_active": user[6],
        "expiry": expiry_to_iso(user[7])
    }


# ============================================================
# TEMPORARY MANUAL ACTIVATION
#
# IMPORTANT:
# This endpoint is kept only so we can test the SaaS flow.
# It must be replaced by a protected admin action/payment
# webhook before accepting real customer payments.
# ============================================================

@app.get("/activate")
def activate_user(email: str):
    expiry = datetime.now() + timedelta(days=30)

    with db_pool.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id
                FROM users
                WHERE email = %s
                """,
                (email,)
            )

            user = cursor.fetchone()

            if not user:
                raise HTTPException(
                    status_code=404,
                    detail="User not found"
                )

            cursor.execute(
                """
                UPDATE users
                SET plan = 'pro',
                    is_active = 1,
                    expiry_date = %s
                WHERE email = %s
                """,
                (expiry, email)
            )

        conn.commit()

    return {"message": f"{email} activated"}


# ============================================================
# MODEL FILES
# ============================================================

PRICE_MODEL_ID = "11b8EYK2lhqNI0KCvceh-_BpNtyQ3poTk"
SPEED_MODEL_ID = "19eOVHDOqWFCi-U_vfKvAEEplQmhgqFFq"
COLUMNS_MODEL_ID = "1juBiA4Zaoh6FLrbMayZYVaxY63CjHLQ8"


def download_file(file_id, filename):
    URL = "https://drive.google.com/uc?export=download"

    response = requests.get(
        URL,
        params={"id": file_id},
        stream=True,
        timeout=60
    )

    response.raise_for_status()

    temp_filename = filename + ".tmp"

    with open(temp_filename, "wb") as f:
        for chunk in response.iter_content(8192):
            if chunk:
                f.write(chunk)

    os.replace(temp_filename, filename)

    print(
        f"Downloaded {filename}: "
        f"{os.path.getsize(filename)} bytes"
    )


price_model = None
speed_model = None
model_columns = None


def load_models():
    global price_model, speed_model, model_columns

    try:
        if (
            price_model is None
            or speed_model is None
            or model_columns is None
        ):
            print("=== DEALERNEXUS MODEL LOADING START ===")

            print("Downloading/loading price model...")
            download_file(PRICE_MODEL_ID, "car_price_model.pkl")

            print("Downloading/loading speed model...")
            download_file(SPEED_MODEL_ID, "speed_model.pkl")

            print("Downloading/loading model columns...")
            download_file(COLUMNS_MODEL_ID, "model_columns.pkl")

            print("Loading car_price_model.pkl...")
            price_model = joblib.load("car_price_model.pkl")

            print("Loading speed_model.pkl...")
            speed_model = joblib.load("speed_model.pkl")

            print("Loading model_columns.pkl...")
            model_columns = joblib.load("model_columns.pkl")

            print("=== ALL MODELS LOADED SUCCESSFULLY ===")

        return price_model, speed_model, model_columns

    except Exception as e:
        print("=== DEALERNEXUS MODEL LOADING ERROR ===")
        print(type(e).__name__)
        print(str(e))
        raise


def build_price_features(df, model_columns):
    X = pd.DataFrame(
        0,
        index=df.index,
        columns=model_columns
    )

    X["year"] = df["year"]
    X["odometer"] = df["odometer"]
    X["car_age"] = df["car_age"]

    for col in [
        "manufacturer",
        "condition",
        "fuel",
        "transmission",
        "drive",
        "type"
    ]:
        for i, val in df[col].fillna("").items():
            feature = f"{col}_{str(val).lower()}"

            if feature in X.columns:
                X.loc[i, feature] = 1

    return X[model_columns]


# ============================================================
# ANALYZE
# ============================================================

@app.post("/analyze")
def analyze_vehicle(data: Vehicle, token: str):
    user = get_user(token)

    if user[6] == 0:
        if user[5] >= FREE_LIMIT:
            raise HTTPException(
                status_code=403,
                detail="Free limit reached. Upgrade required."
            )

    price_model, speed_model, model_columns = load_models()

    df = pd.DataFrame([data.dict()])

    df["car_age"] = datetime.now().year - df["year"]

    price_input = build_price_features(df, model_columns)

    predicted_price = float(
        price_model.predict(price_input)[0] * EXCHANGE_RATE
    )

    sell_speed = str(
        speed_model.predict(
            df[["year", "odometer", "car_age"]]
        )[0]
    )

    profit = float(predicted_price - data.price)

    with db_pool.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE users
                SET usage_count = usage_count + 1
                WHERE id = %s
                """,
                (user[0],)
            )

        conn.commit()

    signal = "BUY" if profit > 0 else "AVOID"

    return {
        "manufacturer": data.manufacturer,
        "type": data.type,
        "year": data.year,
        "price": round(data.price, 2),
        "predicted_price": round(predicted_price, 2),
        "profit": round(profit, 2),
        "sell_speed": sell_speed,
        "signal": signal
    }


# ============================================================
# INVENTORY
# ============================================================

@app.post("/inventory")
def analyze_inventory(data: List[Vehicle], token: str):
    user = get_user(token)

    if user[6] == 0:
        raise HTTPException(
            status_code=403,
            detail="Upgrade required for bulk analysis"
        )

    price_model, speed_model, model_columns = load_models()

    results = []

    for vehicle in data:
        try:
            if (
                vehicle.year is None
                or vehicle.odometer is None
                or vehicle.price is None
            ):
                continue

            df = pd.DataFrame([vehicle.dict()])

            df["car_age"] = datetime.now().year - df["year"]

            price_input = build_price_features(
                df,
                model_columns
            )

            predicted_price = float(
                price_model.predict(price_input)[0] * EXCHANGE_RATE
            )

            profit = float(
                predicted_price - vehicle.price
            )

            signal = "BUY" if profit > 0 else "AVOID"

            results.append({
                "manufacturer": str(vehicle.manufacturer),
                "type": str(vehicle.type),
                "year": int(vehicle.year),
                "price": float(vehicle.price),
                "predicted_price": round(predicted_price, 2),
                "profit": round(profit, 2),
                "signal": signal
            })

        except Exception:
            continue

    return results