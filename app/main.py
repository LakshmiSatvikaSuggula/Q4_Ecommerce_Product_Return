import logging, time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from app.model import get_model
from app.schemas import OrderIn, PredictionOut, BatchRequest, HealthOut

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("return-api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading model artifacts...")
    get_model()
    log.info("Model ready.")
    yield

app = FastAPI(title="E-commerce Return Prediction API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    log.info(f"{request.method} {request.url.path} -> {resp.status_code} ({ms:.1f}ms)")
    return resp

@app.get("/health", response_model=HealthOut, tags=["ops"])
def health():
    try:
        m = get_model()
        return HealthOut(status="ok", model_loaded=True, feature_count=len(m.feature_cols), version="1.0.0")
    except Exception:
        return HealthOut(status="degraded", model_loaded=False, feature_count=0, version="1.0.0")

@app.post("/predict", response_model=PredictionOut, tags=["predict"])
def predict(order: OrderIn):
    try:
        return PredictionOut(**get_model().predict([order.model_dump()])[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=list[PredictionOut], tags=["predict"])
def predict_batch(payload: BatchRequest):
    if not payload.orders:
        raise HTTPException(status_code=400, detail="orders list is empty")
    try:
        return [PredictionOut(**r) for r in get_model().predict([o.model_dump() for o in payload.orders])]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))s
@app.get("/version", tags=["ops"])
def version():
    return {"version": app.version, "status": "stable", "new_feature": True}