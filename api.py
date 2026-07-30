import json
from json import JSONDecodeError
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(
    title="Ionosphere Analog/Digital Results API",
    version="1.0.0",
)

# Allows a browser frontend to request the results.
# Replace "*" with the frontend URL before production deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)

RESULTS_PATH = Path(__file__).resolve().with_name("latest_results.json")


@app.get("/")
def root() -> dict[str, str]:
    return {
        "status": "online",
        "results_endpoint": "/results",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "results_available": RESULTS_PATH.exists(),
    }


@app.get("/results")
def get_results() -> JSONResponse:
    if not RESULTS_PATH.exists():
        return JSONResponse(
            status_code=404,
            content={
                "status": "no_results_yet",
                "message": "Run the full comparison training program first.",
            },
            headers={"Cache-Control": "no-store"},
        )

    try:
        results = json.loads(
            RESULTS_PATH.read_text(encoding="utf-8")
        )
    except JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail="latest_results.json contains invalid or incomplete JSON.",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="The results file could not be read.",
        ) from exc

    return JSONResponse(
        content={
            "status": "success",
            "results": results,
        },
        headers={"Cache-Control": "no-store"},
    )
