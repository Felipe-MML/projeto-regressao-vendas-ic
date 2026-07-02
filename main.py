import json

from flask import Flask, request, jsonify
from src.preprocessing.preprocessor import DataPreprocessor
from flasgger import Swagger
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Dict, Any
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
swagger = Swagger(app)

with open('metrics/model_comparison.json', 'r') as f:
    results = json.load(f)

MODELS_DIR = "models_saved"
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")
BEST_MODEL_NAME = max(results, key=lambda x: results[x]["r2"])
BEST_MODEL_PATH = os.path.join(MODELS_DIR, f"{BEST_MODEL_NAME}.pkl")

loaded_model = None
loaded_preprocessor = None

def load_model_and_preprocessor():
    global loaded_model, loaded_preprocessor
    
    try:
        if os.path.exists(BEST_MODEL_PATH):
            loaded_model = joblib.load(BEST_MODEL_PATH)
            logger.info(f"Modelo carregado: {BEST_MODEL_NAME}")
        else:
            logger.warning(f"Modelo não encontrado: {BEST_MODEL_PATH}")
        
        if os.path.exists(PREPROCESSOR_PATH):
            loaded_preprocessor = DataPreprocessor()
            loaded_preprocessor.load_preprocessor(PREPROCESSOR_PATH)
            logger.info("Preprocessador carregado")
        else:
            logger.warning(f"Preprocessador não encontrado: {PREPROCESSOR_PATH}")
    except Exception as e:
        logger.error(f"Erro ao carregar modelo/preprocessador: {str(e)}")


@app.route("/", methods=["GET"])
def index():
    """
    Endpoint raiz da API.
    ---
    tags:
      - Info
    responses:
      200:
        description: Informações sobre a API
    """
    return jsonify({
        "message": "API de Previsão de Vendas Rossmann",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "swagger": "/apidocs"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    """
    Verificar saúde da API.
    ---
    tags:
      - Info
    responses:
      200:
        description: Status da API
    """
    model_status = "loaded" if loaded_model is not None else "not_loaded"
    preprocessor_status = "loaded" if loaded_preprocessor is not None else "not_loaded"
    
    return jsonify({
        "status": "healthy",
        "model": model_status,
        "preprocessor": preprocessor_status
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
Fazer previsão de vendas.
---
tags:
  - Prediction
parameters:
  - name: body
    in: body
    required: true
    schema:
      type: object
      properties:
        Store:
          type: integer
          example: 1
        DayOfWeek:
          type: integer
          example: 5
        Date:
          type: string
          format: date
          example: "2015-07-31"
        Customers:
          type: integer
          example: 555
        Open:
          type: integer
          example: 1
        Promo:
          type: integer
          example: 1
        StateHoliday:
          type: integer
          example: 0
        SchoolHoliday:
          type: integer
          example: 1
        StoreType:
          type: string
          example: "c"
        Assortment:
          type: string
          example: "a"
        CompetitionDistance:
          type: integer
          example: 1270
        CompetitionOpenSinceMonth:
          type: integer
          example: 9
        CompetitionOpenSinceYear:
          type: integer
          example: 2008
        Promo2:
          type: integer
          example: 0
        Promo2SinceWeek:
          type: integer
          example: 0
        Promo2SinceYear:
          type: integer
          example: 0
        PromoInterval:
          type: string
          example: 0
      required:
        - Store
        - DayOfWeek
        - Date
        - Customers
        - Open
        - Promo
        - StateHoliday
        - SchoolHoliday
        - StoreType
        - Assortment
        - CompetitionDistance
        - CompetitionOpenSinceMonth
        - CompetitionOpenSinceYear
        - Promo2
        - Promo2SinceWeek
        - Promo2SinceYear
        - PromoInterval
responses:
  200:
    description: Previsão realizada com sucesso
    schema:
      type: object
      properties:
        predicted_sales:
          type: number
          example: 5263.45
        model:
          type: string
          example: "xgboost"
        status:
          type: string
          example: "success"
  400:
    description: Erro na requisição
  500:
    description: Erro no servidor
"""
    try:
        if loaded_model is None:
            return jsonify({"error": "Modelo não carregado"}), 500
        
        data = request.get_json()
       
        required_fields = [
            "Store", "DayOfWeek", "Customers", "Open", "Promo",
            "StateHoliday", "SchoolHoliday", "StoreType", "Assortment",
            "CompetitionDistance"
        ]
        
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({
                "error": f"Campos obrigatórios faltando: {missing_fields}"
            }), 400
        
        input_df = pd.DataFrame([data])

        input_df = loaded_preprocessor.handle_missing_values(input_df)
        input_df = loaded_preprocessor.encode_categorical_features(input_df, fit=False)
        input_df = loaded_preprocessor.normalize_numeric_features(input_df, fit=False)
        
        prediction = loaded_model.predict(input_df)[0]
        
        prediction = max(0, prediction)
        
        return jsonify({
            "predicted_sales": float(prediction),
            "model": BEST_MODEL_NAME,
            "status": "success",
            "input": data
        }), 200
    
    except Exception as e:
        logger.error(f"Erro na previsão: {str(e)}")
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 500


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
Fazer previsões em lote.
---
tags:
  - Prediction
parameters:
  - name: body
    in: body
    required: true
    schema:
      type: object
      properties:
        data:
          type: array
          items:
            type: object
            properties:
              Store:
                type: integer
                example: 1
              DayOfWeek:
                type: integer
                example: 5
              Date:
                type: string
                format: date
                example: "2015-07-31"
              Customers:
                type: integer
                example: 555
              Open:
                type: integer
                example: 1
              Promo:
                type: integer
                example: 1
              StateHoliday:
                type: string
                example: "0"
              SchoolHoliday:
                type: integer
                example: 1
              StoreType:
                type: string
                example: "c"
              Assortment:
                type: string
                example: "a"
              CompetitionDistance:
                type: integer
                example: 1270
              CompetitionOpenSinceMonth:
                type: integer
                example: 9
              CompetitionOpenSinceYear:
                type: integer
                example: 2008
              Promo2:
                type: integer
                example: 0
              Promo2SinceWeek:
                type: integer
                example: 0
              Promo2SinceYear:
                type: integer
                example: 0
              PromoInterval:
                type: string
                example: "0"
            required:
              - Store
              - DayOfWeek
              - Date
              - Customers
              - Open
              - Promo
              - StateHoliday
              - SchoolHoliday
              - StoreType
              - Assortment
              - CompetitionDistance
              - CompetitionOpenSinceMonth
              - CompetitionOpenSinceYear
              - Promo2
              - Promo2SinceWeek
              - Promo2SinceYear
              - PromoInterval
          example:
            - Store: 1
              DayOfWeek: 5
              Date: "2015-07-31"
              Customers: 555
              Open: 1
              Promo: 1
              StateHoliday: 0
              SchoolHoliday: 1
              StoreType: "c"
              Assortment: "a"
              CompetitionDistance: 1270
              CompetitionOpenSinceMonth: 9
              CompetitionOpenSinceYear: 2008
              Promo2: 0
              Promo2SinceWeek: 0
              Promo2SinceYear: 0
              PromoInterval: 0
responses:
  200:
    description: Previsões realizadas com sucesso
    schema:
      type: object
      properties:
        predictions:
          type: array
          items:
            type: number
          example:
            - 5263.45
        model:
          type: string
          example: "xgboost"
        status:
          type: string
          example: "success"
  400:
    description: Erro na requisição
  500:
    description: Erro no servidor
"""
    try:
        if loaded_model is None:
            return jsonify({"error": "Modelo não carregado"}), 500
        
        data = request.get_json()
        
        if "data" not in data or not isinstance(data["data"], list):
            return jsonify({"error": "Campo 'data' deve ser uma lista"}), 400
        
        input_df = pd.DataFrame(data["data"])

        input_df = loaded_preprocessor.handle_missing_values(input_df)
        input_df = loaded_preprocessor.encode_categorical_features(input_df, fit=False)
        input_df = loaded_preprocessor.normalize_numeric_features(input_df, fit=False)
        
        predictions = loaded_model.predict(input_df)
        predictions = np.maximum(predictions, 0)  
        
        return jsonify({
            "predictions": [float(p) for p in predictions],
            "count": len(predictions),
            "model": BEST_MODEL_NAME,
            "status": "success"
        }), 200
    
    except Exception as e:
        logger.error(f"Erro na previsão em lote: {str(e)}")
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 500


@app.route("/model_info", methods=["GET"])
def model_info():
    """
    Obter informações sobre o modelo.
    ---
    tags:
      - Info
    responses:
      200:
        description: Informações do modelo
    """
    return jsonify({
        "model_name": BEST_MODEL_NAME,
        "model_path": BEST_MODEL_PATH,
        "preprocessor_path": PREPROCESSOR_PATH,
        "status": "loaded" if loaded_model is not None else "not_loaded"
    })


@app.errorhandler(404)
def not_found(error):
    """Handler para 404."""
    return jsonify({"error": "Endpoint não encontrado"}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handler para 500."""
    return jsonify({"error": "Erro interno do servidor"}), 500


if __name__ == "__main__":
    load_model_and_preprocessor()
    
    logger.info("Iniciando API de Previsão de Vendas Rossmann...")
    logger.info("Swagger disponível em: http://localhost:5000/apidocs")
    
    app.run(debug=True, host="0.0.0.0", port=5000)