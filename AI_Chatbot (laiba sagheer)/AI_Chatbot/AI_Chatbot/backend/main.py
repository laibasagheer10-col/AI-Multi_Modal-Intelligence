from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests




app = FastAPI(title="AI Chatbot API")




app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:latest"




class ChatRequest(BaseModel):
    message: str




@app.get("/")
def home():
    return {
        "message": "AI Chatbot Backend is running!"
    }




@app.post("/chat")
def chat(request: ChatRequest):

    
    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    
    prompt = f"""
You are a helpful AI assistant.

Answer the user's question clearly and accurately.
Do not make up information.

User question:
{request.message}
"""

    try:

        
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        
        response.raise_for_status()

        
        data = response.json()

        
        return {
            "user_message": request.message,
            "answer": data["response"]
        }

    
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Please start Ollama."
        )

    
    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="Ollama took too long to respond."
        )

    
    except requests.exceptions.RequestException as e:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama error: {str(e)}"
        )

    # Unexpected response problem
    except (KeyError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="Invalid response received from Ollama."
        )