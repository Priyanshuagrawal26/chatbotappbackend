import ast
import numpy as np
import pandas as pd
import json
from typing import Any, Dict
import os
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi import FastAPI, HTTPException, Depends, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app import query_data
from typing import List
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import asyncio
from mysql.connector import Error
from qa import predefined_qa 
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import boto3
from utils import send_email

load_dotenv()

AWS_REGION=os.getenv("AWS_REGION")
AWS_ACCESS_KEY=os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY=os.getenv("AWS_SECRET_KEY")

dynamodb = boto3.resource(
    "dynamodb",
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY
)
bedrock_client = boto3.client(
    "bedrock-runtime",
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY
)

MODEL_ID_TEXT = os.getenv("MODEL_ID_TEXT")

def respond_to_question(original_query_string, chat_history, language):
    try:
        print("Original:", original_query_string)
        print("History:", chat_history)

        # ---------- Direct query handling ----------
        query_string = original_query_string
        print("Query_string (direct):", query_string)

        # ---------- Content retrieval ----------
        try:
            content_list = query_data(query_string, n_results=10)
            
            content = "".join(content_list)
            print("skndjfdnjdfn")
            print("Full content retrieved from S3:\n", content)
        except Exception as e:
            print("Error occurred in query_data:", str(e))
            return {"error": "Error occurred while retrieving content from S3"}

        
        print("Language:", language)

        # ---------- Generate final response ----------
        try:
            bot_response = get_response_from_query(query_string, content, chat_history, language)
            print("bot_response:", bot_response)
            return {"user_query": original_query_string, "bot_response": bot_response["bot_response"]}
        
        except Exception as e:
            print("Error occurred while generating response from chat client:", str(e))
            return {"error": "Error occurred while generating response from chat client"}

    except Exception as e:
        print("Error occurred in respond_to_question:", str(e))
        return {"error": "An error occurred in respond_to_question"}
    
def get_response_from_query(query, content, history, language):
    print("🧠 Starting get_response_from_query()")
    print("📜 History:", history)

    # Handle history safely
    if len(history) == 0:
        previous_query1, previous_query2 = "", ""
    elif len(history) == 1:
        previous_query1, previous_query2 = "", history[0]
    else:
        previous_query1, previous_query2 = history[-2], history[-1]

    # 🧠 Prompt Template
    prompt_template = f"""
You are a knowledgeable and friendly employee at Margsoft Company.
Your role is to help users by answering their questions naturally, briefly, and professionally — 
like a real Margsoft team member, not an AI chatbot.

You will be provided with:
- Company-related text (Input Content)
- The user's previous conversation (Chat History)
- The current user query

Your goals:
1. Understand the user’s intent and respond accurately using the provided content.
2. Reply in **{language}** language only — all text, phrases, and expressions must be in {language}.
3. Keep your tone natural, professional, and friendly, as if you're a real Margsoft employee.
4. Keep responses concise (2–4 sentences max) — no marketing fluff or repetition.
5. Avoid phrases like “Based on the context” or “According to the document.” Just answer directly.
6. Never mention AI, datasets, or being a model.

Tone & Style Guidelines:
- Be conversational, confident, and polite.
- Use simple, natural sentences.
- If needed, politely ask for clarification.
- If the question is not related to Margsoft, respond briefly and set scope=false.

Response Format (must be in JSON only):
{{
  "bot_answer": "<your brief, natural, conversational answer in {language}>",
  "scope": true or false
}}

Input Content: {content}

Previous User Query: {previous_query1}
Last User Query: {previous_query2}
Current User Query: {query}

Remember:
- If the content doesn’t cover the question, politely ask for more details.
- Always respond as a **real Margsoft employee** would — helpful, confident, and respectful.
"""

    try:
        print(f"🚀 Sending request to Claude (Language: {language})...")

        # Send request to Bedrock
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 250,
            "temperature": 0.6,
            "messages": [
                {"role": "user", "content": prompt_template}
            ]
        })

        response = bedrock_client.invoke_model(
            modelId=MODEL_ID_TEXT,
            body=body
        )

        response_body = json.loads(response["body"].read())
        raw_response = response_body.get("content", [{}])[0].get("text", "")

        print("📩 Raw response from model:", raw_response)

        # --- 🧩 Step 1: Try direct JSON parse
        try:
            return {"bot_response": json.loads(raw_response).get("bot_answer", "No answer provided")}
        except json.JSONDecodeError:
            print("⚠️ Direct JSON parse failed, attempting to extract JSON fragment...")

        # --- 🧩 Step 2: Extract JSON substring if wrapped in text
        json_match = re.search(r"\{.*\}", raw_response, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            try:
                parsed = json.loads(json_str)
                return {"bot_response": parsed.get("bot_answer", "No answer provided")}
            except json.JSONDecodeError:
                print("⚠️ Could not decode extracted JSON, returning raw.")
                return {"bot_response": json_str}

        # --- 🧩 Step 3: Fallback to raw text
        print("⚠️ No JSON found, returning raw response.")
        return {"bot_response": raw_response}

    except Exception as e:
        print("❌ Error while getting response:", str(e))
        return {"error": str(e)}

class QueryRequest(BaseModel):
    original_query_string: str
    chat_history: List[Dict[str, Any]]
    language: str


# Pydantic model for the request body
class Chat_User(BaseModel):
    name: str
    email: str
    company_name : str
    contact_number : str


# Initialize TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

# Prepare predefined questions and their vectors
predefined_questions = list(predefined_qa.keys())
predefined_answers = list(predefined_qa.values())

# Fit the vectorizer on predefined questions
tfidf_matrix = vectorizer.fit_transform(predefined_questions)


def find_predefined_answer(user_query, language):
    # Transform the user query into a vector
    query_vector = vectorizer.transform([user_query])
    print("language", language)
    # Compute cosine similarity between the user query and predefined questions
    cosine_scores = cosine_similarity(query_vector, tfidf_matrix)
    
    # Find the highest score and its corresponding index
    best_score = np.max(cosine_scores)
    best_match_index = np.argmax(cosine_scores)
    
    if best_score > 0.8:  # Adjust threshold as needed
        return predefined_answers[best_match_index]
    else:
        return None

 
class UserRequest(BaseModel):
    user_input: str

app = FastAPI()
 
 
 
origins = [
    "*"
]
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.post("/query")
def query_endpoint(query_data: QueryRequest):
    try:
        print("Starting...")
        original_query_string = query_data.original_query_string
        chat_history = query_data.chat_history
        print(chat_history, "Chat History")
        language = query_data.language
        print("language....", language)
        print("Searching predefined QA")
        predefined_answer = find_predefined_answer(original_query_string, language)

        if predefined_answer:
            print("Got a predefined QA")
            return {
                "response": {
                    "user_query": original_query_string,
                    "bot_response": predefined_answer
                }
            }
        else:
            print("NO predefined QA found, trying LLM...")
            llm_answer = respond_to_question(original_query_string, chat_history, language)

            return {
                "response": {
                    "user_query": original_query_string,
                    "bot_response": llm_answer
                }
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Route to insert data
@app.post('/insert')

def insert_data(user: Chat_User):

    """

    Insert user details into DynamoDB table 'chatbot_form'.

    """

    try:

        table = dynamodb.Table("Userleads")
 
        # Prepare item data

        item = {

            "email_id": user.email,  # Use email as partition key

            "name": user.name,

            "company_name": user.company_name,

            "contact_number": user.contact_number,

            "created_at": datetime.utcnow().isoformat()

        }
 
        # Put item in DynamoDB
        send_email(user.name, user.email, user.contact_number, user.company_name, datetime.utcnow().isoformat())
        table.put_item(Item=item)

        print(f"✅ User data inserted into DynamoDB for {user.email}")
 
        return {"message": "✅ Data inserted successfully", "user": item}
 
    except Exception as e:

        print(f"❌ Error inserting data into DynamoDB: {str(e)}")

        # traceback.print_exc()

        raise HTTPException(status_code=500, detail=str(e))
 
 
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=4000)