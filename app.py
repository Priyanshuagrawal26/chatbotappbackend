import os
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
from docx import Document
import boto3
import json
from dotenv import load_dotenv
import io
from typing import Optional, List
import traceback

load_dotenv()
 
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")
BUCKET_NAME = os.getenv("BUCKET_NAME")
S3_EMBED_FOLDER = "embeddings"
 
 
bedrock_client = boto3.client("bedrock-runtime", region_name=AWS_REGION, aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET_KEY)
s3_client = boto3.client(
            "s3",
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET_KEY
        )
 
 
# -------------------------------
# ✅ Function: Build the collection (only once)
# -------------------------------
def chunk_text(text, chunk_size=800, overlap=200):
    """Break text into manageable chunks even for large documents."""
    if not text:
        return []
 
    text = text.strip()
    # Split by paragraphs or sentence breaks first
    paragraphs = text.split("\n")
    chunks = []
    current_chunk = ""
 
    for para in paragraphs:
        if len(current_chunk) + len(para) + 1 <= chunk_size:
            current_chunk += " " + para
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para
 
    if current_chunk:
        chunks.append(current_chunk.strip())
 
    print(f"🧩 Created {len(chunks)} safe chunks (size ≤ {chunk_size}).")
    return chunks
 
 
 
def generate_embedding(text):
    print(f"🧠 Generating embedding for text (len={len(text)} chars)...")
    try:
        response = bedrock_client.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=json.dumps({"inputText": text})
        )
        response_body = json.loads(response["body"].read())
        embedding = response_body.get("embedding") or response_body.get("vector")
 
        if not embedding:
            raise ValueError(f"❌ No embedding found in response: {response_body}")
 
        print("✅ Embedding generated successfully.")
        return embedding
 
    except Exception as e:
        print("❌ Error in generate_embedding():", e)
        traceback.print_exc()
        raise
 
 
def save_embeddings_to_s3(df, file_name):
    print(f"💾 Saving embeddings CSV to S3 bucket '{BUCKET_NAME}' as '{file_name}' ...")
    try:
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        s3_key = f"{S3_EMBED_FOLDER}/{file_name}"
        s3_client.put_object(Bucket=BUCKET_NAME, Key=s3_key, Body=csv_buffer.getvalue())
        print(f"✅ Saved embeddings to s3://{BUCKET_NAME}/{s3_key}")
        return s3_key
    except Exception as e:
        print("❌ Error in save_embeddings_to_s3():", e)
        traceback.print_exc()
        raise
 
def query_data(query_text, n_results=10, s3_key="embeddings/About MARGSOFT_embeddings.csv"):
    """
    Combines loading embeddings from S3 and searching top relevant chunks.
    Returns a list of top matching text chunks based on cosine similarity.
    """
    try:
        print(f"📥 Loading embeddings from s3://{BUCKET_NAME}/{s3_key}")
        # -------------------------------
        # Load the embeddings DataFrame from S3
        # -------------------------------
        response = s3_client.get_object(Bucket=BUCKET_NAME, Key=s3_key)
        df = pd.read_csv(io.BytesIO(response["Body"].read()))

        # Parse stored embeddings from JSON strings
        df["embedding"] = df["embedding"].apply(lambda x: np.array(json.loads(x)))
        print(f"✅ Loaded {len(df)} embeddings from S3.")

        # -------------------------------
        # Generate embedding for query text
        # -------------------------------
        print(f"\n🔍 Searching top {n_results} chunks for query: '{query_text}'")
        query_emb = np.array(generate_embedding(query_text)).reshape(1, -1)

        # -------------------------------
        # Compute cosine similarity
        # -------------------------------
        vectors = np.vstack(df["embedding"].values)
        scores = cosine_similarity(query_emb, vectors)[0]

        # -------------------------------
        # Select top-k most similar chunks
        # -------------------------------
        top_indices = np.argsort(scores)[-n_results:][::-1]
        top_chunks = df.iloc[top_indices]["text_chunk"].tolist()

        print(f"✅ Retrieved top {n_results} context chunks.")
        return top_chunks

    except Exception as e:
        print("❌ Error in query_chroma():", e)
        traceback.print_exc()
        return []
 

# # ✅ File path
# file_path = r"C:\Users\PriyanshuAgrawal\Desktop\MBotPro_Margosoft\About MARGSOFT.docx"

# print(f"📄 Loading file: {file_path}")

# # ✅ Open file correctly and read contents as bytes
# with open(file_path, "rb") as f:
#     contents = f.read()

# # ✅ Load DOCX using python-docx
# doc = Document(io.BytesIO(contents))
# text = "\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])

# if not text.strip():
#     print("⚠️ Document has no readable text.")
# else:
#     print("✅ Document text extracted successfully.")

# # ✅ Chunk text
# chunks = chunk_text(text)
# embeddings = []

# print(f"📚 Total chunks: {len(chunks)}")

# for i, c in enumerate(chunks):
#     print(f"🧩 Generating embedding for chunk {i+1}/{len(chunks)}")
#     emb = generate_embedding(c)  # <-- Use your Titan embedding function
#     embeddings.append(json.dumps(emb))

# # ✅ Create DataFrame of chunks + embeddings
# df = pd.DataFrame({
#     "text_chunk": chunks,
#     "embedding": embeddings
# })

# # ✅ Generate S3 key (filename)
# s3_key = f"{os.path.splitext(os.path.basename(file_path))[0]}_embeddings.csv"

# # ✅ Upload to S3
# s3_key = save_embeddings_to_s3(df, s3_key)
# print(f"✅ Upload and embedding generation complete. S3 key: {s3_key}")