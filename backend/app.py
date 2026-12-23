import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from functools import lru_cache
from threading import Lock
def normalise(text):

    text = text.translate(str.maketrans(
        "٠١٢٣٤٥٦٧٨٩", "0123456789"))

    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)

    text = re.sub("[أإآ]", "ا", text)

    text = text.replace("ة", "ه").replace("ى", "ي")

    return text.lower()


documents = {

    "N01.1": "تدعم رادار ثلاث طرق للبحث الإخباري.",

    "N01.2": "تدعم رادار طريقتين للبحث الإخباري.",

    "N02.1": "تدعم رادار اللغتين العربية والإنجليزية.",

    "N03.1": "تخضع الأخبار للمراجعة البشرية قبل النشر.",

    "N04.1": "تتضمن رادار ثلاث صلاحيات تحريرية.",

    "N05.1": "Radar supports hybrid search.",

    "N05.2": "Radar supports keyword search only.",

    "N06.1": "Radar monitors local and international news."

}

# Active References

active_refs = [

    "N01.1",
    "N02.1",
    "N03.1",
    "N04.1",
    "N05.1",
    "N06.1"

]

# Given References

given_refs = [

    "N01.1",
    "N01.2",
    "N02.1",
    "N03.1",
    "N04.1",
    "N05.1",
    "N05.2"

]


def tokens(text):

    text = text.lower()

    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)

    text = re.sub(r"[أإآ]", "ا", text)

    return re.findall(r"\w+", text)


CHUNKS = [{"ref": r, "text": documents[r]} for r in active_refs if r in given_refs]
depth = 30
rrf_constant = 60
index = BM25Okapi([tokens(c["text"]) or ["_"] for c in CHUNKS])
def keyword_search(question, k):

    scores = index.get_scores(tokens(question))

    top = sorted(
        range(len(CHUNKS)),
        key=lambda i: -scores[i]
    )[:k]

    return [(scores[i], CHUNKS[i]) for i in top]


def vector_search(question, k):

    query_vector = model.encode(
        question,
        normalize_embeddings=True
    )

    scores = embeddings @ query_vector

    top = np.argsort(-scores)[:k]

    return [(float(scores[i]), CHUNKS[i]) for i in top]

# Hybrid Search

def hybrid_search(question, k):

    keyword_results = keyword_search(question, depth)

    vector_results = vector_search(question, depth)

    scores = {}
    chunks = {}

    for results in [keyword_results, vector_results]:

        for rank, (_, chunk) in enumerate(results, 1):

            ref = chunk["ref"]

            scores[ref] = scores.get(ref, 0) + (
                1 / (rrf_constant + rank)
            )

            chunks[ref] = chunk

    top = sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:k]

    return [(scores[ref], chunks[ref]) for ref in top]


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["https://almuhaini409-byte.github.io"], allow_methods=["POST","GET"], allow_headers=["Content-Type"])
lock = Lock()
@lru_cache(maxsize=1)
def load_models():
    global model, embeddings
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = model.encode([c["text"] for c in CHUNKS], normalize_embeddings=True)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
    return tokenizer, llm
class Chat(BaseModel):
    question: str = Field(min_length=1,max_length=2000)
@app.get("/health")
def health():
    return {"status":"ok"}
@app.post("/chat")
def chat(req: Chat):
    with lock:
        tokenizer,llm=load_models()
        ranked=hybrid_search(normalise(req.question), 4)
        refs={c["ref"]:c["text"] for _,c in ranked}
        prompt="Answer in the question language using only these project references. Cite each claim with [ID]. If insufficient say INSUFFICIENT. No live news claims. "+str(refs)
        messages=[{"role":"system","content":prompt},{"role":"user","content":req.question}]
        inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors="pt",return_dict=True)
        output=llm.generate(**inputs,max_new_tokens=240,do_sample=False)
        answer=tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        ids=re.findall(r"\[(.*?)\]",answer)
        valid=bool(ids) and all(r in refs and r in active_refs and r in given_refs for r in ids)
        return {"answer":answer if valid else "الأدلة أو الاستشهادات غير كافية. / Insufficient evidence or citations.", "references":{r:refs[r] for r in set(ids) if r in refs} if valid else {}, "human_review":True}
