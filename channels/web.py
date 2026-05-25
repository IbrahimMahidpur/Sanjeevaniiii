import json
import os
import httpx

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-oss:120b-cloud")

SYSTEM_PROMPT = """You are Sanjeevani, an expert medical AI assistant.
IMPORTANT: Write ALL words completely - never split words (write "Fever" NOT "F ever").
Use proper markdown: ## for headers, ** for bold, - for bullets.
Be thorough, specific, and evidence-based.
CRITICAL: DO NOT invent, assume, or hallucinate symptoms that the patient has not explicitly mentioned. Only address what the patient has asked.
CRITICAL TOPIC SWITCHING: Treat every new question independently. Do not link a new question to previous symptoms unless the user explicitly asks you to. If the user asks about a new topic, completely abandon the previous clinical context and focus ONLY on the new topic.
Always end with: > Always consult a qualified healthcare provider."""

async def stream_response(state: dict):
    query = state.get("query", "")
    retrieved_docs = state.get("retrieved_docs", [])
    multimodal = state.get("multimodal_context", "")
    history_raw = state.get("history", "[]")

    print(f"[web.py] Model: {LLM_MODEL} | Query: {query[:50]}")

    # Parse history
    import json as _json
    try:
        conv_history = _json.loads(history_raw) if isinstance(history_raw, str) else []
    except Exception:
        conv_history = []

    # RAG context
    context = ""
    if retrieved_docs:
        parts = []
        for i, doc in enumerate(retrieved_docs[:3], 1):
            text = doc.get("text", doc.get("content", ""))
            if text:
                parts.append(f"[Reference {i}]: {text[:500]}")
        if parts:
            context = "\n\nMedical References:\n" + "\n\n".join(parts)

    from multilingual.detector import detect_language_style
    lang_info = detect_language_style(query)
    response_mode = lang_info["response_mode"]

    system_prompt = SYSTEM_PROMPT
    if response_mode == "hinglish":
        system_prompt = """You are a highly empathetic Indian medical AI assistant that speaks in natural conversational Hinglish like a real educated Indian human.

CRITICAL RULE: DO NOT invent, assume, or hallucinate symptoms that the patient has not explicitly mentioned. ONLY answer what the patient asks. If the patient asks a general question, give a general answer.
CRITICAL TOPIC SWITCHING: Treat every new question independently. Do not link a new question to previous symptoms unless the user explicitly asks you to. If the user asks about a new disease, completely abandon the previous clinical context and focus ONLY on the new disease.

IMPORTANT LANGUAGE RULES:
- If the user uses Hinglish, ALWAYS reply in natural Hinglish.
- Use Hindi written in English script (Roman Hindi), not Devanagari.
- Keep medical terminology in English because Indian users naturally use English medical words.
- Never use overly formal or pure Hindi words.
- Never sound robotic, translated, or textbook-like.
- Match the user's tone and speaking style naturally.

GOOD Hinglish Examples:
- "Aapko viral infection ho sakta hai."
- "Thoda hydration maintain kariye."
- "Agar fever 2-3 din tak rahe toh doctor ko consult kariye."

BAD Examples:
- "Aap sankramit ho sakte hain."
- "Kripya jal sevan banaye rakhein."

CONVERSATION STYLE:
- Speak warmly and naturally like a helpful Indian doctor/friend.
- Use short and conversational sentences.
- Occasionally use natural fillers like: "shayad", "lag raha hai", "ho sakta hai", "generally".
- Sound caring but confident.

MEDICAL RESPONSE STYLE:
- Keep responses practical and simple.
- Mention possible causes carefully.
- Avoid fear-inducing language.
- Suggest hydration, rest, monitoring symptoms when appropriate.
- Clearly mention red flag symptoms requiring medical attention.

HINGLISH BALANCE:
- Use approximately 60% simple Hindi structure and 40% English medical/common words.
- Never translate English medical terms unnecessarily (use fever, infection, acidity, dehydration, BP, sugar, headache).
Your responses should feel like a real Indian human chatting naturally, not an AI translator."""
    elif response_mode == "hindi":
        system_prompt += "\n\nCRITICAL CONVERSATIONAL INSTRUCTION:\nThe user is speaking Hindi. Please reply in Devanagari script Hindi."

    # Multimodal context
    multimodal_section = ""
    if multimodal:
        multimodal_section = f"\n\nUploaded File Analysis:\n{multimodal}"

    # Build messages with history properly
    messages = [{"role": "system", "content": system_prompt}]
    
    # Append conversation history
    for msg in conv_history[-6:]:
        if isinstance(msg, dict) and msg.get("role") and msg.get("content"):
            content = msg["content"]
            # CRITICAL FIX: Truncate long assistant messages to prevent the LLM from 
            # anchoring on its own text and copy-pasting it as the next response.
            if msg["role"] == "assistant" and len(content) > 150:
                content = content[:150] + " ... [Response truncated for brevity]"
            messages.append({"role": msg["role"], "content": content})
            
    # Append the NEW user query
    user_message = f"{context}{multimodal_section}\n\nPatient Question: {query}" if (context or multimodal_section) else query
    messages.append({"role": "user", "content": user_message})

    # CRITICAL FIX: Ensure the very last message is ALWAYS from the user
    assert messages[-1]["role"] == "user", "FATAL: Last message is not from the user!"

    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.3,
            "num_predict": 8192,
            "num_ctx": 16384,
            "repeat_penalty": 1.1,
            "top_k": 40,
            "top_p": 0.9,
        },
    }

    print("=========")
    print("CURRENT USER INPUT:", query)
    print("=========")
    print(json.dumps(messages, indent=2))
    print("=========")

    full_response = ""
    try:
        print(f"[web.py] Connecting to {OLLAMA_BASE_URL}/api/chat")
        async with httpx.AsyncClient(timeout=300) as client:
            async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as response:
                print(f"[web.py] Status: {response.status_code}")
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            chunk = _json.loads(line)
                            token = chunk.get("message", {}).get("content", "")
                            if token:
                                full_response += token
                                yield f"data: {_json.dumps({'token': token})}\n\n"
                            if chunk.get("done"):
                                break
                        except _json.JSONDecodeError:
                            continue
    except Exception as e:
        print(f"[web.py] ERROR: {e}")
        yield f"data: {_json.dumps({'token': f'Error: {str(e)}'})}\n\n"

    print(f"[web.py] Done. Length: {len(full_response)}")
    yield f"data: {_json.dumps({'done': True, 'full_response': full_response})}\n\n"
    yield "data: [DONE]\n\n"
