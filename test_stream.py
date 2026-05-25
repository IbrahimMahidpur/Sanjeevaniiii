import asyncio
from channels.web import stream_response
import httpx
import json

async def main():
    state = {
        "query": "symptoms of malaria?",
        "history": json.dumps([
            {"role": "user", "content": "mujhe bukhaar aa raha h aur ultiya bhi ho rhi . kya ho skta h mujhe?"},
            {"role": "assistant", "content": "Possible Causes\n\nBukhaar + ulti ka combo kaafi common hota hai. Kuch likely reasons ye ho sakte hain:\n\n- Viral gastroenteritis (stomach flu) \n- Food poisoning"}
        ])
    }
    
    async for chunk in stream_response(state):
        try:
            data = chunk.split("data: ")[1].strip()
            if data != "[DONE]":
                parsed = json.loads(data)
                if "token" in parsed:
                    print(parsed["token"], end="", flush=True)
        except Exception:
            pass
            
if __name__ == "__main__":
    asyncio.run(main())
