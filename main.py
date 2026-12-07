from ollama import Client
from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI()


class Character(BaseModel):
    name: str = Field(min_length=1, max_length=20)
    description: str = Field(min_length=10, max_length=1000)


ollama_client = Client(host="http://localhost:11434")
model_name = "qwen3.5:4b"


@app.get("/generate_characters")
def generate_characters():
    response = ollama_client.chat(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "Respond with only valid JSON containing name and description.",
            },
            {
                "role": "user",
                "content": "Generate a unique fantasy character.",
            }
        ],
        format="json",
        think=False,
        options={"num_predict": 300},
    )
    return Character.model_validate_json(response.message.content)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)