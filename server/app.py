from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from fastapi import FastAPI

from models import Action
from env import CustomerSupportEnv

app = FastAPI(title="CustomerSupportEnv", version="1.0.0")
_environment = CustomerSupportEnv()


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "environment": "CustomerSupportEnv"}


@app.post("/reset")
def reset(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    task_name = None if not payload else payload.get("task_name")
    try:
        observation = _environment.reset(task_name)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"observation": observation.model_dump()}


@app.post("/step")
def step(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        action = Action.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    observation, reward, done, info = _environment.step(action)
    return {
        "observation": observation.model_dump(),
        "reward": reward,
        "done": done,
        "info": info,
    }


def main():
    import uvicorn

    # This tells the server to run on the Hugging Face port
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
