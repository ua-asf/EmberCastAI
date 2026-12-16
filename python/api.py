# the web server the gui talks to. the gui posts a fire outline + an earthdata login and a date.
# this streams progress lines back while wkt_processing builds the inputs and runs the model, then
# sends the prediction images as the last line. start it with 'entrypoint api'.

import asyncio
import json
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib/"  # writable in Docker
from wkt_processing import process

app = FastAPI()
# any origin can call it so the gui works from github pages or localhost
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


class ProcessWKTRequest(BaseModel):
    username: str
    password: str
    date_str: str
    wkt_points: list[list[tuple[float, float]]]


def _process(req: ProcessWKTRequest, queue=None):
    return process(req.username, req.password, req.wkt_points, req.date_str, queue=queue)


@app.get("/")  # check for the docker compose
def root():
    return {"Hello": "World"}


@app.post("/process_wkt_streaming")
async def process_wkt_streaming(req: ProcessWKTRequest):
    return StreamingResponse(streaming_wkt(req), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})


async def streaming_wkt(req: ProcessWKTRequest):
    # progress messages go through the queue and the result comes last
    queue = asyncio.Queue()
    task = asyncio.create_task(_process(req, queue))  # process is async so it fills the queue as it goes
    try:
        while not task.done() or not queue.empty():
            try:
                yield f"{await asyncio.wait_for(queue.get(), timeout=0.1)}\n\n"  # blank line ends a message
            except asyncio.TimeoutError:
                pass
        if task.exception():
            yield f"error:{json.dumps({'error': str(task.exception())})}\n\n"
        else:
            dims, original, results, dem = task.result()
            yield f"image:{json.dumps({'dims': dims, 'original': original, 'results': results, 'dem': dem})}\n\n"
    finally:
        task.cancel()  # the gui closed the connection 
