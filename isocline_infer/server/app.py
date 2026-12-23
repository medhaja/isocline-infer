import asyncio
import logging
import os
import queue
import time
import uuid

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from fastapi.exceptions import RequestValidationError

from fastapi.responses import (
    JSONResponse,
    StreamingResponse
)

from starlette.background import BackgroundTask

from isocline_infer.server.config import ServerConfig

from isocline_infer.server.worker import InferenceWorker

from isocline_infer.server.protocol import (
    RequestHandle,
    InferenceError
)

from isocline_infer.server.schemas import (
    ChatCompletionRequest,
    CompletionRequest
)

from isocline_infer.server.streaming import (
    IncrementalDetokenizer,
    decode_text,
    usage,
    sse
)


DEBUG_LOGGING = os.environ.get("ISOCLINE_INFER_DEBUG", "0") == "1"

logger = logging.getLogger(__name__)


def parse_stream_flush_ms(value):
    """0 writes every token at once; otherwise group tokens for up to N ms."""

    ms = float(value)

    if not 0 <= ms <= 200:
        raise ValueError(
            "ISOCLINE_INFER_STREAM_FLUSH_MS must be 0..200"
        )

    return ms


STREAM_FLUSH_MS = parse_stream_flush_ms(
    os.environ.get("ISOCLINE_INFER_STREAM_FLUSH_MS", "0")
)


def error_payload(message, code):

    return {
        "error": {
            "message": message,
            "type": (
                "invalid_request_error"
                if code == "invalid_request"
                else "server_error"
            ),
            "param": None,
            "code": code
        }
    }


def error_response(error):

    statuses = {
        "invalid_request": 400,
        "overloaded": 429,
        "unavailable": 503,
        "worker_failed": 503,
        "timeout": 504,
        "cancelled": 409,
        "slow_consumer": 429,
        "inference_error": 500
    }

    headers = {}

    if error.code == "overloaded":
        headers["Retry-After"] = "1"

    return JSONResponse(
        status_code=statuses.get(error.code, 500),
        content=error_payload(
            str(error),
            error.code
        ),
        headers=headers
    )


async def wait_for_disconnect(request):
    """Wait on ASGI receive instead of polling is_disconnected()."""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def wait_for_inference(handle, request):
    """Wait for worker completion or client disconnect without polling."""
    worker_future = asyncio.wrap_future(handle.result)

    # Observe exceptions even if the HTTP client leaves first.
    def observe_exception(future):
        if not future.cancelled():
            future.exception()

    worker_future.add_done_callback(observe_exception)
    # Cancellation of the HTTP waiter must not cancel the worker's Future.
    completion = asyncio.shield(worker_future)
    disconnect = asyncio.create_task(wait_for_disconnect(request))

    try:
        done, _ = await asyncio.wait(
            {completion, disconnect},
            return_when=asyncio.FIRST_COMPLETED
        )
        if completion in done:
            return completion.result()

        # Propagate unexpected ASGI receive errors as well.
        disconnect.result()
        handle.cancel()
        raise InferenceError("Client disconnected", "cancelled")
    finally:
        if not handle.result.done():
            handle.cancel()
        if not completion.done():
            completion.cancel()
        elif not completion.cancelled():
            completion.exception()
        disconnect.cancel()
        await asyncio.gather(disconnect, return_exceptions=True)


def create_app(config=None, worker_factory=InferenceWorker):

    config = config or ServerConfig()

    @asynccontextmanager
    async def lifespan(app):

        worker = worker_factory(config)

        app.state.worker = worker

        worker.start()

        try:

            # Await startup without blocking
            # the HTTP event loop.
            await asyncio.shield(
                asyncio.wrap_future(worker.ready)
            )

            yield

        finally:

            await asyncio.to_thread(
                worker.shutdown
            )

    app = FastAPI(
        title="Isocline Infer",
        version="0.10.0",
        lifespan=lifespan
    )

    @app.exception_handler(InferenceError)
    async def handle_inference_error(request, exc):

        return error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request, exc):

        return JSONResponse(
            status_code=400,
            content=error_payload(
                str(exc),
                "invalid_request"
            )
        )

    @app.get("/health")
    async def health(request: Request):

        stats = request.app.state.worker.stats()

        return JSONResponse(
            status_code=200 if stats["ready"] else 503,
            content={
                "status": (
                    "ok" if stats["ready"] else "unavailable"
                ),
                "model": config.model_name
            }
        )

    @app.get("/metrics")
    async def metrics(request: Request):

        return request.app.state.worker.stats()

    @app.get("/v1/models")
    async def models():

        return {
            "object": "list",
            "data": [
                {
                    "id": config.model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "isocline_infer"
                }
            ]
        }

    @app.delete("/v1/requests/{request_id}")
    async def cancel_request(
        request_id: str,
        request: Request
    ):

        accepted = request.app.state.worker.cancel(
            request_id
        )

        if not accepted:

            return JSONResponse(
                status_code=404,
                content=error_payload(
                    "Active request not found",
                    "not_found"
                )
            )

        return {
            "id": request_id,
            "status": "cancellation_requested"
        }

    async def serve_completion(
        body,
        request,
        is_chat
    ):

        worker = request.app.state.worker

        if body.model != config.model_name:

            raise InferenceError(
                f"Unknown model: {body.model}",
                "invalid_request"
            )

        if body.temperature != 0:

            raise InferenceError(
                "Only greedy sampling is supported",
                "invalid_request"
            )

        if body.top_p != 1:

            raise InferenceError(
                "Only top_p=1 is supported",
                "invalid_request"
            )

        if body.stream_options and not body.stream:

            raise InferenceError(
                "stream_options requires stream=true",
                "invalid_request"
            )

        chat_limit = getattr(
            body,
            "max_completion_tokens",
            None
        )

        if (
            chat_limit is not None
            and body.max_tokens is not None
        ):

            raise InferenceError(
                "Specify only one output token limit",
                "invalid_request"
            )

        max_tokens = (
            chat_limit
            or body.max_tokens
            or 128
        )

        if is_chat:

            messages = [
                message.model_dump()
                for message in body.messages
            ]

            prompt_tokens = await asyncio.to_thread(
                worker.tokenizer.encode_chat,
                messages
            )

        else:

            prompt_tokens = await asyncio.to_thread(
                worker.tokenizer.encode,
                body.prompt
            )

        if await request.is_disconnected():

            raise InferenceError(
                "Client disconnected",
                "cancelled"
            )

        prefix = (
            "chatcmpl-" if is_chat else "cmpl-"
        )

        request_id = (
            prefix + uuid.uuid4().hex
        )

        created = int(time.time())

        handle = RequestHandle(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_tokens,
            stream=body.stream,
            max_buffer=config.max_stream_buffer,
            timeout_seconds=config.request_timeout_seconds
        )

        # Admission happens before response headers
        # are sent, allowing a real HTTP 429.
        if DEBUG_LOGGING:
            print(
                f"SUBMIT START | ID={request_id[-8:]}",
                flush=True
            )

        worker.submit(handle)

        if DEBUG_LOGGING:
            print(
                f"SUBMIT END | ID={request_id[-8:]}",
                flush=True
            )

        headers = {
            "X-Request-ID": request_id
        }

        if body.stream:

            headers.update({
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            })

            return StreamingResponse(
                stream_completion(
                    handle=handle,
                    tokenizer=worker.tokenizer,
                    created=created,
                    model=config.model_name,
                    is_chat=is_chat,
                    include_usage=bool(
                        body.stream_options
                        and body.stream_options.include_usage
                    )
                ),
                media_type="text/event-stream",
                headers=headers,
                background=BackgroundTask(handle.cancel)
            )

        try:

            result = await wait_for_inference(handle, request)

            text = decode_text(
                worker.tokenizer,
                result.token_ids
            )

            if is_chat:

                choice = {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": text
                    },
                    "finish_reason": result.finish_reason,
                    "logprobs": None
                }

            else:

                choice = {
                    "index": 0,
                    "text": text,
                    "finish_reason": result.finish_reason,
                    "logprobs": None
                }

            return JSONResponse(
                headers=headers,
                content={
                    "id": request_id,
                    "object": (
                        "chat.completion"
                        if is_chat
                        else "text_completion"
                    ),
                    "created": created,
                    "model": config.model_name,
                    "choices": [choice],
                    "usage": usage(
                        result.prompt_tokens,
                        len(result.token_ids)
                    )
                }
            )

        finally:

            if not handle.result.done():
                handle.cancel()

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request
    ):

        return await serve_completion(
            body,
            request,
            is_chat=True
        )

    @app.post("/v1/completions")
    async def completions(
        body: CompletionRequest,
        request: Request
    ):

        return await serve_completion(
            body,
            request,
            is_chat=False
        )

    return app


async def stream_completion(
    handle,
    tokenizer,
    created,
    model,
    is_chat,
    include_usage
):

    common = {
        "id": handle.request_id,
        "object": (
            "chat.completion.chunk"
            if is_chat
            else "text_completion"
        ),
        "created": created,
        "model": model
    }

    def chunk(choice):

        result = {
            **common,
            "choices": [choice]
        }

        if include_usage:
            result["usage"] = None

        return sse(result)

    def text_chunk(text):

        choice = {
            "index": 0,
            "finish_reason": None,
            "logprobs": None
        }

        if is_chat:
            choice["delta"] = {"content": text}
        else:
            choice["text"] = text

        return chunk(choice)

    bound = False
    try:
        handle.bind_stream()
        bound = True
        decoder = IncrementalDetokenizer(tokenizer)

        if is_chat:

            yield chunk({
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": None,
                "logprobs": None
            })

        last_activity = time.monotonic()
        flush_seconds = STREAM_FLUSH_MS / 1000
        pending = []
        emitted = False

        while True:

            try:

                token_id = handle.tokens.get_nowait()

                if DEBUG_LOGGING:
                    print(
                        f"CONSUMED | "
                        f"ID={handle.request_id[-8:]} | "
                        f"Token={token_id} | "
                        f"Queue={handle.tokens.qsize()}",
                        flush=True
                    )

            except queue.Empty:

                if handle.result.done():

                    # Recheck after observing terminal
                    # state to avoid losing the final
                    # concurrently published token.
                    if handle.tokens.empty():
                        break

                    continue

                # Sleep until publication/completion, or the SSE heartbeat.
                remaining = 10.0 - (time.monotonic() - last_activity)
                if remaining <= 0:
                    yield ": keep-alive\n\n"
                    last_activity = time.monotonic()
                else:
                    await handle.wait_for_stream_activity(remaining)
                    if emitted and flush_seconds and not handle.result.done():
                        # Let a few tokens queue up, then send them together.
                        # The first token is never delayed.
                        await asyncio.sleep(flush_seconds)
                continue

            if DEBUG_LOGGING:
                print(
                    f"DECODE START | ID={handle.request_id[-8:]}",
                    flush=True
                )

            delta = decoder.push(token_id)

            if DEBUG_LOGGING:
                print(
                    f"DECODE END | ID={handle.request_id[-8:]}",
                    flush=True
                )

            if delta:

                pending.append(text_chunk(delta))

            # One write per wakeup: same SSE events, fewer socket writes.
            if pending and (handle.tokens.empty() or not flush_seconds):

                yield "".join(pending)

                pending.clear()

                emitted = True

                last_activity = time.monotonic()

        result = handle.result.result()

        if decoder.token_ids != result.token_ids:

            raise RuntimeError(
                "Streaming token history mismatch"
            )

        remaining = decoder.finish()

        if remaining:
            yield text_chunk(remaining)

        final_choice = {
            "index": 0,
            "finish_reason": result.finish_reason,
            "logprobs": None
        }

        if is_chat:
            final_choice["delta"] = {}
        else:
            final_choice["text"] = ""

        yield chunk(final_choice)

        if include_usage:

            yield sse({
                **common,
                "choices": [],
                "usage": usage(
                    result.prompt_tokens,
                    len(result.token_ids)
                )
            })

        yield "data: [DONE]\n\n"

    except InferenceError as exc:

        # Headers have already been sent.
        # Report failure within the stream.
        yield sse(
            error_payload(
                str(exc),
                exc.code
            )
        )

    except Exception:

        logger.exception("Streaming request failed")

        yield sse(
            error_payload(
                "Streaming inference failed",
                "inference_error"
            )
        )

    finally:

        # Runs when the stream completes or is cancelled.
        if bound:
            handle.unbind_stream()
        if not handle.result.done():
            handle.cancel()


app = create_app()