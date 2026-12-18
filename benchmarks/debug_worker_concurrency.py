import time
import uuid

from isocline_infer.server.config import ServerConfig
from isocline_infer.server.worker import InferenceWorker
from isocline_infer.server.protocol import RequestHandle


def main():

    config = ServerConfig(
        max_running_requests=8,
        max_pending_requests=64,
        enable_prefix_cache=False,
        request_timeout_seconds=30
    )

    worker = InferenceWorker(config)

    worker.start()

    try:

        worker.ready.result(timeout=120)

        for concurrency in [1, 2, 4, 8]:

            print(f"\nConcurrency: {concurrency}")

            handles = []

            start = time.perf_counter()

            for i in range(concurrency):

                tokens = worker.tokenizer.encode_chat([
                    {
                        "role": "user",
                        "content": f"Explain GPU inference. Example {i}."
                    }
                ])

                handle = RequestHandle(
                    request_id=uuid.uuid4().hex,
                    prompt_tokens=tokens,
                    max_new_tokens=16,
                    stream=False,
                    timeout_seconds=30
                )

                worker.submit(handle)

                handles.append(handle)

            deadline = time.monotonic() + 35

            while not all(
                h.result.done() for h in handles
            ):

                print(worker.stats(), flush=True)

                if time.monotonic() > deadline:
                    raise RuntimeError("Worker stalled")

                time.sleep(1)

            total_tokens = 0

            for handle in handles:

                result = handle.result.result()

                total_tokens += len(result.token_ids)

                print(
                    handle.request_id,
                    result.metrics
                )

            elapsed = time.perf_counter() - start

            print("Elapsed:", elapsed)

            print(
                "Aggregate TPS:",
                total_tokens / elapsed
            )

    finally:

        worker.shutdown()


if __name__ == "__main__":
    main()