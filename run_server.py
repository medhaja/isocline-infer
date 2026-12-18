
import argparse
import asyncio
import os
import sys


def parse_args():

    parser = argparse.ArgumentParser(
        description="Isocline Infer inference server"
    )

    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=1
    )

    parser.add_argument(
        "--loop",
        choices=["default", "selector", "proactor"],
        default="selector"
    )

    parser.add_argument(
        "--cuda-blocking",
        action="store_true"
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    if (
        args.loop == "proactor"
        and sys.platform != "win32"
    ):
        parser.error(
            "Proactor event loop is Windows-only"
        )

    return args


def configure_runtime(args):

    # Configure native thread pools before
    # importing PyTorch or the server.

    thread_count = str(args.threads)

    os.environ["OMP_NUM_THREADS"] = thread_count

    os.environ["MKL_NUM_THREADS"] = thread_count

    os.environ["OPENBLAS_NUM_THREADS"] = thread_count

    os.environ["NUMEXPR_NUM_THREADS"] = thread_count

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.cuda_blocking:

        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    else:

        os.environ.pop(
            "CUDA_LAUNCH_BLOCKING",
            None
        )

    import torch

    torch.set_num_threads(
        args.threads
    )

    torch.set_num_interop_threads(
        args.threads
    )

    intra_threads = torch.get_num_threads()

    inter_threads = torch.get_num_interop_threads()

    print(
        "\n========== ISOCLINE_INFER RUNTIME ==========",
        flush=True
    )

    print(
        f"Python: {sys.version.split()[0]}",
        flush=True
    )

    print(
        f"Platform: {sys.platform}",
        flush=True
    )

    print(
        f"PyTorch: {torch.__version__}",
        flush=True
    )

    print(
        f"CUDA build: {torch.version.cuda}",
        flush=True
    )

    print(
        f"Requested threads: {args.threads}",
        flush=True
    )

    print(
        f"Intra-op threads: {intra_threads}",
        flush=True
    )

    print(
        f"Inter-op threads: {inter_threads}",
        flush=True
    )

    print(
        f"Requested event loop: {args.loop}",
        flush=True
    )

    print(
        "Tokenizer parallelism: "
        + os.environ["TOKENIZERS_PARALLELISM"],
        flush=True
    )

    print(
        "CUDA_LAUNCH_BLOCKING: "
        + os.environ.get(
            "CUDA_LAUNCH_BLOCKING",
            "0"
        ),
        flush=True
    )

    print(
        "=======================================\n",
        flush=True
    )

    if intra_threads != args.threads:

        raise RuntimeError(
            "Failed to configure intra-op threads"
        )

    if inter_threads != args.threads:

        raise RuntimeError(
            "Failed to configure inter-op threads"
        )


def get_loop_factory(loop_name):

    if loop_name == "selector":

        return asyncio.SelectorEventLoop

    if loop_name == "proactor":

        return asyncio.ProactorEventLoop

    return asyncio.new_event_loop


async def serve(args):

    import uvicorn

    loop = asyncio.get_running_loop()

    print(
        f"Actual event loop: "
        f"{type(loop).__module__}."
        f"{type(loop).__name__}",
        flush=True
    )

    config = uvicorn.Config(
        app="isocline_infer.server.app:app",
        host=args.host,
        port=args.port,
        workers=1,
        loop="asyncio",
        reload=False,
        log_level="info"
    )

    server = uvicorn.Server(config)

    await server.serve()


def main():

    args = parse_args()

    configure_runtime(args)

    loop_factory = get_loop_factory(
        args.loop
    )

    with asyncio.Runner(
        loop_factory=loop_factory
    ) as runner:

        runner.run(
            serve(args)
        )


if __name__ == "__main__":

    main()
