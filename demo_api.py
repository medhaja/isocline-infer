
import os
import sys
import asyncio
import argparse

# Configure native thread pools BEFORE
# importing PyTorch and Transformers.

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_args():

    parser = argparse.ArgumentParser(
        description="Isocline Infer inference server"
    )

    parser.add_argument(
        "--host",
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
        choices=["selector", "default"],
        default="selector"
    )

    parser.add_argument(
        "--cuda-blocking",
        action="store_true",
        help="Enable synchronous CUDA debugging"
    )

    parser.add_argument(
        "--disable-cudnn",
        action="store_true",
        help="Disable cuDNN for diagnostic purposes"
    )

    return parser.parse_args()


async def serve(args):

    import uvicorn

    config = uvicorn.Config(
        app="isocline_infer.server.app:app",
        host=args.host,
        port=args.port,
        workers=1,
        loop="asyncio",
        log_level="info",
        access_log=True
    )

    server = uvicorn.Server(config)

    await server.serve()


def main():

    args = parse_args()

    if args.threads < 1:

        raise ValueError(
            "Thread count must be positive"
        )

    os.environ["OMP_NUM_THREADS"] = str(
        args.threads
    )

    os.environ["MKL_NUM_THREADS"] = str(
        args.threads
    )

    os.environ["OPENBLAS_NUM_THREADS"] = str(
        args.threads
    )

    if args.cuda_blocking:

        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    else:

        os.environ.pop(
            "CUDA_LAUNCH_BLOCKING",
            None
        )

    # Import PyTorch only after configuring
    # the environment variables.

    import torch

    torch.set_num_threads(
        args.threads
    )

    # This setting must be applied once,
    # before inter-op parallel execution.

    torch.set_num_interop_threads(1)

    if args.disable_cudnn:

        torch.backends.cudnn.enabled = False

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available"
        )

    use_selector = (
        sys.platform == "win32"
        and args.loop == "selector"
    )

    loop_factory = (
        asyncio.SelectorEventLoop
        if use_selector
        else None
    )

    print(
        "\n========== ISOCLINE_INFER STARTUP =========="
    )

    print("Python:", sys.version)

    print("Platform:", sys.platform)

    print("PyTorch:", torch.__version__)

    print("CUDA:", torch.version.cuda)

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "Intra-op threads:",
        torch.get_num_threads()
    )

    print(
        "Inter-op threads:",
        torch.get_num_interop_threads()
    )

    print(
        "Event loop:",
        "Windows Selector"
        if use_selector
        else "Default"
    )

    print(
        "CUDA launch blocking:",
        args.cuda_blocking
    )

    print(
        "cuDNN enabled:",
        torch.backends.cudnn.enabled
    )

    print(
        "Tokenizer parallelism:",
        os.environ["TOKENIZERS_PARALLELISM"]
    )

    print(
        "Server:",
        f"http://{args.host}:{args.port}"
    )

    print(
        "======================================\n",
        flush=True
    )

    with asyncio.Runner(
        loop_factory=loop_factory
    ) as runner:

        runner.run(
            serve(args)
        )


if __name__ == "__main__":

    main()
