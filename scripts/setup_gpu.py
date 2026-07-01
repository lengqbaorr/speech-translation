import sys

import torch


def check_cuda() -> bool:
    if not torch.cuda.is_available():
        print("CUDA is not available.")
        return False

    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}:")
        print(f"  Name: {props.name}")
        print(f"  Memory: {props.total_mem / 1024**3:.2f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")

    return True


def main() -> None:
    print("Checking CUDA availability...\n")

    if check_cuda():
        print("\nCUDA is ready!")
    else:
        print("\nCUDA is not available. Using CPU.")
        sys.exit(1)


if __name__ == "__main__":
    main()
