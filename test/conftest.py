import torch


def pytest_sessionstart(session):
    # Tiny tensors are faster and more predictable without a large CPU thread pool.
    torch.set_num_threads(1)
