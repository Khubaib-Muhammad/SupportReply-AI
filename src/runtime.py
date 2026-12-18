import os
import threading

import torch


_runtime_lock = threading.Lock()

_runtime_configured = False


def configure_cpu_runtime():

    global _runtime_configured

    with _runtime_lock:

        if _runtime_configured:
            return

        if torch.cuda.is_available():

            _runtime_configured = True

            return

        available_cpus = (
            os.process_cpu_count()
            or os.cpu_count()
            or 1
        )

        requested_threads = int(
            os.getenv(
                "SUPPORTREPLY_CPU_THREADS",
                str(min(3, available_cpus))
            )
        )

        requested_interop = int(
            os.getenv(
                "SUPPORTREPLY_INTEROP_THREADS",
                "1"
            )
        )

        threads = max(
            1,
            min(requested_threads, available_cpus)
        )

        interop_threads = max(
            1,
            min(requested_interop, available_cpus)
        )

        torch.set_num_threads(threads)

        try:

            torch.set_num_interop_threads(
                interop_threads
            )

        except RuntimeError as error:

            print(
                "Unable to change interop threads:",
                error
            )

        _runtime_configured = True

        print("\nCPU RUNTIME CONFIGURATION")

        print("Available CPUs:", available_cpus)

        print(
            "Intra-operation threads:",
            torch.get_num_threads()
        )

        print(
            "Inter-operation threads:",
            torch.get_num_interop_threads()
        )
        