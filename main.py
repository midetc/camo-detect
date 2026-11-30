import subprocess
import sys


def stop(processes):
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def main():
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
        ),
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "view.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8011",
            ]
        ),
    ]
    print("Loading the detector. The first start reads both weight files.")
    print("Page      http://127.0.0.1:8011/")
    print("Detector  http://127.0.0.1:8000/health")
    try:
        processes[0].wait()
    except KeyboardInterrupt:
        pass
    finally:
        stop(processes)


if __name__ == "__main__":
    main()
