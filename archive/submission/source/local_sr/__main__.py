import argparse
import threading
import time
import urllib.request
import webbrowser


def main():
    parser = argparse.ArgumentParser(description="SRResNet / SRGAN x4 chạy local")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        import uvicorn
        from .app import create_app
    except ImportError as error:
        print(f"Thiếu thư viện: {error.name}. Xem requirements-local-web.txt và hướng dẫn chạy local.")
        raise SystemExit(1)

    if not args.no_browser:
        def open_when_ready():
            for _ in range(120):
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8765/api/health", timeout=1) as response:
                        if response.status == 200:
                            webbrowser.open("http://127.0.0.1:8765")
                            return
                except OSError:
                    time.sleep(0.5)
        threading.Thread(target=open_when_ready, daemon=True).start()
    print("Mở http://127.0.0.1:8765. Giữ cửa sổ này khi dùng. Nhấn Ctrl+C để dừng.")
    uvicorn.run(create_app(), host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
