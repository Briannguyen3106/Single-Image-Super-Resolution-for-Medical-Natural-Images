from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from io import BytesIO
import logging
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4
import warnings

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .inference import CHECKPOINT, CHECKPOINT_SHA256, REFERENCE_COMMIT, ROOT, SRRunner

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 4_000_000
MAX_QUEUED = 8
STATIC = Path(__file__).parent / "static"
logger = logging.getLogger("local_sr")


class Mode(str, Enum):
    srresnet = "srresnet"
    bicubic = "bicubic"
    both = "both"


METHODS = {Mode.srresnet: ("srresnet",), Mode.bicubic: ("bicubic",),
           Mode.both: ("srresnet", "bicubic")}


@dataclass
class Job:
    id: str
    mode: str
    width: int
    height: int
    folder: Path
    status: str = "queued"
    progress: float = 0
    message: str = "Đang chờ xử lý…"
    results: list[dict] = field(default_factory=list)

    def snapshot(self):
        return {"id": self.id, "mode": self.mode, "status": self.status,
                "progress": self.progress, "message": self.message,
                "input": {"width": self.width, "height": self.height,
                          "url": f"/api/jobs/{self.id}/input.png"},
                "results": [dict(result) for result in self.results]}


def decode_image(data: bytes) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in {"PNG", "JPEG"}:
                    raise HTTPException(415, "Chỉ hỗ trợ ảnh PNG hoặc JPEG.")
                if source.width * source.height > MAX_PIXELS:
                    raise HTTPException(413, "Ảnh vượt giới hạn 4 triệu pixel. Hãy chọn ảnh nhỏ hơn.")
                if getattr(source, "n_frames", 1) > 1:
                    raise HTTPException(415, "Hãy dùng ảnh tĩnh PNG hoặc JPEG.")
                source.load()
                image = ImageOps.exif_transpose(source)
                if "A" in image.getbands() or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    return Image.alpha_composite(background, rgba).convert("RGB")
                return image.convert("RGB")
    except HTTPException:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise HTTPException(413, "Ảnh vượt giới hạn kích thước an toàn.") from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "Không đọc được ảnh. Hãy chọn file PNG hoặc JPEG hợp lệ.") from None


class JobStore:
    def __init__(self, output_root: Path, runner: SRRunner | None = None):
        self.root = output_root
        self.runner = runner or SRRunner()
        self.jobs: dict[str, Job] = {}
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-sr")

    def submit(self, image: Image.Image, mode: Mode):
        with self.lock:
            queued = sum(job.status == "queued" for job in self.jobs.values())
            if queued >= MAX_QUEUED:
                raise HTTPException(429, "Hàng chờ đã đầy. Hãy chờ một ảnh xử lý xong rồi thử lại.")
            job_id = uuid4().hex
            folder = self.root / job_id
            folder.mkdir(parents=True, exist_ok=False)
            image.save(folder / "input.png")
            job = Job(job_id, mode.value, image.width, image.height, folder)
            self.jobs[job_id] = job
            self.executor.submit(self.process, job_id, image, mode)
            return job.snapshot()

    def update(self, job_id, **values):
        with self.lock:
            for key, value in values.items():
                setattr(self.jobs[job_id], key, value)

    def get(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise HTTPException(404, "Không tìm thấy phiên xử lý này. Có thể ứng dụng đã khởi động lại.")
            return self.jobs[job_id].snapshot()

    def process(self, job_id, image, mode):
        self.update(job_id, status="running", message="Đang chuẩn bị ảnh…")
        methods = METHODS[mode]
        results = []
        try:
            for index, method in enumerate(methods):
                def progress(value, message):
                    self.update(job_id, progress=(index + value) / len(methods), message=message)
                progress(0, f"Đang xử lý {method}…")
                started = perf_counter()
                if method == "srresnet":
                    result = self.runner.run(image, progress)
                    device = self.runner.device
                else:
                    result = image.resize((image.width * 4, image.height * 4), Image.Resampling.BICUBIC)
                    device = "cpu"
                elapsed = perf_counter() - started
                result.save(self.jobs[job_id].folder / f"{method}.png")
                results.append({"method": method, "url": f"/api/jobs/{job_id}/{method}.png",
                                "download_url": f"/api/jobs/{job_id}/{method}.png?download=1",
                                "width": result.width, "height": result.height,
                                "elapsed_seconds": round(elapsed, 3), "device": device})
                del result
            self.update(job_id, status="done", progress=1, message="Đã hoàn tất", results=results)
        except Exception as error:
            logger.exception("Job %s failed", job_id)
            message = str(error) if isinstance(error, RuntimeError) else "Xử lý ảnh gặp lỗi. Hãy thử ảnh nhỏ hơn hoặc xem cửa sổ ứng dụng."
            self.update(job_id, status="error", message=message, results=[])
        finally:
            metadata = self.get(job_id)
            metadata["provenance"] = {
                "model": "Modified SRResNet noBN, 64 features, 16 blocks, x4",
                "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "checkpoint_step": 995000,
                "reference_commit": REFERENCE_COMMIT,
                "preprocessing": "EXIF orientation, alpha on white, RGB uint8 -> numpy float32 /255",
                "precision": "FP32, TF32 off, cuDNN deterministic",
                "postprocessing": "clamp[0,1], round(value*255), uint8 PNG",
                "bicubic": "Pillow RGB uint8 Image.Resampling.BICUBIC x4",
                "timing": "method wall time incl. lazy load if needed; excludes PNG save; not a benchmark",
            }
            try:
                (self.jobs[job_id].folder / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except OSError:
                logger.exception("Could not save metadata for job %s", job_id)

    def close(self):
        self.executor.shutdown(wait=True)


def create_app(output_root: Path | None = None, runner: SRRunner | None = None):
    store = JobStore(output_root or ROOT / "outputs/local_web", runner)

    @asynccontextmanager
    async def lifespan(app):
        yield
        store.close()

    app = FastAPI(title="SRResNet local", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.state.jobs = store

    @app.exception_handler(HTTPException)
    async def readable_error(request, error):
        return JSONResponse({"detail": error.detail}, status_code=error.status_code)

    @app.get("/api/health")
    def health():
        return {"app": "local-sr-workbench", "device": store.runner.device,
                "model": "MSRResNet best995k", "model_loaded": store.runner.model is not None,
                "checkpoint_exists": CHECKPOINT.is_file(),
                "limits": {"upload_bytes": MAX_BYTES, "pixels": MAX_PIXELS, "queued": MAX_QUEUED}}

    @app.post("/api/jobs", status_code=202)
    async def submit(request: Request, mode: Mode = Mode.both):
        origin = request.headers.get("origin")
        if origin and origin not in {"http://127.0.0.1:8765", "http://localhost:8765"}:
            raise HTTPException(403, "Chỉ nhận ảnh từ giao diện local của ứng dụng.")
        if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
            raise HTTPException(415, "Hãy chọn ảnh bằng giao diện của ứng dụng.")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "File vượt giới hạn 25 MiB. Hãy chọn ảnh nhỏ hơn.")
            data.extend(chunk)
        image = decode_image(bytes(data))
        return store.submit(image, mode)

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        return store.get(job_id)

    @app.get("/api/jobs/{job_id}/{asset}")
    def asset(job_id: str, asset: str, download: bool = False):
        job = store.get(job_id)
        permitted = {"input.png"}
        if job["status"] == "done":
            permitted.update(f"{result['method']}.png" for result in job["results"])
        if asset not in permitted:
            raise HTTPException(404, "Chưa có ảnh kết quả này.")
        path = store.jobs[job_id].folder / asset
        return FileResponse(path, media_type="image/png",
                            filename=f"{asset[:-4]}_x4_{job_id[:8]}.png" if download else None)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
