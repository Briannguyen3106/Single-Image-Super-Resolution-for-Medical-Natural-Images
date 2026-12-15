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

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .inference import MODEL_SPECS, REFERENCE_COMMIT, ROOT, SRRunner
from .reference import DatasetReferences

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 4_000_000
MAX_QUEUED = 8
STATIC = Path(__file__).parent / "static"
logger = logging.getLogger("local_sr")


class Mode(str, Enum):
    srresnet = "srresnet"
    srgan = "srgan"
    srgan_face50k = "srgan_face50k"
    bicubic = "bicubic"
    both = "both"
    all = "all"


METHODS = {Mode.srresnet: ("srresnet",), Mode.bicubic: ("bicubic",),
           Mode.srgan_face50k: ("srgan_face50k",),
           Mode.srgan: ("srgan",), Mode.both: ("srresnet", "bicubic"),
           Mode.all: ("srresnet", "srgan", "bicubic")}
METHOD_ORDER = ("srresnet", "srgan", "srgan_face50k", "bicubic")
PORTRAIT_ORDER = ("srresnet", "srgan", "srgan_face50k", "srgan_portrait", "bicubic")


def selected_methods(methods: tuple[str, ...] | list[str] | Mode, *, enable_portrait=False) -> tuple[str, ...]:
    if isinstance(methods, Mode):
        return METHODS[methods]
    order = PORTRAIT_ORDER if enable_portrait else METHOD_ORDER
    if isinstance(methods, str) or not methods or any(method not in order for method in methods):
        raise ValueError("Hãy chọn ít nhất một phương pháp hợp lệ: " + ", ".join(order) + ".")
    return tuple(method for method in order if method in methods)


@dataclass
class Job:
    id: str
    mode: str
    width: int
    height: int
    folder: Path
    methods: tuple[str, ...]
    reference: dict | None = None
    status: str = "queued"
    progress: float = 0
    message: str = "Đang chờ xử lý…"
    results: list[dict] = field(default_factory=list)

    def snapshot(self):
        return {"id": self.id, "mode": self.mode, "status": self.status,
                "methods": list(self.methods), "reference": self.reference,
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
    def __init__(self, output_root: Path, runner: SRRunner | None = None, gan_runner: SRRunner | None = None,
                 references: DatasetReferences | None = None, *, enable_portrait=False, portrait_runner=None,
                 face_runner: SRRunner | None = None):
        self.root = output_root
        self.runner = runner or SRRunner()
        self.gan_runner = gan_runner or SRRunner(method="srgan")
        self.face_runner = face_runner or SRRunner(method="srgan_face50k")
        self.runners = {"srresnet": self.runner, "srgan": self.gan_runner,
                        "srgan_face50k": self.face_runner}
        self.portrait_runner = None
        if enable_portrait:
            from .portrait import PortraitRunner
            self.portrait_runner = portrait_runner or PortraitRunner()
        self.references = references or DatasetReferences(ROOT / "data/DIV2K")
        self.reference_previews: dict[str, Path] = {}
        self.jobs: dict[str, Job] = {}
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-sr")

    def preview_reference(self, image: Image.Image, filename: str):
        match = self.references.resolve(image, filename)
        if match is None:
            return {"reference": None, "message": "Không có HR khớp trong data. Bạn vẫn có thể phóng lớn ảnh này."}
        preview_id = uuid4().hex
        folder = self.root / "references" / preview_id
        folder.mkdir(parents=True, exist_ok=False)
        target = folder / "hr.png"
        match.image.save(target)
        with self.lock:
            self.reference_previews[preview_id] = target
        return {"reference": match.metadata(f"/api/references/{preview_id}/hr.png"),
                "message": f"Đã tìm thấy HR tương ứng · DIV2K {match.dataset} · {match.image_id}"}

    def submit(self, image: Image.Image, mode: Mode | tuple[str, ...] | list[str], filename: str = "", **unsupported):
        try:
            if unsupported:
                raise ValueError("Tham số xử lý không được hỗ trợ.")
            methods = selected_methods(mode, enable_portrait=self.portrait_runner is not None)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        if "srgan_portrait" in methods and not self.portrait_runner.availability()["ready"]:
            raise HTTPException(503, "Chưa chuẩn bị model phục hồi mặt. Chạy python tools/setup_restoreformer.py.")
        match = self.references.resolve(image, filename)
        with self.lock:
            queued = sum(job.status == "queued" for job in self.jobs.values())
            if queued >= MAX_QUEUED:
                raise HTTPException(429, "Hàng chờ đã đầy. Hãy chờ một ảnh xử lý xong rồi thử lại.")
            job_id = uuid4().hex
            folder = self.root / job_id
            folder.mkdir(parents=True, exist_ok=False)
            image.save(folder / "input.png")
            reference = None
            if match is not None:
                match.image.save(folder / "hr.png")
                reference = match.metadata(f"/api/jobs/{job_id}/hr.png")
            job = Job(job_id, mode.value if isinstance(mode, Mode) else "custom", image.width, image.height,
                      folder, methods, reference)
            self.jobs[job_id] = job
            self.executor.submit(self.process, job_id, image, methods)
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

    def process(self, job_id, image, methods):
        self.update(job_id, status="running", message="Đang chuẩn bị ảnh…")
        results = []
        gan_background = None
        try:
            for index, method in enumerate(methods):
                def progress(value, message):
                    self.update(job_id, progress=(index + value) / len(methods), message=message)
                progress(0, f"Đang xử lý {method}…")
                started = perf_counter()
                details = {}
                if method in MODEL_SPECS:
                    runner = self.runners[method]
                    result = runner.run(image, progress)
                    device = runner.device
                    if method == "srgan" and "srgan_portrait" in methods:
                        gan_background = result.copy()
                elif method == "srgan_portrait":
                    background_cost = 0
                    if gan_background is None:
                        background_cost = .4
                        gan_background = self.gan_runner.run(image, lambda v, m: progress(v * background_cost, m))
                    # Free cached feature tensors before the isolated restoration process.
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    result, details = self.portrait_runner.run(gan_background, self.jobs[job_id].folder,
                        lambda v, m: progress(background_cost + v * (1-background_cost), m))
                    device = details["device"]
                else:
                    result = image.resize((image.width * 4, image.height * 4), Image.Resampling.BICUBIC)
                    device = "cpu"
                elapsed = perf_counter() - started
                result.save(self.jobs[job_id].folder / f"{method}.png")
                results.append({"method": method, "url": f"/api/jobs/{job_id}/{method}.png",
                                "download_url": f"/api/jobs/{job_id}/{method}.png?download=1",
                                "width": result.width, "height": result.height,
                                "elapsed_seconds": round(elapsed, 3), "device": device})
                if details:
                    results[-1].update(details)
                if method in MODEL_SPECS:
                    spec = MODEL_SPECS[method]
                    results[-1].update(checkpoint_step=spec["step"], checkpoint_sha256=spec["sha256"])
                del result
            notices = [result["notice"] for result in results if result.get("notice")]
            self.update(job_id, status="done", progress=1,
                        message="Đã hoàn tất. " + " ".join(notices), results=results)
        except Exception as error:
            logger.exception("Job %s failed", job_id)
            message = str(error) if isinstance(error, RuntimeError) else "Xử lý ảnh gặp lỗi. Hãy thử ảnh nhỏ hơn hoặc xem cửa sổ ứng dụng."
            self.update(job_id, status="error", message=message, results=[])
        finally:
            metadata = self.get(job_id)
            metadata["provenance"] = {
                "architecture": "Modified SRResNet noBN, 64 features, 16 blocks, x4",
                "models": {method: {"label": MODEL_SPECS[method]["label"],
                           "checkpoint": MODEL_SPECS[method]["checkpoint"].relative_to(ROOT).as_posix(),
                           "checkpoint_sha256": MODEL_SPECS[method]["sha256"],
                           "checkpoint_step": MODEL_SPECS[method]["step"],
                           "logical_run_id": MODEL_SPECS[method]["run_id"]}
                           for method in MODEL_SPECS if method in methods or
                           (method == "srgan" and "srgan_portrait" in methods)},
                "reference_commit": REFERENCE_COMMIT,
                "preprocessing": "EXIF orientation, alpha on white, RGB uint8 -> numpy float32 /255",
                "precision": "FP32, TF32 off, cuDNN deterministic",
                "postprocessing": "clamp[0,1], round(value*255), uint8 PNG",
                "bicubic": "Pillow RGB uint8 Image.Resampling.BICUBIC x4",
                "timing": "method wall time including lazy load; excludes PNG save",
            }
            try:
                (self.jobs[job_id].folder / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except OSError:
                logger.exception("Could not save metadata for job %s", job_id)

    def close(self):
        self.executor.shutdown(wait=True)


def create_app(output_root: Path | None = None, runner: SRRunner | None = None, gan_runner: SRRunner | None = None,
               references: DatasetReferences | None = None, *, enable_portrait=False, portrait_runner=None,
               face_runner: SRRunner | None = None):
    store = JobStore(output_root or ROOT / "outputs/local_web", runner, gan_runner, references,
                     enable_portrait=enable_portrait, portrait_runner=portrait_runner, face_runner=face_runner)

    @asynccontextmanager
    async def lifespan(app):
        yield
        store.close()

    app = FastAPI(title="SRResNet / SRGAN local", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.state.jobs = store

    @app.exception_handler(HTTPException)
    async def readable_error(request, error):
        return JSONResponse({"detail": error.detail}, status_code=error.status_code)

    @app.get("/api/health")
    def health():
        return {"app": "local-sr-workbench", "device": store.face_runner.device,
                "default_method": "srgan_face50k",
                "methods": list(PORTRAIT_ORDER if store.portrait_runner else METHOD_ORDER),
                "portrait": store.portrait_runner.availability() if store.portrait_runner else {"ready": False},
                "features": {"multiple_methods": True, "dataset_hr": True,
                             "portrait": store.portrait_runner is not None},
                "model": MODEL_SPECS["srgan_face50k"]["label"], "model_loaded": store.face_runner.model is not None,
                "checkpoint_exists": MODEL_SPECS["srgan_face50k"]["checkpoint"].is_file(),
                "models": {method: {"label": spec["label"], "checkpoint_step": spec["step"],
                            "checkpoint_exists": spec["checkpoint"].is_file(),
                            "model_loaded": store.runners[method].model is not None}
                           for method, spec in MODEL_SPECS.items()},
                "limits": {"upload_bytes": MAX_BYTES, "pixels": MAX_PIXELS, "queued": MAX_QUEUED}}

    async def read_upload(request: Request):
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
        return decode_image(bytes(data))

    @app.post("/api/reference")
    async def reference(request: Request, filename: str = ""):
        image = await read_upload(request)
        return store.preview_reference(image, filename)

    @app.get("/api/references/{preview_id}/hr.png")
    def reference_image(preview_id: str):
        with store.lock:
            path = store.reference_previews.get(preview_id)
        if path is None:
            raise HTTPException(404, "Không tìm thấy ảnh HR tham chiếu.")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/jobs", status_code=202)
    async def submit(request: Request, mode: Mode = Mode.srgan_face50k,
                     methods: list[str] | None = Query(default=None), filename: str = ""):
        unknown = set(request.query_params) - {"mode", "methods", "filename"}
        if unknown:
            raise HTTPException(422, "Tham số xử lý không được hỗ trợ.")
        try:
            chosen = selected_methods(mode if methods is None else methods, enable_portrait=store.portrait_runner is not None)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        image = await read_upload(request)
        return store.submit(image, mode if methods is None else chosen, filename)

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        return store.get(job_id)

    @app.get("/api/jobs/{job_id}/{asset}")
    def asset(job_id: str, asset: str, download: bool = False):
        job = store.get(job_id)
        permitted = {"input.png"}
        if job["reference"] is not None:
            permitted.add("hr.png")
        if job["status"] == "done":
            permitted.update(f"{result['method']}.png" for result in job["results"])
        if asset not in permitted:
            raise HTTPException(404, "Chưa có ảnh kết quả này.")
        path = store.jobs[job_id].folder / asset
        return FileResponse(path, media_type="image/png",
                            filename=f"{asset[:-4]}_x4_{job_id[:8]}.png" if download else None)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return FileResponse(STATIC / "favicon.ico", media_type="image/x-icon")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
