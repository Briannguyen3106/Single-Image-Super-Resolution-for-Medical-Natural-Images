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
from typing import Annotated, Literal, TYPE_CHECKING
from uuid import uuid4
import warnings

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .inference import CHECKPOINT, MODEL_SPECS, REFERENCE_COMMIT, ROOT, SRRunner
from .reference import DatasetReferences
from .face_region import MAX_FACE_REGIONS, validate_face_regions

if TYPE_CHECKING:
    from .face_restore import GFPGANRunner
    from .codeformer import CodeFormerRunner

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 4_000_000
MAX_QUEUED = 8
STATIC = Path(__file__).parent / "static"
logger = logging.getLogger("local_sr")


class Mode(str, Enum):
    srresnet = "srresnet"
    srgan = "srgan"
    bicubic = "bicubic"
    both = "both"
    all = "all"


METHODS = {Mode.srresnet: ("srresnet",), Mode.bicubic: ("bicubic",),
           Mode.srgan: ("srgan",), Mode.both: ("srresnet", "bicubic"),
           Mode.all: ("srresnet", "srgan", "bicubic")}
METHOD_ORDER = ("srresnet", "srgan", "bicubic")
EXPERIMENTAL_METHOD_ORDER = ("srresnet", "srgan", "gfpgan", "codeformer", "bicubic")
FACE_METHODS = {"gfpgan", "codeformer"}


def selected_methods(methods: tuple[str, ...] | list[str] | Mode, *, experimental_faces=False) -> tuple[str, ...]:
    if isinstance(methods, Mode):
        return METHODS[methods]
    order = EXPERIMENTAL_METHOD_ORDER if experimental_faces else METHOD_ORDER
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
    face_regions: tuple[tuple[int, int, int, int], ...] = ()
    face_source: str = "srgan"
    codeformer_weight: float = 0.5
    status: str = "queued"
    progress: float = 0
    message: str = "Đang chờ xử lý…"
    results: list[dict] = field(default_factory=list)

    def snapshot(self):
        return {"id": self.id, "mode": self.mode, "status": self.status,
                "methods": list(self.methods), "reference": self.reference,
                "face_region": list(self.face_regions[0]) if len(self.face_regions) == 1 else None,
                "face_regions": [list(region) for region in self.face_regions],
                "face_source": self.face_source,
                "codeformer_weight": self.codeformer_weight,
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
                 references: DatasetReferences | None = None, face_runner: GFPGANRunner | None = None,
                 codeformer_runner: CodeFormerRunner | None = None, *, experimental_faces=False):
        self.root = output_root
        self.runner = runner or SRRunner()
        self.gan_runner = gan_runner or SRRunner(method="srgan")
        self.experimental_faces = experimental_faces
        self.face_runner = face_runner
        self.codeformer_runner = codeformer_runner
        # Paused modules are retained for research, never imported by the normal web.
        if experimental_faces:
            if self.face_runner is None:
                from .face_restore import GFPGANRunner
                self.face_runner = GFPGANRunner()
            if self.codeformer_runner is None:
                from .codeformer import CodeFormerRunner
                self.codeformer_runner = CodeFormerRunner()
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

    def submit(self, image: Image.Image, mode: Mode | tuple[str, ...] | list[str], filename: str = "", *, face_region=None, face_regions=None, face_source="srgan", codeformer_weight=0.5):
        try:
            methods = selected_methods(mode, experimental_faces=self.experimental_faces)
            if not self.experimental_faces and (face_region is not None or face_regions is not None
                    or face_source != "srgan" or codeformer_weight != 0.5):
                raise ValueError("Module phục hồi mặt đang tạm dừng trong bản web hiện tại.")
            if face_source not in {"srgan", "lr"}:
                raise ValueError("Nguồn mặt phải là srgan hoặc lr.")
            if self.experimental_faces:
                from .codeformer import validate_fidelity
                codeformer_weight = validate_fidelity(codeformer_weight)
            if face_region is not None and face_regions is not None:
                raise ValueError("Chỉ truyền face_region hoặc face_regions, không truyền cả hai.")
            regions = validate_face_regions([face_region] if face_region is not None else face_regions, image.size)
            if regions and not FACE_METHODS.intersection(methods):
                raise ValueError("Hãy tick GFPGAN hoặc CodeFormer để phục hồi vùng mặt đã chọn.")
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        for method in FACE_METHODS.intersection(methods):
            runner = self.face_runner if method == "gfpgan" else self.codeformer_runner
            available = runner.availability()
            if not available["ready"]:
                raise HTTPException(503, available["message"])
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
                      folder, methods, reference, regions, face_source, codeformer_weight)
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
        background = None
        background_seconds = 0
        try:
            for index, method in enumerate(methods):
                def progress(value, message):
                    self.update(job_id, progress=(index + value) / len(methods), message=message)
                progress(0, f"Đang xử lý {method}…")
                started = perf_counter()
                details = {}
                if method in MODEL_SPECS:
                    runner = self.runner if method == "srresnet" else self.gan_runner
                    result = runner.run(image, progress)
                    device = runner.device
                    if method == "srgan" and FACE_METHODS.intersection(methods):
                        background = result.copy()
                        background_seconds = perf_counter() - started
                elif method in FACE_METHODS:
                    reused = background is not None
                    if background is None:
                        background = self.gan_runner.run(image, lambda value, message: progress(value * 0.5, message))
                        background_seconds = perf_counter() - started
                    face_runner = self.face_runner if method == "gfpgan" else self.codeformer_runner
                    self.update(job_id, message=f"Đang phục hồi khuôn mặt bằng {method}.")
                    face_started = perf_counter()
                    regions = self.jobs[job_id].face_regions
                    region_arguments = ({"region": regions[0]} if len(regions) == 1
                                        else {"regions": regions} if regions else {})
                    if method == "codeformer":
                        region_arguments["fidelity_weight"] = self.jobs[job_id].codeformer_weight
                    result, details = face_runner.run(
                        image, background, lambda value, message: progress(0.5 + value * 0.5, message),
                        face_source=self.jobs[job_id].face_source, **region_arguments)
                    device = face_runner.device
                    details.update(background_method="srgan", background_checkpoint_step=MODEL_SPECS["srgan"]["step"],
                                   background_checkpoint_sha256=MODEL_SPECS["srgan"]["sha256"],
                                   background_device=self.gan_runner.device,
                                   background_elapsed_seconds=round(background_seconds, 3),
                                   face_elapsed_seconds=round(perf_counter() - face_started, 3),
                                   background_reused=reused)
                else:
                    result = image.resize((image.width * 4, image.height * 4), Image.Resampling.BICUBIC)
                    device = "cpu"
                elapsed = perf_counter() - started
                if method in FACE_METHODS and details["background_reused"]:
                    elapsed += background_seconds
                result.save(self.jobs[job_id].folder / f"{method}.png")
                results.append({"method": method, "url": f"/api/jobs/{job_id}/{method}.png",
                                "download_url": f"/api/jobs/{job_id}/{method}.png?download=1",
                                "width": result.width, "height": result.height,
                                "elapsed_seconds": round(elapsed, 3), "device": device})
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
                           for method in MODEL_SPECS if method in methods or (method == "srgan" and FACE_METHODS.intersection(methods))},
                "reference_commit": REFERENCE_COMMIT,
                "preprocessing": "EXIF orientation, alpha on white, RGB uint8 -> numpy float32 /255",
                "precision": "FP32, TF32 off, cuDNN deterministic",
                "postprocessing": "clamp[0,1], round(value*255), uint8 PNG",
                "bicubic": "Pillow RGB uint8 Image.Resampling.BICUBIC x4",
                "timing": "method wall time incl. lazy load; face methods each include SRGAN background cost even if shared; excludes PNG save; not a benchmark",
            }
            if "gfpgan" in methods:
                metadata["provenance"]["gfpgan"] = self.face_runner.provenance()
            if "codeformer" in methods:
                metadata["provenance"]["codeformer"] = self.codeformer_runner.provenance()
            try:
                (self.jobs[job_id].folder / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except OSError:
                logger.exception("Could not save metadata for job %s", job_id)

    def close(self):
        self.executor.shutdown(wait=True)


def create_app(output_root: Path | None = None, runner: SRRunner | None = None, gan_runner: SRRunner | None = None,
               references: DatasetReferences | None = None, face_runner: GFPGANRunner | None = None,
               codeformer_runner: CodeFormerRunner | None = None, *, experimental_faces=False):
    store = JobStore(output_root or ROOT / "outputs/local_web", runner, gan_runner, references, face_runner, codeformer_runner,
                     experimental_faces=experimental_faces)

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
        def face_status(runner, label):
            if not store.experimental_faces:
                return {"enabled": False, "ready": False, "model_loaded": False,
                        "message": "Module phục hồi mặt đang tạm dừng."}
            return {"enabled": True, "label": label, "model_loaded": runner.model is not None,
                    **runner.availability()}
        return {"app": "local-sr-workbench", "device": store.runner.device,
                "methods": list(EXPERIMENTAL_METHOD_ORDER if store.experimental_faces else METHOD_ORDER),
                "features": {"multiple_methods": True, "dataset_hr": True, "gfpgan": store.experimental_faces,
                             "gfpgan_region": store.experimental_faces, "gfpgan_regions": store.experimental_faces,
                             "gfpgan_source": store.experimental_faces, "codeformer": store.experimental_faces},
                "gfpgan": face_status(store.face_runner, "GFPGAN v1.4 + SRGAN best145k"),
                "codeformer": face_status(store.codeformer_runner, "CodeFormer + SRGAN best145k"),
                "model": "MSRResNet best995k", "model_loaded": store.runner.model is not None,
                "checkpoint_exists": CHECKPOINT.is_file(),
                "models": {method: {"label": spec["label"], "checkpoint_step": spec["step"],
                            "checkpoint_exists": spec["checkpoint"].is_file(),
                            "model_loaded": (store.runner if method == "srresnet" else store.gan_runner).model is not None}
                           for method, spec in MODEL_SPECS.items()},
                "limits": {"upload_bytes": MAX_BYTES, "pixels": MAX_PIXELS, "queued": MAX_QUEUED,
                           "face_regions": MAX_FACE_REGIONS}}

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
    async def submit(request: Request, mode: Mode = Mode.both,
                     methods: list[str] | None = Query(default=None), filename: str = "",
                     face_region: Annotated[list[int] | None, Query()] = None,
                     face_regions: Annotated[list[int] | None, Query()] = None,
                     face_source: Literal["srgan", "lr"] = "srgan",
                     codeformer_weight: Annotated[float, Query(ge=0, le=1)] = 0.5):
        try:
            chosen = selected_methods(mode if methods is None else methods, experimental_faces=store.experimental_faces)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        image = await read_upload(request)
        regions = None
        if face_regions is not None:
            if len(face_regions) % 4:
                raise HTTPException(422, "Mỗi vùng mặt cần đủ bốn tọa độ.")
            regions = [face_regions[index:index + 4] for index in range(0, len(face_regions), 4)]
        return store.submit(image, mode if methods is None else chosen, filename,
                            face_region=face_region, face_regions=regions, face_source=face_source,
                            codeformer_weight=codeformer_weight)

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
