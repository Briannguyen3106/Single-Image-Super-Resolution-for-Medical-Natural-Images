"""Source-backed SRGAN + frozen OCR adaptation, with full validation and offline assets."""
from contextlib import redirect_stdout, redirect_stderr
from io import BytesIO
from itertools import count
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import text_sr_data as data
from text_sr_components import PerceptualVGG, FrozenRecognizer, frozen, load_lpips, preservation_eligible, check_baseline_reference
from text_sr_full_validation import evaluate_all


class MixedWithWords(data.MixedTrain):
    def __getitem__(self, index):
        low, high = super().__getitem__(index)
        record = None
        if index % self.cfg["batch_size"] < self.cfg["text_per_batch"]:
            rng = np.random.default_rng(np.random.SeedSequence([self.cfg["seed"], int(index)]))
            original = self.rows[int(rng.integers(len(self.rows)))]
            record = {key: original[key] for key in ("sample_id", "focus_text", "focus_bbox_hr_xyxy")}
        return low, high, record


def collate_words(batch):
    return torch.stack([r[0] for r in batch]), torch.stack([r[1] for r in batch]), [r[2] for r in batch]


def state_cpu(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def save_bundle(folder, root, run_id, step):
    files = {p.relative_to(folder).as_posix(): {"bytes": p.stat().st_size, "sha256": data.digest(p.read_bytes())}
             for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".part") and p.name != "bundle_manifest.json"}
    manifest = {"kind": "text_sr_v2_output_v1", "run_id": run_id, "step": step, "files": files}
    if "last.pt" in files:
        manifest["last_sha256"] = files["last.pt"]["sha256"]
    data.atomic(folder/"bundle_manifest.json", data.json_bytes(manifest))
    target = Path(root)/f"text_sr_v2_{run_id}_u{step:07d}.zip"
    with ZipFile(target.with_suffix(".zip.part"), "w", ZIP_STORED) as archive:
        for p in folder.rglob("*"):
            if p.is_file() and not p.name.endswith(".part"):
                archive.write(p,p.relative_to(folder).as_posix())
    os.replace(target.with_suffix(".zip.part"),target)
    return target


def restore_v2(run_id, folder, requested=None, require_last=True):
    candidates = {}
    for root, _, files in os.walk("/kaggle/input"):
        for name in files:
            path = Path(root)/name
            options = [data.Bundle(path.parent)] if name == "bundle_manifest.json" else [data.Bundle(path)] if name.endswith(".zip") else []
            for bundle in options:
                if requested and bundle.path != str(Path(requested)):
                    continue
                try:
                    manifest = json.loads(bundle.read("bundle_manifest.json"))
                    if manifest.get("kind") == "text_sr_v2_output_v1" and manifest.get("run_id") == run_id and (not require_last or "last.pt" in manifest["files"]):
                        candidates.setdefault(data.digest(data.json_bytes(manifest)),(manifest,bundle))
                except (KeyError,ValueError,OSError):
                    pass
    if len(candidates) != 1:
        raise ValueError("Gắn đúng một Outputv2 của lượt này đểresume; có nhiều gói thì chỉ định RESUME_SOURCE.")
    manifest, bundle = next(iter(candidates.values()))
    data.restore_files(bundle, folder)
    if require_last and data.digest((folder/"last.pt").read_bytes()) != manifest["last_sha256"]:
        raise ValueError("Last v2 hash mismatch")


def setup(cfg, controls, assets):
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Chạy notebook trênKaggleT4, không tự chạySR/traininglocal.")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    bundles = data.discover("/kaggle/input", controls.get("input_paths"),
        {"inventory": assets["div_inventory"], "catalog_sha256": assets["div_catalog"], "split_bytes": assets["split_bytes"]})
    rows, split, inventory, initial, fingerprints = data.prepare_inputs(bundles,assets["exclusions"],assets["accepted"],assets["split_bytes"],assets["div_catalog"])
    manifest = json.loads(bundles["pretrain"].read("text_sr_pretrain_manifest.json"))
    if manifest.get("version") != "perceptual_ocr_v2":
        raise ValueError("Cần gói text_sr_v2_inputs.zip mới; gói G145k cũ không có OCR/VGG/LPIPS/D.")
    target = Path("/tmp/text_sr_v2_assets")/assets["asset_identity"]
    for name, record in assets["asset_files"].items():
        content = bundles["pretrain"].read(name)
        if len(content) != record["bytes"] or data.digest(content) != record["sha256"]:
            raise ValueError("Asset không khớp nguồn đã kiểm: "+name)
        data.atomic(target/name,content)
    sys.path.insert(0,str(target/"vendor"))
    for name in list(sys.modules):
        if name == "lpips" or name.startswith("lpips."):
            del sys.modules[name]
    from text_sr_model import MSRResNet
    model = MSRResNet(num_in_ch=3,num_out_ch=3,num_feat=64,num_block=16,upscale=4).cuda()
    original = torch.load(BytesIO(initial),map_location="cpu",weights_only=True)
    model.load_state_dict(original["model"],strict=True)
    recognizer = FrozenRecognizer(target/"ocr_teacher_g2.pth",assets["ocr_training_characters"]).cuda()
    evaluator = FrozenRecognizer(target/"ocr_evaluator_g2.pth",assets["ocr_evaluation_characters"]).cuda()
    metric = load_lpips(target/"alexnet_features.pt",target/"lpips_alex_v01.pth").cuda()
    text_store = data.Pixels(bundles["hiertext"])
    natural_store = data.Pixels(bundles["div2k"], "/tmp/text_sr_v2_natural/"+fingerprints["div2k_inventory_sha256"])
    fingerprints["asset_identity"] = assets["asset_identity"]
    fingerprints["implementation"] = {p.name:data.digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")}
    return model,recognizer,evaluator,metric,text_store,natural_store,rows,split,inventory,fingerprints,target


def execute(cfg, controls, assets):
    started = time.perf_counter()
    root = Path(controls["output_root"])
    root.mkdir(parents=True,exist_ok=True)
    environment = {"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"torch":str(torch.__version__),
                   "action":controls["action"],"new_model_results_claimed_before_execution":False}
    model,recognizer,evaluator,metric,text_store,natural_store,rows,split,inventory,fingerprints,target = setup(cfg,controls,assets)
    run_id = data.digest(data.json_bytes({"config":cfg,"inputs":fingerprints}))[:24]
    folder = root/(("assessment_" if controls["action"]=="validate_existing" else "run_")+run_id)
    folder.mkdir(parents=True,exist_ok=True)
    if controls["action"] == "finetune" and controls.get("resume") and not (folder/"last.pt").exists():
        restore_v2(run_id,folder,controls.get("resume_source"))
    if controls["action"] == "validate_existing" and controls.get("resume") and not (folder/"SRGAN145k/validation_identity.json").exists():
        restore_v2(run_id,folder,controls.get("resume_source"),require_last=False)
    log_path = folder/"workflow.log"
    with log_path.open("a",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            if controls["action"] == "validate_existing":
                summaries = {}
                for label,filename in (("SRGAN145k","srgan145k.pt"),):
                    checkpoint = torch.load(target/filename,map_location="cpu",weights_only=True)
                    model.load_state_dict(checkpoint["model"],strict=True)
                    summaries[label] = evaluate_all(model,text_store,natural_store,rows["validation"],split["val_ids"],inventory,
                        evaluator,metric,folder/label,{"inputs":fingerprints,"protocol_version":"full_float_rgb_ocr_v2"},batch_size=cfg["validation_batch_size"])
                    if label=="SRGAN145k":
                        data.atomic(folder/"baseline_reproduction.json",data.json_bytes(check_baseline_reference(assets["baseline_reference"],summaries[label])))
                result={"status":"full_baseline_assessment_complete","models":summaries,
                        "source_model":"SRGAN145k","discarded_fidelity20k_included":False,"training_executed":False}
            elif controls["action"] == "finetune":
                result = train(cfg,controls,assets,folder,model,recognizer,evaluator,metric,text_store,natural_store,rows,split,inventory,fingerprints,target,run_id,started)
            else:
                raise ValueError("ACTION phải là validate_existing hoặc finetune.")
        except KeyboardInterrupt:
            result={"status":"interrupted","note":"Không ghi RAM dở lên checkpoint; validation chunk đã hoàn tất được giữ."}
        except Exception as error:
            traceback.print_exc()
            result={"status":"failed","error":f"{type(error).__name__}: {error}"}
    data.atomic(folder/"environment.json",data.json_bytes(environment))
    data.atomic(folder/"configuration.json",data.json_bytes({"config":cfg,"inputs":fingerprints}))
    for p in Path(__file__).parent.glob("*"):
        if p.is_file() and p.suffix in (".py",".txt"):
            data.atomic(folder/"source"/p.name,p.read_bytes())
    step = int(torch.load(folder/"last.pt",map_location="cpu",weights_only=True)["step"]) if (folder/"last.pt").exists() else 0
    result.update(run_id=run_id,elapsed_minutes=round((time.perf_counter()-started)/60,2),log=str(log_path))
    data.atomic(folder/"final_summary.json",data.json_bytes(result))
    archive = save_bundle(folder,root,run_id,step)
    return {"status":result["status"],"run_id":run_id,"step":step,"output_zip":str(archive),
            "summary":str(folder/"final_summary.json"),"error":result.get("error"),"elapsed_minutes":result["elapsed_minutes"]}


def train(cfg,controls,assets,folder,model,recognizer,evaluator,metric,text_store,natural_store,rows,split,inventory,fingerprints,target,run_id,started):
    from discriminator_arch import VGGStyleDiscriminator
    random.seed(cfg["seed"]);np.random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"])
    discriminator = VGGStyleDiscriminator(3,64,input_size=128).cuda()
    discriminator.load_state_dict(torch.load(target/"discriminator400k.pt",map_location="cpu",weights_only=True),strict=True)
    vgg = frozen(PerceptualVGG(target/"vgg19_conv5_4.pt")).cuda()
    optimizer_g = torch.optim.Adam(model.parameters(),lr=cfg["lr_g"],betas=(.9,.99))
    optimizer_d = torch.optim.Adam(discriminator.parameters(),lr=cfg["lr_d"],betas=(.9,.99))
    scaler = torch.amp.GradScaler("cuda",init_scale=1024.0)
    step,cursor,skipped,best_step,pending = 0,0,0,0,True
    baseline,history,best_cer = None,[],float("inf")
    if controls.get("resume"):
        if not (folder/"last.pt").exists():
            restore_v2(run_id,folder,controls.get("resume_source"))
        saved = torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
        if saved["kind"]!="text_sr_v2_resume_v1" or saved["config"]!=cfg or saved["fingerprints"]!=fingerprints:
            raise ValueError("Không resume khác code/recipe/data. Không dùng last của lượt fidelityv1.")
        model.load_state_dict(saved["model"],strict=True);discriminator.load_state_dict(saved["discriminator"],strict=True)
        for opt,key in ((optimizer_g,"optimizer_g"),(optimizer_d,"optimizer_d")):
            opt.load_state_dict(saved[key])
            for state in opt.state.values():
                for name,value in state.items():
                    if torch.is_tensor(value) and name!="step":state[name]=value.cuda()
        scaler.load_state_dict(saved["scaler"])
        step,cursor,skipped = saved["step"],saved["cursor"],saved["amp_pair_skips"]
        baseline,history,best_step,best_cer,pending = saved["baseline"],saved["history"],saved["best_step"],saved["best_cer"],saved["pending_validation"]
        torch.set_rng_state(saved["rng_cpu"]);torch.cuda.set_rng_state(saved["rng_cuda"],0)
    elif (folder/"last.pt").exists():
        raise ValueError("Đã có lượt này; đặt RESUME=True, không khởi tạo lạiG.")

    def commit():
        data.save_pt(folder/"last.pt",{"kind":"text_sr_v2_resume_v1","run_id":run_id,"config":cfg,"fingerprints":fingerprints,
            "model":state_cpu(model),"discriminator":state_cpu(discriminator),"optimizer_g":optimizer_g.state_dict(),
            "optimizer_d":optimizer_d.state_dict(),"scaler":scaler.state_dict(),"step":step,"cursor":cursor,"amp_pair_skips":skipped,
            "baseline":baseline,"history":history,"best_step":best_step,"best_cer":best_cer,"pending_validation":pending,
            "rng_cpu":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state(0)})

    def validation():
        nonlocal baseline,pending,best_step,best_cer
        values=evaluate_all(model,text_store,natural_store,rows["validation"],split["val_ids"],inventory,evaluator,metric,
            folder/"validation"/f"u{step:07d}",{"inputs":fingerprints,"protocol_version":"full_float_rgb_ocr_v2"},batch_size=cfg["validation_batch_size"])
        if baseline is None:
            data.atomic(folder/"baseline_reproduction.json",data.json_bytes(check_baseline_reference(assets["baseline_reference"],values)))
            baseline=values
        eligible,reasons=preservation_eligible(baseline,values)
        if step==0 or eligible and values["text_CER"]<best_cer:
            best_step,best_cer=step,values["text_CER"]
            data.save_pt(folder/"best.pt",{"kind":"text_sr_v2_G_inference_v1","model":state_cpu(model),"step":step,"config":cfg,
                "run_id":run_id,"metrics":values,"acceptance_checks":reasons})
        history.append({"step":step,"metrics":values,"eligible":eligible,"acceptance_checks":reasons})
        data.atomic(folder/"history.json",data.json_bytes(history));pending=False;commit()

    if not (folder/"last.pt").exists():commit()
    if pending:validation()
    dataset=MixedWithWords(cfg,text_store,natural_store,rows["train"],split["train_ids"],inventory)
    loader=DataLoader(dataset,batch_size=cfg["batch_size"],sampler=count(cursor),num_workers=2,pin_memory=True,
        prefetch_factor=2,persistent_workers=True,collate_fn=collate_words,generator=torch.Generator().manual_seed(cfg["seed"]))
    reason="completed";consecutive_skips=0
    for low,high,word_records in loader:
        if step>=cfg["total_updates"]:break
        if time.perf_counter()-started>controls["session_hours"]*3600:
            reason="session_time_limit";commit();break
        model.train();discriminator.train()
        for opt,initial in ((optimizer_g,cfg["lr_g"]),(optimizer_d,cfg["lr_d"])):
            rate=cfg["min_lr"]+(initial-cfg["min_lr"])*(1+math.cos(math.pi*step/cfg["total_updates"]))/2
            for group in opt.param_groups:group["lr"]=rate
        low,high=low.cuda(non_blocking=True),high.cuda(non_blocking=True)
        # Preserve BatchNorm buffers on a skipped AMP pair; parameters are stepped only after BOTH gradients pass.
        bn_buffers={name:value.detach().clone() for name,value in discriminator.named_buffers()}
        discriminator.requires_grad_(False);optimizer_g.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            prediction=model(low);fake_for_g=discriminator(prediction)
        pixel=F.l1_loss(prediction.float(),high)
        with torch.no_grad():target_features=vgg(high)
        perceptual=F.l1_loss(vgg(prediction.float()),target_features)
        adversarial=F.binary_cross_entropy_with_logits(fake_for_g.float(),torch.ones_like(fake_for_g,dtype=torch.float32))
        ctc,coverage=recognizer.content_loss(prediction,word_records)
        g_loss=cfg["pixel_weight"]*pixel+cfg["perceptual_weight"]*perceptual+cfg["gan_weight"]*adversarial+cfg["ocr_weight"]*ctc
        if not torch.isfinite(g_loss):raise FloatingPointError("Non-finite G loss")
        scaler.scale(g_loss).backward()
        discriminator.requires_grad_(True);optimizer_d.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            real=discriminator(high);fake=discriminator(prediction.detach())
        d_loss=F.binary_cross_entropy_with_logits(real.float(),torch.ones_like(real,dtype=torch.float32))+F.binary_cross_entropy_with_logits(fake.float(),torch.zeros_like(fake,dtype=torch.float32))
        if not torch.isfinite(d_loss):raise FloatingPointError("Non-finite D loss")
        scaler.scale(d_loss).backward();scaler.unscale_(optimizer_g);scaler.unscale_(optimizer_d)
        norm_g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
        norm_d=torch.nn.utils.clip_grad_norm_(discriminator.parameters(),1.,error_if_nonfinite=False)
        cursor+=cfg["batch_size"]
        if not bool(torch.isfinite(norm_g) and torch.isfinite(norm_d)):
            for name,value in discriminator.named_buffers():value.copy_(bn_buffers[name])
            scaler.update(new_scale=scaler.get_scale()/2);skipped+=1;consecutive_skips+=1
            if consecutive_skips>=8:raise FloatingPointError("AMP8pair bịbỏ liên tiếp; giữlast, không đổi recipe tự động.")
            continue
        scaler.step(optimizer_g);scaler.step(optimizer_d);scaler.update();step+=1;consecutive_skips=0
        pending=step%cfg["validate_every"]==0 or step==cfg["total_updates"]
        if step%100==0:
            print(json.dumps({"step":step,"pixel":float(pixel.detach()),"VGG":float(perceptual.detach()),"GAN":float(adversarial.detach()),
                "OCR_CTC":float(ctc.detach()),"G":float(g_loss.detach()),"D":float(d_loss.detach()),"OCR_coverage":coverage}),flush=True)
        if step%cfg["save_every"]==0 or pending:commit()
        if pending:validation()
    return {"status":reason,"saved_step":step,"best_step":best_step,"best_CER":best_cer,"pending_validation":pending,
            "baseline":baseline,"history_entries":len(history),"note":"No automatic web replacement; best0 means no eligible general upgrade."}
