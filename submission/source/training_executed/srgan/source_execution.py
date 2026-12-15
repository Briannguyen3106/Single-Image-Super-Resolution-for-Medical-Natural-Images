from importlib.util import find_spec
import subprocess
import sys

if find_spec('torch') is None or find_spec('torchvision') is None:
    raise RuntimeError('Chọn môi trường Kaggle GPU có Torch và torchvision. Notebook không cài lại hai gói này.')
packages = {'lpips':'lpips==0.1.4', 'skimage':'scikit-image',
            'PIL':'Pillow', 'matplotlib':'matplotlib', 'numpy':'numpy'}
missing = [package for module,package in packages.items() if find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','--no-deps',*missing])
else:
    print('Các thư viện cần thiết đã có. Giữ nguyên Torch và torchvision.')


import csv
import hashlib
import json
import math
import os
import random
import shutil
import stat
import time
import zipfile
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from uuid import uuid4
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import torch.nn.init as init
from torch.nn.modules.batchnorm import _BatchNorm
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import Dataset, DataLoader, Sampler
from skimage.metrics import structural_similarity
import lpips

if globals().get('_LESSON25_INITIALIZED', False):
    raise RuntimeError('Kernel đã có lượt Lesson25. Xuất last đã commit rồi restart kernel để đổi setup.')
SESSION_START = time.monotonic()
SESSION_HOURS = 10.5
SESSION_DEADLINE = SESSION_START + SESSION_HOURS * 3600
DATA_ROOT_OVERRIDE = None
RESUME_FROM = None
EXPECTED_RUN_ID = None
G_PRETRAIN_FROM = 'auto'
VGG_WEIGHTS_FROM = 'auto'
NUM_WORKERS = 2
TRAIN_FALLBACK_MB = 512
TRAIN_MEMMAP_OPEN = 64
CACHE_RESERVE_MB = 1024
VAL_CACHE_MB = 1024
TILE_CORE = 256
PREVIEW_IDS = ['0007', '0518', '0575']
PREVIEW_CROPS_HR = {'0518': [924, 384, 192, 192]}
SAVE_EVERY = 1000
VAL_EVERY = 5000
PRETRAIN_SHA = 'be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664'
VGG_FEATURE_SHA = '89b9f3829dfc2d9ec1938a8c6f66f62f5b9f9e68cec903b4c3beb853d711f3b8'
BICUBIC_SHA = '9cea7bdf78660c577c37f6862057ded6f5baf6ec5e58ec1a159132ed831fde9b'
BASELINE_METRICS_SHA = 'a75b89808753d615fe1bf3760242cfc0902ad616c2cac478df87e8c08028c740'
ROOT = Path('/kaggle/working/sr_project')
TEMP = Path('/kaggle/temp/lesson25')
TEMP.mkdir(parents=True, exist_ok=True)

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def choose_source(value, input_root, role):
    if value != 'auto':
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f'Không thấy nguồn {role}: {path}')
        return path
    candidates = []
    for path in Path(input_root).rglob('*'):
        if not path.is_file():
            continue
        if role == 'resume':
            accept = (path.match('lesson25_*_u[0-9]*_*.zip') or
                      path.name == 'last.pt' and 'lesson25' in str(path).lower())
        else:
            accept = path.name == 'best.pt' or path.match('lesson25_*pretrain*.zip')
        if accept:
            candidates.append(path)
    if len(candidates) != 1:
        listing = '\n'.join(str(p) for p in sorted(candidates)) or '(không có)'
        raise ValueError(f'Cần đúng một nguồn {role}. Đặt đường dẫn cụ thể nếu thiếu hoặc nhiều bản.\n{listing}')
    return candidates[0]

def unpack_source(source, role):
    if source.suffix.lower() != '.zip':
        return source
    destination = TEMP / (role + '_' + uuid4().hex[:8])
    destination.mkdir()
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            normalized = member.filename.replace('\\', '/')
            rel = Path(normalized)
            if normalized.startswith('/') or rel.is_absolute() or '..' in rel.parts or ':' in str(rel) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'Đường dẫn ZIP không hợp lệ: {member.filename}')
            if role == 'pretrain' and rel.name not in {'best.pt', 'pretrain_manifest.json', 'baseline_metrics.json', 'bicubic.json', 'baseline_per_image.csv', 'split.json', 'vgg19_conv5_4.pt'}:
                continue
            target = destination / rel
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'Đường dẫn ZIP vượt thư mục đích: {member.filename}')
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open('wb') as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
    name = 'last.pt' if role == 'resume' else 'best.pt'
    found = list(destination.rglob(name))
    if len(found) != 1:
        raise ValueError(f'ZIP {role} phải chứa đúng một {name}.')
    return found[0]

def resolve_vgg_source(value, source_checkpoint, input_root):
    if value != 'auto':
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f'Không thấy VGG feature weights: {source}')
    elif (source_checkpoint.parent/'vgg19_conv5_4.pt').is_file():
        source = source_checkpoint.parent/'vgg19_conv5_4.pt'
    else:
        candidates = sorted(path for path in Path(input_root).rglob('*')
            if path.is_file() and (path.name == 'vgg19_conv5_4.pt' or path.match('lesson25_*pretrain*.zip')))
        if len(candidates) > 1:
            raise ValueError('Có nhiều nguồn VGG. Đặt VGG_WEIGHTS_FROM thành file vgg19_conv5_4.pt cụ thể.')
        if not candidates:
            return None
        source = candidates[0]
        if source.suffix.lower() == '.zip':
            destination = TEMP/('vgg_'+uuid4().hex[:8])
            destination.mkdir()
            with zipfile.ZipFile(source) as archive:
                members = [member for member in archive.infolist()
                           if member.filename == 'vgg19_conv5_4.pt']
                if len(members) != 1:
                    raise ValueError('Gói pretrain phải có đúng một vgg19_conv5_4.pt tại root.')
                source = destination/'vgg19_conv5_4.pt'
                with archive.open(members[0]) as src, source.open('wb') as out:
                    shutil.copyfileobj(src,out,length=1024*1024)
    if file_sha256(source) != VGG_FEATURE_SHA:
        raise ValueError('VGG feature weights không khớp bản ImageNet đã bàn giao.')
    return source

def validate_resume_payload(saved):
    required = {'kind','config','catalog_sha256','model','discriminator','optimizer_g','optimizer_d',
                'scheduler_g','scheduler_d','rng','state','runtime','next_sample_index'}
    if not required.issubset(saved) or saved['kind'] != CONFIG['kind'] or saved['config'] != CONFIG:
        raise ValueError('Resume phải là last đầy đủ của Lesson25 cùng recipe.')
    if saved['catalog_sha256'] != CATALOG_SHA:
        raise ValueError('Catalog resume khác dữ liệu đã chốt.')
    state = saved['state']
    step = state.get('step')
    if type(step) is not int or not 0 <= step <= CONFIG['total_updates']:
        raise ValueError('Mốc GAN update không hợp lệ.')
    if type(state.get('pending_validation')) is not bool:
        raise ValueError('Thiếu trạng thái validation đã commit.')
    if saved['next_sample_index'] != step*CONFIG['batch_size']:
        raise ValueError('Sampler cursor không khớp GAN update.')
    if state['pending_validation'] and step % VAL_EVERY:
        raise ValueError('Validation pending phải ở mốc validation.')
    end = step if state['pending_validation'] else step//VAL_EVERY*VAL_EVERY+1
    expected_history = list(range(0,end,VAL_EVERY))
    history = state.get('history',[])
    if [row.get('step') for row in history] != expected_history:
        raise ValueError('History thiếu, trùng hoặc vượt mốc validation đã commit.')
    if history:
        minimum = min(float(row['LPIPS']) for row in history)
        best = state.get('best')
        if best is None or best['step'] not in expected_history or abs(float(best['metrics']['LPIPS'])-minimum) > 1e-12:
            raise ValueError('BestLPIPS không khớp history đã commit.')
    elif state.get('best') is not None:
        raise ValueError('Không thể có best trước validation đầu.')
    expected_lr = CONFIG['lr']*CONFIG['gamma']**sum(step >= mark for mark in CONFIG['milestones'])
    for suffix in ['g','d']:
        scheduler = saved['scheduler_'+suffix]
        optimizer = saved['optimizer_'+suffix]
        if (scheduler.get('last_epoch') != step or scheduler.get('gamma') != CONFIG['gamma']
                or dict(scheduler.get('milestones',{})) != dict.fromkeys(CONFIG['milestones'],1)):
            raise ValueError(f'Scheduler{suffix} không khớp recipe/update.')
        groups = optimizer.get('param_groups',[])
        if len(groups) != 1 or not math.isclose(groups[0]['lr'],expected_lr,rel_tol=1e-12):
            raise ValueError(f'LR optimizer{suffix} không khớp lịch đã commit.')
        group = groups[0]
        if (tuple(group['betas']) != tuple(CONFIG['betas']) or group['eps'] != CONFIG['eps']
                or group['weight_decay'] != CONFIG['weight_decay']):
            raise ValueError(f'Adam{suffix} khác cấu hình đã chốt.')
    if EXPECTED_RUN_ID is not None and state.get('logical_run_id') != EXPECTED_RUN_ID:
        raise ValueError('Nguồn resume thuộc logical run khác.')
    return state

assert Path('/kaggle/input').is_dir(), 'Notebook dành cho Kaggle, không chạy training local.'
assert torch.cuda.is_available(), 'Bật GPU T4 trong Kaggle.'
assert 'T4' in torch.cuda.get_device_name(0), 'Recipe đã chốt cho Kaggle T4.'
torch.set_default_dtype(torch.float32)
DEVICE = torch.device('cuda:0')
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if hasattr(torch.backends.cudnn.conv, 'fp32_precision'):
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
else:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

SPLIT = {'seed': 42, 'train_ids': ['0001', '0002', '0003', '0004', '0005', '0006', '0008', '0009', '0010', '0011', '0012', '0013', '0014', '0015', '0016', '0017', '0018', '0019', '0020', '0021', '0022', '0023', '0024', '0025', '0027', '0029', '0030', '0032', '0034', '0035', '0036', '0037', '0038', '0039', '0040', '0041', '0042', '0043', '0044', '0045', '0046', '0047', '0048', '0049', '0050', '0051', '0052', '0053', '0054', '0055', '0056', '0057', '0058', '0059', '0060', '0061', '0062', '0063', '0064', '0065', '0066', '0067', '0068', '0069', '0070', '0071', '0072', '0073', '0074', '0075', '0076', '0077', '0078', '0079', '0080', '0081', '0082', '0083', '0084', '0085', '0086', '0087', '0088', '0089', '0091', '0092', '0093', '0094', '0097', '0098', '0099', '0101', '0102', '0103', '0104', '0106', '0107', '0108', '0109', '0110', '0111', '0112', '0113', '0114', '0116', '0117', '0118', '0119', '0120', '0121', '0122', '0123', '0124', '0125', '0126', '0127', '0128', '0129', '0130', '0131', '0132', '0133', '0134', '0135', '0136', '0137', '0138', '0139', '0140', '0141', '0142', '0144', '0145', '0146', '0147', '0148', '0149', '0150', '0151', '0152', '0153', '0154', '0155', '0156', '0157', '0158', '0159', '0161', '0162', '0163', '0165', '0166', '0167', '0168', '0169', '0170', '0171', '0172', '0173', '0174', '0175', '0176', '0177', '0178', '0179', '0180', '0181', '0182', '0183', '0184', '0185', '0186', '0187', '0188', '0189', '0190', '0191', '0192', '0193', '0194', '0195', '0196', '0197', '0198', '0199', '0200', '0201', '0202', '0203', '0205', '0206', '0207', '0208', '0209', '0210', '0211', '0212', '0213', '0214', '0215', '0216', '0217', '0218', '0219', '0220', '0222', '0223', '0225', '0227', '0228', '0230', '0231', '0232', '0233', '0234', '0235', '0236', '0237', '0238', '0240', '0241', '0242', '0243', '0244', '0245', '0246', '0247', '0248', '0249', '0250', '0252', '0253', '0254', '0255', '0256', '0257', '0258', '0259', '0260', '0261', '0262', '0263', '0264', '0265', '0266', '0267', '0268', '0269', '0270', '0271', '0272', '0273', '0274', '0275', '0276', '0277', '0278', '0279', '0280', '0281', '0283', '0284', '0286', '0287', '0288', '0289', '0290', '0291', '0292', '0293', '0294', '0295', '0296', '0297', '0298', '0299', '0300', '0301', '0302', '0303', '0304', '0305', '0306', '0307', '0308', '0309', '0310', '0311', '0312', '0313', '0314', '0315', '0316', '0317', '0318', '0319', '0320', '0321', '0322', '0323', '0324', '0325', '0326', '0327', '0328', '0329', '0330', '0331', '0332', '0333', '0334', '0335', '0336', '0337', '0338', '0339', '0340', '0341', '0342', '0343', '0344', '0346', '0347', '0348', '0350', '0351', '0352', '0354', '0355', '0356', '0357', '0358', '0359', '0360', '0361', '0362', '0363', '0364', '0365', '0366', '0367', '0369', '0370', '0371', '0372', '0373', '0374', '0375', '0376', '0377', '0378', '0379', '0380', '0381', '0382', '0383', '0384', '0385', '0386', '0387', '0388', '0389', '0391', '0392', '0393', '0394', '0395', '0396', '0397', '0398', '0399', '0400', '0401', '0402', '0403', '0404', '0405', '0406', '0407', '0408', '0409', '0410', '0411', '0412', '0413', '0414', '0415', '0416', '0417', '0418', '0419', '0420', '0421', '0422', '0423', '0424', '0425', '0426', '0427', '0428', '0429', '0431', '0432', '0434', '0435', '0436', '0437', '0438', '0439', '0440', '0441', '0442', '0443', '0444', '0445', '0446', '0447', '0448', '0449', '0450', '0451', '0452', '0453', '0454', '0455', '0456', '0457', '0458', '0459', '0461', '0462', '0463', '0464', '0465', '0466', '0467', '0468', '0469', '0470', '0471', '0472', '0473', '0474', '0475', '0476', '0477', '0478', '0479', '0480', '0481', '0482', '0483', '0484', '0485', '0486', '0487', '0488', '0489', '0490', '0491', '0492', '0493', '0494', '0495', '0496', '0497', '0498', '0499', '0500', '0501', '0502', '0503', '0504', '0505', '0506', '0507', '0508', '0509', '0510', '0511', '0512', '0513', '0514', '0515', '0516', '0517', '0519', '0520', '0521', '0522', '0523', '0524', '0525', '0526', '0527', '0528', '0529', '0530', '0531', '0532', '0533', '0534', '0535', '0536', '0537', '0538', '0539', '0540', '0541', '0542', '0543', '0544', '0545', '0546', '0547', '0548', '0549', '0550', '0551', '0552', '0553', '0554', '0555', '0556', '0557', '0558', '0560', '0561', '0562', '0563', '0564', '0565', '0566', '0567', '0568', '0569', '0570', '0571', '0572', '0573', '0574', '0576', '0577', '0578', '0579', '0580', '0581', '0582', '0583', '0584', '0585', '0586', '0587', '0588', '0589', '0590', '0591', '0592', '0593', '0594', '0595', '0596', '0597', '0598', '0599', '0600', '0601', '0602', '0603', '0606', '0607', '0608', '0609', '0610', '0611', '0612', '0613', '0614', '0615', '0616', '0618', '0619', '0620', '0621', '0622', '0623', '0624', '0625', '0626', '0627', '0628', '0629', '0630', '0631', '0632', '0633', '0634', '0635', '0636', '0637', '0638', '0639', '0640', '0641', '0642', '0643', '0644', '0645', '0646', '0647', '0648', '0649', '0650', '0651', '0652', '0653', '0654', '0656', '0657', '0658', '0659', '0660', '0661', '0662', '0663', '0664', '0665', '0667', '0668', '0669', '0670', '0671', '0672', '0673', '0674', '0675', '0676', '0677', '0678', '0679', '0680', '0681', '0682', '0683', '0684', '0685', '0686', '0687', '0688', '0689', '0690', '0691', '0692', '0694', '0695', '0696', '0697', '0698', '0699', '0700', '0701', '0702', '0703', '0704', '0705', '0706', '0707', '0708', '0709', '0710', '0711', '0712', '0713', '0714', '0716', '0717', '0718', '0720', '0721', '0722', '0723', '0724', '0725', '0726', '0727', '0728', '0729', '0730', '0731', '0732', '0733', '0735', '0736', '0737', '0738', '0739', '0740', '0741', '0742', '0743', '0744', '0745', '0746', '0747', '0748', '0749', '0750', '0751', '0752', '0753', '0754', '0756', '0757', '0758', '0761', '0762', '0763', '0764', '0765', '0767', '0768', '0769', '0770', '0771', '0772', '0773', '0774', '0775', '0776', '0777', '0778', '0779', '0780', '0781', '0782', '0783', '0784', '0786', '0787', '0789', '0790', '0792', '0793', '0794', '0795', '0796', '0797', '0798', '0799', '0800'], 'val_ids': ['0007', '0026', '0028', '0031', '0033', '0090', '0095', '0096', '0100', '0105', '0115', '0143', '0160', '0164', '0204', '0221', '0224', '0226', '0229', '0239', '0251', '0282', '0285', '0345', '0349', '0353', '0368', '0390', '0430', '0433', '0460', '0518', '0559', '0575', '0604', '0605', '0617', '0655', '0666', '0693', '0715', '0719', '0734', '0755', '0759', '0760', '0766', '0785', '0788', '0791']}
MANIFEST_SHA = '6b143c06fd5d383aa2c2288753a68fb06c7569ad3a40474ab6c36ee87c908b48'
CATALOG_SHA = '09c150946576608221c5f6fc970edbb576bec298e15abb3d8641cb05430aa12e'
REFERENCE = {'repository': 'https://github.com/XPixelGroup/BasicSR', 'commit': 'b638e0e09efa150293423adab6f47a335fb8cd1a', 'experiment': '004_MSRGAN_x4_f64b16_DIV2K_400k_B16G1_wandb', 'discriminator_commit': '8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a', 'adaptation': 'project750_50_original_image_sampler_best995k_noEMA', 'source_files': {'tools/lesson24_reader.py': 'edcd8fd3cf65f61b110af984edfd429bd5a35591ce55c55c63362936e4105352', 'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/srresnet_arch.py': '0bbdfad00039d01ad09be5705914f2be5c073083f18c076f76ef534f4dd0ae9f', 'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/vgg_arch.py': '1069ee85af01635f2c57a355cbbcd876a524db3316930e65e14db1dbe0d4b5e0', 'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/losses.py': '5a6a766d074330de37898b3c9d37568a2091744278be1e090fbdee69d8ef4b10', 'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/srgan_model.py': '3b8c8049e05c86fd33afafbbded631cfb70daeb3f5dead471b0d7e82ff755170', 'outputs/srgan_reference_basicsr/train_004_MSRGAN_20200711_154512.log': 'e0aa6afdc6e2dd1d899b6c11d0752704f5a69fbbedc8e660a343fcf190a826d2', 'outputs/code_audit/lesson18_reference/basicsr/archs/discriminator_arch.py': 'e7d403d3c21edc4e3ff40dd0bae5a204fc0a40d4ac04e67635fed87ff2ed4445'}, 'vgg_weights': {'id': 'VGG19_IMAGENET1K_V1', 'original_url': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth', 'original_sha256': 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44', 'feature_sha256': '89b9f3829dfc2d9ec1938a8c6f66f62f5b9f9e68cec903b4c3beb853d711f3b8'}}
BASICSR_LICENSE = '                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\n   1. Definitions.\n\n      "License" shall mean the terms and conditions for use, reproduction,\n      and distribution as defined by Sections 1 through 9 of this document.\n\n      "Licensor" shall mean the copyright owner or entity authorized by\n      the copyright owner that is granting the License.\n\n      "Legal Entity" shall mean the union of the acting entity and all\n      other entities that control, are controlled by, or are under common\n      control with that entity. For the purposes of this definition,\n      "control" means (i) the power, direct or indirect, to cause the\n      direction or management of such entity, whether by contract or\n      otherwise, or (ii) ownership of fifty percent (50%) or more of the\n      outstanding shares, or (iii) beneficial ownership of such entity.\n\n      "You" (or "Your") shall mean an individual or Legal Entity\n      exercising permissions granted by this License.\n\n      "Source" form shall mean the preferred form for making modifications,\n      including but not limited to software source code, documentation\n      source, and configuration files.\n\n      "Object" form shall mean any form resulting from mechanical\n      transformation or translation of a Source form, including but\n      not limited to compiled object code, generated documentation,\n      and conversions to other media types.\n\n      "Work" shall mean the work of authorship, whether in Source or\n      Object form, made available under the License, as indicated by a\n      copyright notice that is included in or attached to the work\n      (an example is provided in the Appendix below).\n\n      "Derivative Works" shall mean any work, whether in Source or Object\n      form, that is based on (or derived from) the Work and for which the\n      editorial revisions, annotations, elaborations, or other modifications\n      represent, as a whole, an original work of authorship. For the purposes\n      of this License, Derivative Works shall not include works that remain\n      separable from, or merely link (or bind by name) to the interfaces of,\n      the Work and Derivative Works thereof.\n\n      "Contribution" shall mean any work of authorship, including\n      the original version of the Work and any modifications or additions\n      to that Work or Derivative Works thereof, that is intentionally\n      submitted to Licensor for inclusion in the Work by the copyright owner\n      or by an individual or Legal Entity authorized to submit on behalf of\n      the copyright owner. For the purposes of this definition, "submitted"\n      means any form of electronic, verbal, or written communication sent\n      to the Licensor or its representatives, including but not limited to\n      communication on electronic mailing lists, source code control systems,\n      and issue tracking systems that are managed by, or on behalf of, the\n      Licensor for the purpose of discussing and improving the Work, but\n      excluding communication that is conspicuously marked or otherwise\n      designated in writing by the copyright owner as "Not a Contribution."\n\n      "Contributor" shall mean Licensor and any individual or Legal Entity\n      on behalf of whom a Contribution has been received by Licensor and\n      subsequently incorporated within the Work.\n\n   2. Grant of Copyright License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      copyright license to reproduce, prepare Derivative Works of,\n      publicly display, publicly perform, sublicense, and distribute the\n      Work and such Derivative Works in Source or Object form.\n\n   3. Grant of Patent License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      (except as stated in this section) patent license to make, have made,\n      use, offer to sell, sell, import, and otherwise transfer the Work,\n      where such license applies only to those patent claims licensable\n      by such Contributor that are necessarily infringed by their\n      Contribution(s) alone or by combination of their Contribution(s)\n      with the Work to which such Contribution(s) was submitted. If You\n      institute patent litigation against any entity (including a\n      cross-claim or counterclaim in a lawsuit) alleging that the Work\n      or a Contribution incorporated within the Work constitutes direct\n      or contributory patent infringement, then any patent licenses\n      granted to You under this License for that Work shall terminate\n      as of the date such litigation is filed.\n\n   4. Redistribution. You may reproduce and distribute copies of the\n      Work or Derivative Works thereof in any medium, with or without\n      modifications, and in Source or Object form, provided that You\n      meet the following conditions:\n\n      (a) You must give any other recipients of the Work or\n          Derivative Works a copy of this License; and\n\n      (b) You must cause any modified files to carry prominent notices\n          stating that You changed the files; and\n\n      (c) You must retain, in the Source form of any Derivative Works\n          that You distribute, all copyright, patent, trademark, and\n          attribution notices from the Source form of the Work,\n          excluding those notices that do not pertain to any part of\n          the Derivative Works; and\n\n      (d) If the Work includes a "NOTICE" text file as part of its\n          distribution, then any Derivative Works that You distribute must\n          include a readable copy of the attribution notices contained\n          within such NOTICE file, excluding those notices that do not\n          pertain to any part of the Derivative Works, in at least one\n          of the following places: within a NOTICE text file distributed\n          as part of the Derivative Works; within the Source form or\n          documentation, if provided along with the Derivative Works; or,\n          within a display generated by the Derivative Works, if and\n          wherever such third-party notices normally appear. The contents\n          of the NOTICE file are for informational purposes only and\n          do not modify the License. You may add Your own attribution\n          notices within Derivative Works that You distribute, alongside\n          or as an addendum to the NOTICE text from the Work, provided\n          that such additional attribution notices cannot be construed\n          as modifying the License.\n\n      You may add Your own copyright statement to Your modifications and\n      may provide additional or different license terms and conditions\n      for use, reproduction, or distribution of Your modifications, or\n      for any such Derivative Works as a whole, provided Your use,\n      reproduction, and distribution of the Work otherwise complies with\n      the conditions stated in this License.\n\n   5. Submission of Contributions. Unless You explicitly state otherwise,\n      any Contribution intentionally submitted for inclusion in the Work\n      by You to the Licensor shall be under the terms and conditions of\n      this License, without any additional terms or conditions.\n      Notwithstanding the above, nothing herein shall supersede or modify\n      the terms of any separate license agreement you may have executed\n      with Licensor regarding such Contributions.\n\n   6. Trademarks. This License does not grant permission to use the trade\n      names, trademarks, service marks, or product names of the Licensor,\n      except as required for reasonable and customary use in describing the\n      origin of the Work and reproducing the content of the NOTICE file.\n\n   7. Disclaimer of Warranty. Unless required by applicable law or\n      agreed to in writing, Licensor provides the Work (and each\n      Contributor provides its Contributions) on an "AS IS" BASIS,\n      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or\n      implied, including, without limitation, any warranties or conditions\n      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A\n      PARTICULAR PURPOSE. You are solely responsible for determining the\n      appropriateness of using or redistributing the Work and assume any\n      risks associated with Your exercise of permissions under this License.\n\n   8. Limitation of Liability. In no event and under no legal theory,\n      whether in tort (including negligence), contract, or otherwise,\n      unless required by applicable law (such as deliberate and grossly\n      negligent acts) or agreed to in writing, shall any Contributor be\n      liable to You for damages, including any direct, indirect, special,\n      incidental, or consequential damages of any character arising as a\n      result of this License or out of the use or inability to use the\n      Work (including but not limited to damages for loss of goodwill,\n      work stoppage, computer failure or malfunction, or any and all\n      other commercial damages or losses), even if such Contributor\n      has been advised of the possibility of such damages.\n\n   9. Accepting Warranty or Additional Liability. While redistributing\n      the Work or Derivative Works thereof, You may choose to offer,\n      and charge a fee for, acceptance of support, warranty, indemnity,\n      or other liability obligations and/or rights consistent with this\n      License. However, in accepting such obligations, You may act only\n      on Your own behalf and on Your sole responsibility, not on behalf\n      of any other Contributor, and only if You agree to indemnify,\n      defend, and hold each Contributor harmless for any liability\n      incurred by, or claims asserted against, such Contributor by reason\n      of your accepting any such warranty or additional liability.\n\n   END OF TERMS AND CONDITIONS\n\n   APPENDIX: How to apply the Apache License to your work.\n\n      To apply the Apache License to your work, attach the following\n      boilerplate notice, with the fields enclosed by brackets "[]"\n      replaced with your own identifying information. (Don\'t include\n      the brackets!)  The text should be enclosed in the appropriate\n      comment syntax for the file format. We also recommend that a\n      file or class name and description of purpose be included on the\n      same "printed page" as the copyright notice for easier\n      identification within third-party archives.\n\n   Copyright 2018-2022 BasicSR Authors\n\n   Licensed under the Apache License, Version 2.0 (the "License");\n   you may not use this file except in compliance with the License.\n   You may obtain a copy of the License at\n\n       http://www.apache.org/licenses/LICENSE-2.0\n\n   Unless required by applicable law or agreed to in writing, software\n   distributed under the License is distributed on an "AS IS" BASIS,\n   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n   See the License for the specific language governing permissions and\n   limitations under the License.\n'
def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

class SessionBudgetReached(RuntimeError):
    pass

def require_time(reserve=120):
    if time.monotonic() + reserve >= SESSION_DEADLINE:
        raise SessionBudgetReached('Đến mốc dừng chủ động; xuất checkpoint đã lưu, không học thêm.')

CONFIG = {
    'kind': 'lesson25_msrgan_v1', 'scale': 4, 'features': 64, 'blocks': 16,
    'batch_size': 16, 'lr_patch': 32, 'hr_patch': 128, 'seed': 0,
    'pixel_weight': .01, 'perceptual_weight': 1., 'gan_weight': .005,
    'pixel_loss': 'L1_mean_raw_RGB_0_1', 'perceptual_loss': 'VGG19_conv5_4_preReLU_L1_mean_ImageNet_norm',
    'adversarial_loss': 'vanilla_BCEWithLogits_mean', 'discriminator': 'VGGStyleDiscriminator128',
    'lr': 1e-4, 'betas': [.9, .99], 'eps': 1e-8, 'weight_decay': 0.,
    'total_updates': 400000, 'milestones': [50000, 100000, 200000, 300000], 'gamma': .5,
    'precision': 'IEEE_FP32', 'ema': False, 'manifest_sha256': MANIFEST_SHA,
    'pretrain_sha256': PRETRAIN_SHA, 'sampling_namespace': 'lesson24',
    'sampling': 'uniform_image_with_replacement_stateless_sha256_sample_index_v1',
    'augmentation': 'paired_hflip_vflip_transpose_p0.5',
    'primary_protocol': 'RGB_float_clamp_full_PSNR_fullmapSSIM_LPIPS_Alex_v0.1',
    'secondary_protocol': 'RGB_uint8_crop4_PSNR_only', 'val_every': VAL_EVERY,
    'best_metric': 'min_mean_LPIPS', 'reference_commit': REFERENCE['commit'],
}
TOTAL = CONFIG['total_updates']
SOURCE_CHECKPOINT = None
SAVED_PAYLOAD = None
if RESUME_FROM is not None:
    SOURCE_CHECKPOINT = unpack_source(choose_source(RESUME_FROM, '/kaggle/input', 'resume'), 'resume')
    SAVED_PAYLOAD = torch.load(SOURCE_CHECKPOINT, map_location='cpu', weights_only=True)
    validate_resume_payload(SAVED_PAYLOAD)
else:
    SOURCE_CHECKPOINT = unpack_source(choose_source(G_PRETRAIN_FROM, '/kaggle/input', 'pretrain'), 'pretrain')
    if file_sha256(SOURCE_CHECKPOINT) != PRETRAIN_SHA:
        raise ValueError('Pretrain không khớp best995k đã chốt.')
    SAVED_PAYLOAD = torch.load(SOURCE_CHECKPOINT, map_location='cpu', weights_only=True)
    if SAVED_PAYLOAD.get('kind') != 'lesson24_G_inference' or SAVED_PAYLOAD.get('step') != 995000:
        raise ValueError('Cần best995k inference của Lesson24.')
VGG_SOURCE = resolve_vgg_source(VGG_WEIGHTS_FROM,SOURCE_CHECKPOINT,'/kaggle/input')
print('Nguồn đã chọn:', SOURCE_CHECKPOINT, '| chế độ:', 'resume GAN' if RESUME_FROM is not None else 'fresh GAN từ best995k')
print('VGG:', VGG_SOURCE if VGG_SOURCE is not None else 'tải ImageNet chính thức khi khởi tạo; cần Internet')


from collections import OrderedDict

CATALOG_SHA = '09c150946576608221c5f6fc970edbb576bec298e15abb3d8641cb05430aa12e'

def prepare_data():
    hr_override, lr_override = globals().get('HR_DIR_OVERRIDE'), globals().get('LR_DIR_OVERRIDE')
    if hr_override is not None or lr_override is not None:
        if hr_override is None or lr_override is None:
            raise ValueError('Đặt cả HR_DIR_OVERRIDE và LR_DIR_OVERRIDE.')
        return Path(hr_override), Path(lr_override)
    root = Path(DATA_ROOT_OVERRIDE) if DATA_ROOT_OVERRIDE is not None else Path('/kaggle/input')
    print('Tìm thư mục ảnh trong:', root, flush=True)
    hr_dirs, lr_dirs, archives = set(), set(), []
    for directory, _, names in os.walk(root):
        folder = Path(directory)
        parts = set(folder.parts)
        if '0001.png' in names and 'DIV2K_train_HR' in parts:
            hr_dirs.add(folder)
        if '0001x4.png' in names and parts & {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'}:
            lr_dirs.add(folder)
        archives.extend(folder/name for name in names if name.lower().endswith('.zip'))
    if len(hr_dirs) == len(lr_dirs) == 1:
        return next(iter(hr_dirs)), next(iter(lr_dirs))
    if hr_dirs or lr_dirs:
        raise ValueError(f'Chọn đúng một bộ HR/LR bằng DATA_ROOT_OVERRIDE. HR={hr_dirs}; LR={lr_dirs}')
                                                                           
    images = []
    for archive in sorted(archives):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                parts = info.filename.replace('\\', '/').split('/')
                name = parts[-1]
                if len(name) == 8 and name[:4].isdigit() and name.endswith('.png') and ('DIV2K_train_HR' in parts or archive.stem == 'DIV2K_train_HR'):
                    images.append((archive, info.filename, 'DIV2K_train_HR/'+name, info.file_size))
                elif len(name) == 10 and name[:4].isdigit() and name.endswith('x4.png') and (set(parts) & {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'} or archive.stem == 'DIV2K_train_LR_bicubic_X4'):
                    images.append((archive, info.filename, 'DIV2K_train_LR_bicubic/X4/'+name, info.file_size))
    if not images:
        raise FileNotFoundError('Gắn gói DIV2K Input đã cung cấp vào Notebook25.')
    if len({item[2] for item in images}) != len(images):
        raise ValueError('Chỉ gắn một gói ảnh DIV2K; đang có nhiều bản ảnh cùng tên trong Input.')
                                                                            
    candidates = [p for pattern in ('data_*', 'div2k_zip_*', 'images_*') for p in TEMP.glob(pattern)
                  if (p/'DIV2K_train_HR').is_dir() and (p/'DIV2K_train_LR_bicubic/X4').is_dir()]
    key = hashlib.sha256(json.dumps([[str(p),p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(archives)]).encode()).hexdigest()[:16]
    dest = max(candidates, key=lambda p: sum(1 for _ in p.rglob('*.png'))) if candidates else TEMP/('images_'+key)
    dest.mkdir(parents=True, exist_ok=True)
    opened, reused = {}, 0
    started = time.monotonic()
    try:
        for number, (archive, member, relative, size) in enumerate(images, 1):
            target = dest/relative
            if target.is_file() and target.stat().st_size == size:
                reused += 1
            else:
                require_time(180)
                target.parent.mkdir(parents=True, exist_ok=True)
                if archive not in opened:
                    opened[archive] = zipfile.ZipFile(archive)
                partial = target.with_name(target.name+'.part')
                with opened[archive].open(member) as source, partial.open('wb') as out:
                    shutil.copyfileobj(source, out, length=1024*1024)
                os.replace(partial, target)
            if number % 100 == 0 or number == len(images):
                print(f'Chuẩn bị ảnh {number}/{len(images)} | dùng lại {reused} | {time.monotonic()-started:.1f}s', flush=True)
    finally:
        for z in opened.values():
            z.close()
    return dest/'DIV2K_train_HR', dest/'DIV2K_train_LR_bicubic/X4'

class ImageCache:
    """Giải mã ảnh khi cần, giữ uint8 trong RAM có giới hạn; không đọc trước toàn dataset."""
    def __init__(self, megabytes):
        self.limit = int(megabytes*1024**2)
        self.bytes = 0
        self.items = OrderedDict()

    def get(self, path):
        key = str(path)
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        with Image.open(path) as image:
            array = np.array(image, dtype=np.uint8)
        if array.nbytes <= self.limit:
            while self.items and self.bytes + array.nbytes > self.limit:
                _, old = self.items.popitem(last=False)
                self.bytes -= old.nbytes
            self.items[key] = array
            self.bytes += array.nbytes
        return array

from collections import OrderedDict
import hashlib
import io
import os
from pathlib import Path
import shutil
import time
import uuid
from zipfile import BadZipFile

import numpy as np
from PIL import Image


READER_FIELDS = (
    "png_read_seconds", "png_decode_seconds", "cache_open_seconds",
    "cache_write_seconds", "crop_seconds", "png_decodes", "disk_cache_reads",
    "memory_hits", "cache_writes", "cache_write_skips", "cache_errors",
)


class TrainingImageStore:
    """Return read-only HWC uint8 arrays and per-read timing and work counts."""

    def __init__(self, cache_root, max_open=64, reserve_mb=1024, memory_mb=512):
        if max_open < 0 or reserve_mb < 0 or memory_mb < 0:
            raise ValueError("Image cache limits must be nonnegative.")
        self._root = Path(cache_root)
        self._max_open = max_open
        self._reserve_bytes = int(reserve_mb * 1024**2)
        self._memory_limit = int(memory_mb * 1024**2)
        self._memory_bytes = 0
        self._mapped = OrderedDict()
        self._memory = OrderedDict()

    def read(self, path):
        stats = dict.fromkeys(READER_FIELDS, 0.0)
        source = Path(os.path.abspath(path))
        for items in (self._mapped, self._memory):
            if source in items:
                items.move_to_end(source)
                stats["memory_hits"] = 1.0
                return items[source], stats

        key = hashlib.sha256(os.fsencode(source)).hexdigest()
        target = self._root / (key + ".npy")
        started = time.perf_counter()
        try:
            array = np.load(target, mmap_mode="r", allow_pickle=False)
            if not isinstance(array, np.memmap):
                array.close()  # np.load also recognizes .npz archives.
                raise ValueError("Expected a memory-mapped .npy image.")
            if (array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3
                    or array.size == 0):
                del array
                raise ValueError("Expected a nonempty HWC uint8 RGB image.")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, EOFError, TypeError, OverflowError, BadZipFile):
            stats["cache_errors"] += 1.0
        else:
            stats["disk_cache_reads"] = 1.0
            self._mapped[source] = array
            if len(self._mapped) > self._max_open:
                self._mapped.popitem(last=False)
            return array, stats
        finally:
            stats["cache_open_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        encoded = source.read_bytes()
        stats["png_read_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        with Image.open(io.BytesIO(encoded)) as image:
            if image.mode != "RGB":
                raise ValueError(f"Expected an RGB PNG at {source}, got mode {image.mode}.")
            array = np.asarray(image, dtype=np.uint8)
        array.setflags(write=False)
        stats["png_decode_seconds"] = time.perf_counter() - started
        stats["png_decodes"] = 1.0

        if not self._publish(target, array, stats) and array.nbytes <= self._memory_limit:
            while self._memory_bytes + array.nbytes > self._memory_limit:
                _, evicted = self._memory.popitem(last=False)
                self._memory_bytes -= evicted.nbytes
            self._memory[source] = array
            self._memory_bytes += array.nbytes
        return array, stats

    def _publish(self, target, array, stats):
        started = time.perf_counter()
        temporary = None
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self._root).free < self._reserve_bytes + array.nbytes:
                stats["cache_write_skips"] = 1.0
                return False

            candidate = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
            with candidate.open("xb") as stream:
                temporary = candidate
                np.save(stream, array, allow_pickle=False)
            os.replace(temporary, target)
            temporary = None
            stats["cache_writes"] = 1.0
            return True
        except OSError:
            stats["cache_errors"] += 1.0
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    stats["cache_errors"] += 1.0
            stats["cache_write_seconds"] = time.perf_counter() - started


class PairedSamples(Dataset):
    def __init__(self):
        self.images = TrainingImageStore(TRAIN_STORE_PATH, max_open=TRAIN_MEMMAP_OPEN,
            reserve_mb=CACHE_RESERVE_MB, memory_mb=TRAIN_FALLBACK_MB)

    def __len__(self):
        return TOTAL * CONFIG['batch_size']

    def __getitem__(self, sample_index):
        digest = hashlib.sha256(f"lesson24:{CONFIG['seed']}:{sample_index}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:16], 'little'))
        image_id = SPLIT['train_ids'][rng.randrange(len(SPLIT['train_ids']))]
        low, low_stats = self.images.read(LR_DIR/f'{image_id}x4.png')
        started = time.perf_counter()
        x, y = rng.randrange(low.shape[1]-31), rng.randrange(low.shape[0]-31)
        lr = np.array(low[y:y+32,x:x+32], dtype=np.float32)/255
        crop_seconds = time.perf_counter()-started
        high, high_stats = self.images.read(HR_DIR/f'{image_id}.png')
        started = time.perf_counter()
        hr = np.array(high[4*y:4*(y+32),4*x:4*(x+32)], dtype=np.float32)/255
        flips = [rng.random() < .5 for _ in range(3)]
        if flips[0]: lr,hr = lr[:,::-1],hr[:,::-1]
        if flips[1]: lr,hr = lr[::-1],hr[::-1]
        if flips[2]: lr,hr = lr.transpose(1,0,2),hr.transpose(1,0,2)
        stats = {key:low_stats[key]+high_stats[key] for key in READER_FIELDS}
        stats['crop_seconds'] += crop_seconds+time.perf_counter()-started
        return {'lr':torch.from_numpy(lr.transpose(2,0,1).copy()),
                'hr':torch.from_numpy(hr.transpose(2,0,1).copy()),
                'sample_index':sample_index, 'image_id':image_id,
                'input_profile':np.asarray([stats[key] for key in READER_FIELDS],dtype=np.float64)}


class UpdateBatches(Sampler):
    def __init__(self, completed, target):
        self.completed, self.target = completed, target
    def __iter__(self):
        for update_index in range(self.completed, self.target):
            yield list(range(update_index*16, (update_index+1)*16))
    def __len__(self):
        return self.target-self.completed

HR_DIR, LR_DIR = prepare_data()
TRAIN_STORE_PATH = TEMP/'decoded_uint8'/CATALOG_SHA[:16]
TRAIN_DATA = PairedSamples()
DATA_SOURCE = {'hr':str(HR_DIR), 'lr':str(LR_DIR), 'catalog_sha256':CATALOG_SHA,
 'identity_basis':'trusted supplied DIV2K package; no runtime content/header audit', 'training_storage':'lossless_uint8_npy_mmap_on_demand'}
print('Dữ liệu sẵn sàng; cache ảnh được tạo khi training cần dùng.', HR_DIR, LR_DIR, sep='\n',flush=True)

TRAINING_READER_SOURCE = '"""Read exact RGB pixels from Lesson 24\'s immutable DIV2K input.\n\nUse a separate cache root for a different source package at the same paths.\nOnly complete .npy files are shared between workers.\n"""\n\nfrom collections import OrderedDict\nimport hashlib\nimport io\nimport os\nfrom pathlib import Path\nimport shutil\nimport time\nimport uuid\nfrom zipfile import BadZipFile\n\nimport numpy as np\nfrom PIL import Image\n\n\nREADER_FIELDS = (\n    "png_read_seconds", "png_decode_seconds", "cache_open_seconds",\n    "cache_write_seconds", "crop_seconds", "png_decodes", "disk_cache_reads",\n    "memory_hits", "cache_writes", "cache_write_skips", "cache_errors",\n)\n\n\nclass TrainingImageStore:\n    """Return read-only HWC uint8 arrays and per-read timing and work counts."""\n\n    def __init__(self, cache_root, max_open=64, reserve_mb=1024, memory_mb=512):\n        if max_open < 0 or reserve_mb < 0 or memory_mb < 0:\n            raise ValueError("Image cache limits must be nonnegative.")\n        self._root = Path(cache_root)\n        self._max_open = max_open\n        self._reserve_bytes = int(reserve_mb * 1024**2)\n        self._memory_limit = int(memory_mb * 1024**2)\n        self._memory_bytes = 0\n        self._mapped = OrderedDict()\n        self._memory = OrderedDict()\n\n    def read(self, path):\n        stats = dict.fromkeys(READER_FIELDS, 0.0)\n        source = Path(os.path.abspath(path))\n        for items in (self._mapped, self._memory):\n            if source in items:\n                items.move_to_end(source)\n                stats["memory_hits"] = 1.0\n                return items[source], stats\n\n        key = hashlib.sha256(os.fsencode(source)).hexdigest()\n        target = self._root / (key + ".npy")\n        started = time.perf_counter()\n        try:\n            array = np.load(target, mmap_mode="r", allow_pickle=False)\n            if not isinstance(array, np.memmap):\n                array.close()  # np.load also recognizes .npz archives.\n                raise ValueError("Expected a memory-mapped .npy image.")\n            if (array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3\n                    or array.size == 0):\n                del array\n                raise ValueError("Expected a nonempty HWC uint8 RGB image.")\n        except FileNotFoundError:\n            pass\n        except (OSError, ValueError, EOFError, TypeError, OverflowError, BadZipFile):\n            stats["cache_errors"] += 1.0\n        else:\n            stats["disk_cache_reads"] = 1.0\n            self._mapped[source] = array\n            if len(self._mapped) > self._max_open:\n                self._mapped.popitem(last=False)\n            return array, stats\n        finally:\n            stats["cache_open_seconds"] = time.perf_counter() - started\n\n        started = time.perf_counter()\n        encoded = source.read_bytes()\n        stats["png_read_seconds"] = time.perf_counter() - started\n        started = time.perf_counter()\n        with Image.open(io.BytesIO(encoded)) as image:\n            if image.mode != "RGB":\n                raise ValueError(f"Expected an RGB PNG at {source}, got mode {image.mode}.")\n            array = np.asarray(image, dtype=np.uint8)\n        array.setflags(write=False)\n        stats["png_decode_seconds"] = time.perf_counter() - started\n        stats["png_decodes"] = 1.0\n\n        if not self._publish(target, array, stats) and array.nbytes <= self._memory_limit:\n            while self._memory_bytes + array.nbytes > self._memory_limit:\n                _, evicted = self._memory.popitem(last=False)\n                self._memory_bytes -= evicted.nbytes\n            self._memory[source] = array\n            self._memory_bytes += array.nbytes\n        return array, stats\n\n    def _publish(self, target, array, stats):\n        started = time.perf_counter()\n        temporary = None\n        try:\n            self._root.mkdir(parents=True, exist_ok=True)\n            if shutil.disk_usage(self._root).free < self._reserve_bytes + array.nbytes:\n                stats["cache_write_skips"] = 1.0\n                return False\n\n            candidate = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")\n            with candidate.open("xb") as stream:\n                temporary = candidate\n                np.save(stream, array, allow_pickle=False)\n            os.replace(temporary, target)\n            temporary = None\n            stats["cache_writes"] = 1.0\n            return True\n        except OSError:\n            stats["cache_errors"] += 1.0\n            return False\n        finally:\n            if temporary is not None:\n                try:\n                    temporary.unlink(missing_ok=True)\n                except OSError:\n                    stats["cache_errors"] += 1.0\n            stats["cache_write_seconds"] = time.perf_counter() - started\n\nimport random\nimport torch\nfrom torch.utils.data import Dataset, Sampler\nclass PairedSamples(Dataset):\n    def __init__(self):\n        self.images = TrainingImageStore(TRAIN_STORE_PATH, max_open=TRAIN_MEMMAP_OPEN,\n            reserve_mb=CACHE_RESERVE_MB, memory_mb=TRAIN_FALLBACK_MB)\n\n    def __len__(self):\n        return TOTAL * CONFIG[\'batch_size\']\n\n    def __getitem__(self, sample_index):\n        digest = hashlib.sha256(f"lesson24:{CONFIG[\'seed\']}:{sample_index}".encode()).digest()\n        rng = random.Random(int.from_bytes(digest[:16], \'little\'))\n        image_id = SPLIT[\'train_ids\'][rng.randrange(len(SPLIT[\'train_ids\']))]\n        low, low_stats = self.images.read(LR_DIR/f\'{image_id}x4.png\')\n        started = time.perf_counter()\n        x, y = rng.randrange(low.shape[1]-31), rng.randrange(low.shape[0]-31)\n        lr = np.array(low[y:y+32,x:x+32], dtype=np.float32)/255\n        crop_seconds = time.perf_counter()-started\n        high, high_stats = self.images.read(HR_DIR/f\'{image_id}.png\')\n        started = time.perf_counter()\n        hr = np.array(high[4*y:4*(y+32),4*x:4*(x+32)], dtype=np.float32)/255\n        flips = [rng.random() < .5 for _ in range(3)]\n        if flips[0]: lr,hr = lr[:,::-1],hr[:,::-1]\n        if flips[1]: lr,hr = lr[::-1],hr[::-1]\n        if flips[2]: lr,hr = lr.transpose(1,0,2),hr.transpose(1,0,2)\n        stats = {key:low_stats[key]+high_stats[key] for key in READER_FIELDS}\n        stats[\'crop_seconds\'] += crop_seconds+time.perf_counter()-started\n        return {\'lr\':torch.from_numpy(lr.transpose(2,0,1).copy()),\n                \'hr\':torch.from_numpy(hr.transpose(2,0,1).copy()),\n                \'sample_index\':sample_index, \'image_id\':image_id,\n                \'input_profile\':np.asarray([stats[key] for key in READER_FIELDS],dtype=np.float64)}\n\nclass UpdateBatches(Sampler):\n    def __init__(self, completed, target):\n        self.completed, self.target = completed, target\n    def __iter__(self):\n        for update_index in range(self.completed, self.target):\n            yield list(range(update_index*16, (update_index+1)*16))\n    def __len__(self):\n        return self.target-self.completed\n'


def default_init_weights(module_list, scale=1):
    """Initialize network weights.

    Args:
        module_list (list[nn.Module] | nn.Module): Modules to be initialized.
        scale (float): Scale initialized weights, especially for residual
            blocks.
    """
    if not isinstance(module_list, list):
        module_list = [module_list]
    for module in module_list:
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, _BatchNorm):
                init.constant_(m.weight, 1)
                init.constant_(m.bias.data, 0.0)

def make_layer(basic_block, num_basic_block, **kwarg):
    """Make layers by stacking the same blocks.

    Args:
        basic_block (nn.module): nn.module class for basic block.
        num_basic_block (int): number of blocks.

    Returns:
        nn.Sequential: Stacked blocks in nn.Sequential.
    """
    layers = []
    for _ in range(num_basic_block):
        layers.append(basic_block(**kwarg))
    return nn.Sequential(*layers)

class ResidualBlockNoBN(nn.Module):
    """Residual block without BN.

    It has a style of:
        ---Conv-ReLU-Conv-+-
         |________________|

    Args:
        num_feat (int): Channel number of intermediate features.
            Default: 64.
        res_scale (float): Residual scale. Default: 1.
        pytorch_init (bool): If set to True, use pytorch default init,
            otherwise, use default_init_weights. Default: False.
    """

    def __init__(self, num_feat=64, res_scale=1, pytorch_init=False):
        super(ResidualBlockNoBN, self).__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

        if not pytorch_init:
            default_init_weights([self.conv1, self.conv2], 0.1)

    def forward(self, x):
        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity + out * self.res_scale

class MSRResNet(nn.Module):
    """Modified SRResNet.

    A compacted version modified from SRResNet in
    "Photo-Realistic Single Image Super-Resolution Using a Generative
    Adversarial Network"
    It uses residual blocks without BN, similar to EDSR.
    Currently, it supports x2, x3 and x4 upsampling scale factor.

    Args:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_out_ch (int): Channel number of outputs. Default: 3.
        num_feat (int): Channel number of intermediate features.
            Default: 64.
        num_block (int): Block number in the body network. Default: 16.
        upscale (int): Upsampling factor. Support x2, x3 and x4.
            Default: 4.
    """

    def __init__(self,
                 num_in_ch=3,
                 num_out_ch=3,
                 num_feat=64,
                 num_block=16,
                 upscale=4):
        super(MSRResNet, self).__init__()
        self.upscale = upscale

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(
            ResidualBlockNoBN, num_block, num_feat=num_feat)

                    
        if self.upscale in [2, 3]:
            self.upconv1 = nn.Conv2d(num_feat,
                                     num_feat * self.upscale * self.upscale, 3,
                                     1, 1)
            self.pixel_shuffle = nn.PixelShuffle(self.upscale)
        elif self.upscale == 4:
            self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
            self.upconv2 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
            self.pixel_shuffle = nn.PixelShuffle(2)

        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

                             
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

                        
        default_init_weights(
            [self.conv_first, self.upconv1, self.conv_hr, self.conv_last], 0.1)
        if self.upscale == 4:
            default_init_weights(self.upconv2, 0.1)

    def forward(self, x):
        feat = self.lrelu(self.conv_first(x))
        out = self.body(feat)

        if self.upscale == 4:
            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
            out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        elif self.upscale in [2, 3]:
            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))

        out = self.conv_last(self.lrelu(self.conv_hr(out)))
        base = F.interpolate(
            x, scale_factor=self.upscale, mode='bilinear', align_corners=False)
        out += base
        return out

# BasicSR discriminator adapter, Apache-2.0, commit 8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a
class VGGStyleDiscriminator(nn.Module):
    """VGG style discriminator with input size 128 x 128 or 256 x 256.

    It is used to train SRGAN, ESRGAN, and VideoGAN.

    Args:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_feat (int): Channel number of base intermediate features.Default: 64.
    """

    def __init__(self, num_in_ch, num_feat, input_size=128):
        super(VGGStyleDiscriminator, self).__init__()
        self.input_size = input_size
        assert self.input_size == 128 or self.input_size == 256, (
            f'input size must be 128 or 256, but received {input_size}')

        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)

        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)

        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)

        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        if self.input_size == 256:
            self.conv5_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
            self.bn5_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
            self.conv5_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
            self.bn5_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)
        self.linear2 = nn.Linear(100, 1)

                             
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        assert x.size(2) == self.input_size, (f'Input size must be identical to input_size, but received {x.size()}.')

        feat = self.lrelu(self.conv0_0(x))
        feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))                           

        feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))
        feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))                           

        feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))
        feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))                           

        feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))
        feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))                            

        feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))
        feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))                            

        if self.input_size == 256:
            feat = self.lrelu(self.bn5_0(self.conv5_0(feat)))
            feat = self.lrelu(self.bn5_1(self.conv5_1(feat)))                             

                              
        feat = feat.view(feat.size(0), -1)
        feat = self.lrelu(self.linear1(feat))
        out = self.linear2(feat)
        return out

class PerceptualVGG19(nn.Module):
    def __init__(self):
        super().__init__()
        if VGG_SOURCE is not None:
            from torchvision.models.vgg import make_layers, cfgs
            self.features = make_layers(cfgs['E'])[:35]
            weights = torch.load(VGG_SOURCE,map_location='cpu',weights_only=True)
            self.features.load_state_dict(weights,strict=True)
            del weights
        else:
            from torchvision.models import vgg19, VGG19_Weights
            self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35]
        self.features.requires_grad_(False).eval()
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1,3,1,1))

    def forward(self, image):
        return self.features((image-self.mean)/self.std)

MODEL_SOURCE = 'def default_init_weights(module_list, scale=1):\n    """Initialize network weights.\n\n    Args:\n        module_list (list[nn.Module] | nn.Module): Modules to be initialized.\n        scale (float): Scale initialized weights, especially for residual\n            blocks.\n    """\n    if not isinstance(module_list, list):\n        module_list = [module_list]\n    for module in module_list:\n        for m in module.modules():\n            if isinstance(m, nn.Conv2d):\n                init.kaiming_normal_(m.weight, a=0, mode=\'fan_in\')\n                m.weight.data *= scale\n                if m.bias is not None:\n                    m.bias.data.zero_()\n            elif isinstance(m, nn.Linear):\n                init.kaiming_normal_(m.weight, a=0, mode=\'fan_in\')\n                m.weight.data *= scale\n                if m.bias is not None:\n                    m.bias.data.zero_()\n            elif isinstance(m, _BatchNorm):\n                init.constant_(m.weight, 1)\n                init.constant_(m.bias.data, 0.0)\n\ndef make_layer(basic_block, num_basic_block, **kwarg):\n    """Make layers by stacking the same blocks.\n\n    Args:\n        basic_block (nn.module): nn.module class for basic block.\n        num_basic_block (int): number of blocks.\n\n    Returns:\n        nn.Sequential: Stacked blocks in nn.Sequential.\n    """\n    layers = []\n    for _ in range(num_basic_block):\n        layers.append(basic_block(**kwarg))\n    return nn.Sequential(*layers)\n\nclass ResidualBlockNoBN(nn.Module):\n    """Residual block without BN.\n\n    It has a style of:\n        ---Conv-ReLU-Conv-+-\n         |________________|\n\n    Args:\n        num_feat (int): Channel number of intermediate features.\n            Default: 64.\n        res_scale (float): Residual scale. Default: 1.\n        pytorch_init (bool): If set to True, use pytorch default init,\n            otherwise, use default_init_weights. Default: False.\n    """\n\n    def __init__(self, num_feat=64, res_scale=1, pytorch_init=False):\n        super(ResidualBlockNoBN, self).__init__()\n        self.res_scale = res_scale\n        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)\n        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)\n        self.relu = nn.ReLU(inplace=True)\n\n        if not pytorch_init:\n            default_init_weights([self.conv1, self.conv2], 0.1)\n\n    def forward(self, x):\n        identity = x\n        out = self.conv2(self.relu(self.conv1(x)))\n        return identity + out * self.res_scale\n\nclass MSRResNet(nn.Module):\n    """Modified SRResNet.\n\n    A compacted version modified from SRResNet in\n    "Photo-Realistic Single Image Super-Resolution Using a Generative\n    Adversarial Network"\n    It uses residual blocks without BN, similar to EDSR.\n    Currently, it supports x2, x3 and x4 upsampling scale factor.\n\n    Args:\n        num_in_ch (int): Channel number of inputs. Default: 3.\n        num_out_ch (int): Channel number of outputs. Default: 3.\n        num_feat (int): Channel number of intermediate features.\n            Default: 64.\n        num_block (int): Block number in the body network. Default: 16.\n        upscale (int): Upsampling factor. Support x2, x3 and x4.\n            Default: 4.\n    """\n\n    def __init__(self,\n                 num_in_ch=3,\n                 num_out_ch=3,\n                 num_feat=64,\n                 num_block=16,\n                 upscale=4):\n        super(MSRResNet, self).__init__()\n        self.upscale = upscale\n\n        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)\n        self.body = make_layer(\n            ResidualBlockNoBN, num_block, num_feat=num_feat)\n\n                    \n        if self.upscale in [2, 3]:\n            self.upconv1 = nn.Conv2d(num_feat,\n                                     num_feat * self.upscale * self.upscale, 3,\n                                     1, 1)\n            self.pixel_shuffle = nn.PixelShuffle(self.upscale)\n        elif self.upscale == 4:\n            self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)\n            self.upconv2 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)\n            self.pixel_shuffle = nn.PixelShuffle(2)\n\n        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)\n        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)\n\n                             \n        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)\n\n                        \n        default_init_weights(\n            [self.conv_first, self.upconv1, self.conv_hr, self.conv_last], 0.1)\n        if self.upscale == 4:\n            default_init_weights(self.upconv2, 0.1)\n\n    def forward(self, x):\n        feat = self.lrelu(self.conv_first(x))\n        out = self.body(feat)\n\n        if self.upscale == 4:\n            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))\n            out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))\n        elif self.upscale in [2, 3]:\n            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))\n\n        out = self.conv_last(self.lrelu(self.conv_hr(out)))\n        base = F.interpolate(\n            x, scale_factor=self.upscale, mode=\'bilinear\', align_corners=False)\n        out += base\n        return out\n\n# BasicSR discriminator adapter, Apache-2.0, commit 8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a\nclass VGGStyleDiscriminator(nn.Module):\n    """VGG style discriminator with input size 128 x 128 or 256 x 256.\n\n    It is used to train SRGAN, ESRGAN, and VideoGAN.\n\n    Args:\n        num_in_ch (int): Channel number of inputs. Default: 3.\n        num_feat (int): Channel number of base intermediate features.Default: 64.\n    """\n\n    def __init__(self, num_in_ch, num_feat, input_size=128):\n        super(VGGStyleDiscriminator, self).__init__()\n        self.input_size = input_size\n        assert self.input_size == 128 or self.input_size == 256, (\n            f\'input size must be 128 or 256, but received {input_size}\')\n\n        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)\n        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)\n        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)\n\n        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)\n        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)\n        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)\n        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)\n\n        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)\n        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)\n        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)\n        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)\n\n        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)\n        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)\n        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)\n        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)\n\n        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)\n        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)\n        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)\n        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)\n\n        if self.input_size == 256:\n            self.conv5_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)\n            self.bn5_0 = nn.BatchNorm2d(num_feat * 8, affine=True)\n            self.conv5_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)\n            self.bn5_1 = nn.BatchNorm2d(num_feat * 8, affine=True)\n\n        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)\n        self.linear2 = nn.Linear(100, 1)\n\n                             \n        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)\n\n    def forward(self, x):\n        assert x.size(2) == self.input_size, (f\'Input size must be identical to input_size, but received {x.size()}.\')\n\n        feat = self.lrelu(self.conv0_0(x))\n        feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))                           \n\n        feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))\n        feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))                           \n\n        feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))\n        feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))                           \n\n        feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))\n        feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))                            \n\n        feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))\n        feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))                            \n\n        if self.input_size == 256:\n            feat = self.lrelu(self.bn5_0(self.conv5_0(feat)))\n            feat = self.lrelu(self.bn5_1(self.conv5_1(feat)))                             \n\n                              \n        feat = feat.view(feat.size(0), -1)\n        feat = self.lrelu(self.linear1(feat))\n        out = self.linear2(feat)\n        return out\n\nclass PerceptualVGG19(nn.Module):\n    def __init__(self):\n        super().__init__()\n        if VGG_SOURCE is not None:\n            from torchvision.models.vgg import make_layers, cfgs\n            self.features = make_layers(cfgs[\'E\'])[:35]\n            weights = torch.load(VGG_SOURCE,map_location=\'cpu\',weights_only=True)\n            self.features.load_state_dict(weights,strict=True)\n            del weights\n        else:\n            from torchvision.models import vgg19, VGG19_Weights\n            self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35]\n        self.features.requires_grad_(False).eval()\n        self.register_buffer(\'mean\', torch.tensor([.485, .456, .406]).view(1,3,1,1))\n        self.register_buffer(\'std\', torch.tensor([.229, .224, .225]).view(1,3,1,1))\n\n    def forward(self, image):\n        return self.features((image-self.mean)/self.std)\n'


def training_loader_options(num_workers, seed, prefetch_factor=2):
    """Keep DataLoader iterator seeds separate from the main Torch CPU RNG."""
    import torch

    if num_workers < 0:
        raise ValueError('num_workers phải không âm.')
    if prefetch_factor <= 0:
        raise ValueError('prefetch_factor phải dương.')
    options = dict(num_workers=num_workers, pin_memory=True, persistent_workers=False,
                   generator=torch.Generator(device='cpu').manual_seed(seed))
    if num_workers > 0:
        options['prefetch_factor'] = prefetch_factor
    return options

def session_counter_baseline(state):
    return {'step': state['step'], 'pending_validation': state['pending_validation'],
            'train_seconds': state['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.)}

def session_counter_snapshot(state, baseline, input_totals):
    return {'start_step': baseline['step'],
            'start_validation_pending': baseline['pending_validation'],
            'updates': state['step'] - baseline['step'],
            'training_seconds': state['train_seconds'] - baseline['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.) - baseline['data_wait_seconds'],
            'input_pipeline_worker_totals': dict(input_totals)}

def pack_rng():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}

def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1],dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'])
    if len(state['cuda']) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state['cuda'])
    else:
        torch.cuda.manual_seed_all(CONFIG['seed'])
        print('Số GPU đổi: CUDA RNG reseed; sampler không đổi, không hứa bitwise giữa môi trường.')

def cpu_state(network):
    return {k:v.detach().cpu().clone() for k,v in network.state_dict().items()}

def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp, path)


if globals().get('_LESSON25_INITIALIZED', False):
    raise RuntimeError('Không khởi tạo lại G/D trong kernel đang dùng. Xuất last rồi restart và resume.')
random.seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])
G = MSRResNet().to(DEVICE)
D = VGGStyleDiscriminator(num_in_ch=3, num_feat=64, input_size=128).to(DEVICE)
OPT_G = torch.optim.Adam(G.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']), eps=CONFIG['eps'], weight_decay=0)
OPT_D = torch.optim.Adam(D.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']), eps=CONFIG['eps'], weight_decay=0)
SCH_G = torch.optim.lr_scheduler.MultiStepLR(OPT_G, CONFIG['milestones'], gamma=CONFIG['gamma'])
SCH_D = torch.optim.lr_scheduler.MultiStepLR(OPT_D, CONFIG['milestones'], gamma=CONFIG['gamma'])
VGG = PerceptualVGG19().eval().requires_grad_(False).to(DEVICE)
BCE = nn.BCEWithLogitsLoss()
STATE = {'step': 0, 'pending_validation': True, 'history': [], 'best': None,
         'logical_run_id': uuid4().hex, 'resume_chain': [], 'train_seconds': 0.,
         'training_loss_sum': 0., 'training_loss_count': 0, 'data_wait_seconds': 0.,
         'baseline': None}
if RESUME_FROM is None:
    G.load_state_dict(SAVED_PAYLOAD['model'], strict=True)
else:
    if SAVED_PAYLOAD['catalog_sha256'] != CATALOG_SHA:
        raise ValueError('Catalog nguồn khác recipe hiện tại.')
    STATE = SAVED_PAYLOAD['state']
    if SAVED_PAYLOAD['next_sample_index'] != STATE['step'] * CONFIG['batch_size']:
        raise ValueError('Sampler cursor không khớp update đã commit.')
    G.load_state_dict(SAVED_PAYLOAD['model'], strict=True)
    D.load_state_dict(SAVED_PAYLOAD['discriminator'], strict=True)
    OPT_G.load_state_dict(SAVED_PAYLOAD['optimizer_g'])
    OPT_D.load_state_dict(SAVED_PAYLOAD['optimizer_d'])
    SCH_G.load_state_dict(SAVED_PAYLOAD['scheduler_g'])
    SCH_D.load_state_dict(SAVED_PAYLOAD['scheduler_d'])
    restore_rng(SAVED_PAYLOAD['rng'])
    STATE['resume_chain'].append({'source':str(SOURCE_CHECKPOINT), 'sha256':file_sha256(SOURCE_CHECKPOINT), 'step':STATE['step']})
del SAVED_PAYLOAD
assert 0 <= STATE['step'] <= TOTAL
assert SCH_G.last_epoch == SCH_D.last_epoch == STATE['step']
RUN = ROOT/'outputs/lesson25_msrgan'/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
RUN.mkdir(parents=True, exist_ok=False)
if RESUME_FROM is not None:
    for name in ['metrics', 'previews', 'audits', 'milestones']:
        previous = SOURCE_CHECKPOINT.parent/name
        if previous.is_dir():
            shutil.copytree(previous, RUN/name)
else:
    cached = SOURCE_CHECKPOINT.parent/'bicubic.json'
    if cached.is_file() and file_sha256(cached) == BICUBIC_SHA:
        record = json.loads(cached.read_text(encoding='utf-8'))
        if (record.get('manifest_sha256') == MANIFEST_SHA and record.get('catalog_sha256') == CATALOG_SHA
                and record.get('config_protocol') == CONFIG['primary_protocol']
                and [row['image_id'] for row in record.get('rows', [])] == SPLIT['val_ids']):
            json_write(RUN/'audits/bicubic.json', record)
    baseline_path = SOURCE_CHECKPOINT.parent/'baseline_metrics.json'
    if baseline_path.is_file() and file_sha256(baseline_path) == BASELINE_METRICS_SHA:
        baseline_reference = json.loads(baseline_path.read_text(encoding='utf-8'))
        json_write(RUN/'audits/pretrain_baseline.json',baseline_reference)
RUNTIME = {'torch':str(torch.__version__), 'torchvision':metadata.version('torchvision'),
    'gpu':torch.cuda.get_device_name(0), 'device_count':torch.cuda.device_count(),
    'session_started_utc':datetime.now(timezone.utc).isoformat(),
    'precision':CONFIG['precision'], 'cudnn_benchmark':False, 'cudnn_deterministic':True,
    'reader':'lossless_uint8_npy_mmap_on_demand', 'num_workers':NUM_WORKERS, 'prefetch_factor':2,
    'packages':{name:metadata.version(name) for name in ['numpy','Pillow','scikit-image','lpips']},
    'vgg_source':None if VGG_SOURCE is None else str(VGG_SOURCE),
    'vgg_weights_id':'torchvision_VGG19_IMAGENET1K_V1_dcbb9e9d',
    'vgg_feature_sha256':None if VGG_SOURCE is None else VGG_FEATURE_SHA,
    'pretrain_sha256':PRETRAIN_SHA,
    'pretrain_step':995000}
SESSION_COUNTER_START = session_counter_baseline(STATE)
SESSION_INPUT_TOTALS = {key:0. for key in READER_FIELDS}
TRAINING_DIRTY = False
BEST_FILE_STEP = None
_LESSON25_INITIALIZED = True
torch.cuda.reset_peak_memory_stats(DEVICE)

def checkpoint_payload(state=None):
    current = STATE if state is None else state
    return {'kind':CONFIG['kind'], 'config':CONFIG, 'catalog_sha256':CATALOG_SHA,
        'reference':REFERENCE, 'model':cpu_state(G), 'discriminator':cpu_state(D),
        'optimizer_g':OPT_G.state_dict(), 'optimizer_d':OPT_D.state_dict(),
        'scheduler_g':SCH_G.state_dict(), 'scheduler_d':SCH_D.state_dict(),
        'rng':pack_rng(), 'state':current, 'runtime':RUNTIME,
        'next_sample_index':current['step']*CONFIG['batch_size'],
        'session_wall_seconds':time.monotonic()-SESSION_START,
        'session_counters':session_counter_snapshot(current,SESSION_COUNTER_START,SESSION_INPUT_TOTALS)}

def save_last(state=None):
    if TRAINING_DIRTY:
        raise RuntimeError('RAM có update G/D dở. Chỉ dùng last đã commit trên đĩa.')
    current = STATE if state is None else state
    assert SCH_G.last_epoch == SCH_D.last_epoch == current['step']
    RUNTIME['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(DEVICE)
    RUNTIME['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(DEVICE)
    atomic_torch_save(checkpoint_payload(current), RUN/'last.pt')

def sync_metadata(state=None):
    global BEST_FILE_STEP
    current = STATE if state is None else state
    json_write(RUN/'history.json', current['history'])
    json_write(RUN/'status.json', {key:current[key] for key in ['step','pending_validation','logical_run_id']})
    best = current['best']
    if best is not None and (BEST_FILE_STEP != best['step'] or not (RUN/'best.pt').is_file()):
        atomic_torch_save({'kind':'lesson25_G_inference','config':CONFIG,**best}, RUN/'best.pt')
        BEST_FILE_STEP = best['step']

json_write(RUN/'config.json', CONFIG)
json_write(RUN/'reference.json', REFERENCE)
json_write(RUN/'split.json', SPLIT)
json_write(RUN/'data_source.json', DATA_SOURCE)
(RUN/'LICENSE.BasicSR.txt').write_text(BASICSR_LICENSE, encoding='utf-8')
(RUN/'source_training_reader.py').write_text(TRAINING_READER_SOURCE, encoding='utf-8')
(RUN/'source_models.py').write_text(MODEL_SOURCE, encoding='utf-8')
(RUN/'source_execution.py').write_text(EXECUTION_SOURCE, encoding='utf-8')
for filename, source in SOURCE_SNAPSHOTS.items():
    (RUN/filename).write_text(source,encoding='utf-8')
RUNTIME['reader_source_sha256'] = hashlib.sha256(TRAINING_READER_SOURCE.encode()).hexdigest()
RUNTIME['model_source_sha256'] = hashlib.sha256(MODEL_SOURCE.encode()).hexdigest()
RUNTIME['execution_source_sha256'] = hashlib.sha256(EXECUTION_SOURCE.encode()).hexdigest()
RUNTIME['source_snapshot_sha256'] = {name:hashlib.sha256(source.encode()).hexdigest()
                                    for name,source in SOURCE_SNAPSHOTS.items()}
RUNTIME['source_snapshot_scope'] = 'Complete semantic cell bodies. Only source-carrying string assignments omitted from state cell.'
json_write(RUN/'runtime.json', RUNTIME)
save_last()
sync_metadata()
print('Logical run:', STATE['logical_run_id'], '| GAN update:', STATE['step'], '| pending:', STATE['pending_validation'])
print('Output phiên:', RUN)


CURRENT_CORE = TILE_CORE
ASSEMBLE_ON_GPU = True
LPIPS_FALLBACKS = 0
VAL_IMAGES = ImageCache(VAL_CACHE_MB)
LP_GPU = None                                       
LP_CPU = None                                    
if 'CPU_METRIC_POOL' in globals():
    CPU_METRIC_POOL.shutdown(wait=True)
CPU_METRIC_POOL = ThreadPoolExecutor(max_workers=1)

@torch.inference_mode()
def tiled(network,lr,core=None,assemble_on_gpu=None):
    core = CURRENT_CORE if core is None else core
    assemble_on_gpu = ASSEMBLE_ON_GPU if assemble_on_gpu is None else assemble_on_gpu
    H,W = lr.shape[-2:]
    source = lr.to(DEVICE)
    result = torch.empty((1,3,H*4,W*4),dtype=torch.float32,
                         device=DEVICE if assemble_on_gpu else 'cpu')
    for y in range(0,H,core):
        for x in range(0,W,core):
            ye,xe = min(y+core,H),min(x+core,W)
            y0,x0 = max(0,y-48),max(0,x-48)
            y1,x1 = min(H,ye+48),min(W,xe+48)
            patch = network(source[:,:,y0:y1,x0:x1])
            crop = patch[:,:,4*(y-y0):4*(ye-y0),4*(x-x0):4*(xe-x0)]
            result[:,:,y*4:ye*4,x*4:xe*4].copy_(crop if assemble_on_gpu else crop.cpu())
    return result                                                      

def tiled_with_fallback(network,lr):
    global CURRENT_CORE, ASSEMBLE_ON_GPU
    try:
        return tiled(network,lr)
    except torch.cuda.OutOfMemoryError:
        if CURRENT_CORE==64 and not ASSEMBLE_ON_GPU:
            raise
    torch.cuda.empty_cache()
    CURRENT_CORE, ASSEMBLE_ON_GPU = 64, False
    print('Inference thiếu VRAM: core64 và ghépCPU; giữ nguyên batch training.', flush=True)
    return tiled(network,lr)

def bchw(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).unsqueeze(0).float()

def read_pair(image_id):
    lr = VAL_IMAGES.get(LR_DIR/f'{image_id}x4.png').astype(np.float32)/255
    hr = VAL_IMAGES.get(HR_DIR/f'{image_id}.png').astype(np.float32)/255
    return lr,hr

def bicubic_for(image_id,hr):
    image = Image.fromarray(VAL_IMAGES.get(LR_DIR/f'{image_id}x4.png'))
    return np.asarray(image.resize((hr.shape[1],hr.shape[0]),Image.Resampling.BICUBIC),dtype=np.float32)/255

@torch.inference_mode()
def lp_distance_on(network,hr,sr,sr_tensor=None):
    device = next(network.parameters()).device
    prediction = (sr_tensor if sr_tensor is not None and sr_tensor.device==device
                  else bchw(sr).to(device))
    return float(network(bchw(hr).to(device)*2-1,prediction*2-1).item())

def lp_distance(hr,sr,sr_tensor=None):
    global LPIPS_FALLBACKS, LP_CPU, LP_GPU
    try:
        if LP_GPU is None:
            LP_GPU = lpips.LPIPS(net='alex',version='0.1').eval().requires_grad_(False).to(DEVICE)
        return lp_distance_on(LP_GPU,hr,sr,sr_tensor)
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    LPIPS_FALLBACKS += 1
    if LP_CPU is None:
        LP_CPU = lpips.LPIPS(net='alex',version='0.1').eval().requires_grad_(False)
    return lp_distance_on(LP_CPU,hr,sr,sr_tensor)

def psnr(hr,sr,data_range=1.):
    mse = float(np.mean((hr.astype(np.float64)-sr.astype(np.float64))**2))
    return float('inf') if mse==0 else float(10*math.log10(data_range**2/mse))

def cpu_image_metrics(hr,sr):
    _,mapping = structural_similarity(hr,sr,data_range=1.,channel_axis=-1,gaussian_weights=True,
        sigma=1.5,win_size=11,use_sample_covariance=False,K1=.01,K2=.03,full=True)
    h8,s8 = np.rint(hr*255).astype(np.uint8),np.rint(sr*255).astype(np.uint8)
    return {'PSNR_dB':psnr(hr,sr),'SSIM':float(np.mean(mapping,dtype=np.float64)),
            'PSNR_RGB_u8_crop4_dB':psnr(h8[4:-4,4:-4],s8[4:-4,4:-4],255.)}

def image_metrics(hr,sr):
    future = CPU_METRIC_POOL.submit(cpu_image_metrics,hr,sr)
    lp = lp_distance(hr,sr)
    cpu = future.result()
    return {'PSNR_dB':cpu['PSNR_dB'],'SSIM':cpu['SSIM'],'LPIPS':lp,
            'PSNR_RGB_u8_crop4_dB':cpu['PSNR_RGB_u8_crop4_dB']}

print('Inference và metric đã sẵn sàng; không chạy bài kiểm tra trước training.', flush=True)


def save_preview(image_id,hr,sr,bic,folder):
    if image_id in PREVIEW_CROPS_HR: x,y,w,h=PREVIEW_CROPS_HR[image_id]
    else:
        h=w=192;x=(hr.shape[1]-w)//2;y=(hr.shape[0]-h)//2
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for ax,(label,img) in zip(axes,[('Bicubic',bic),('MSRGAN',sr),('HR',hr)]):
        ax.imshow(img[y:y+h,x:x+w],interpolation='nearest');ax.set_title(label);ax.axis('off')
    fig.suptitle(image_id);fig.tight_layout()
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f'{image_id}.png',dpi=120);plt.close(fig)

def finish_validation_row(item):
    image_id, lp, extra, future = item
    cpu = future.result()
    row = {'image_id':image_id,'PSNR_dB':cpu['PSNR_dB'],'SSIM':cpu['SSIM'],'LPIPS':lp,
           'PSNR_RGB_u8_crop4_dB':cpu['PSNR_RGB_u8_crop4_dB'],**extra}
    if not all(math.isfinite(row[k]) for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB']):
        raise RuntimeError(f'Metric không hữu hạn tại {image_id}; chưa commit validation.')
    return row

def evaluate_validation():
    if not STATE['pending_validation']:
        return
    require_time(900)
    step=STATE['step']
    folder=RUN/'metrics'/f'update_{step:07d}_{uuid4().hex[:8]}'
    folder.mkdir(parents=True,exist_ok=False)
    rows=[];bic_rows=[]
    cached_bic=RUN/'audits/bicubic.json'
    need_bic=not cached_bic.is_file()
    if not need_bic:
        cache=json.loads(cached_bic.read_text())
        assert cache['manifest_sha256']==MANIFEST_SHA and cache['catalog_sha256']==CATALOG_SHA
        assert cache['config_protocol']==CONFIG['primary_protocol']
    started=time.perf_counter();was_training=G.training
    pending=None
    print('Validation update',step,'| Bicubic:', 'tính lần đầu' if need_bic else 'dùng kết quả đã lưu',flush=True)
    try:
        G.eval()
        VGG.to('cpu')
        OPT_G.zero_grad(set_to_none=True)
        OPT_D.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        for image_id in SPLIT['val_ids']:
            require_time(120)
            lr,hr=read_pair(image_id)
            raw=tiled_with_fallback(G,bchw(lr))
            with torch.inference_mode():
                sr_tensor=raw.clamp_(0,1)
                sr=sr_tensor[0].permute(1,2,0).cpu().numpy()
            lp=lp_distance(hr,sr,sr_tensor)
            del raw,sr_tensor
            future=CPU_METRIC_POOL.submit(cpu_image_metrics,hr,sr)
            extra={'tile_core':CURRENT_CORE}
            bic=None
            if need_bic or image_id in PREVIEW_IDS:
                bic=bicubic_for(image_id,hr)
            if need_bic:
                bic_rows.append({'image_id':image_id,**image_metrics(hr,bic)})
            if image_id in PREVIEW_IDS:
                save_preview(image_id,hr,sr,bic,RUN/'previews'/folder.name)
                                                                                             
            if pending is not None:
                rows.append(finish_validation_row(pending))
                print(f"{len(rows):02d}/50 {rows[-1]['image_id']}: PSNR={rows[-1]['PSNR_dB']:.4f} LPIPS={rows[-1]['LPIPS']:.5f}",flush=True)
            pending=(image_id,lp,extra,future)
        if pending is not None:
            rows.append(finish_validation_row(pending))
            print(f"{len(rows):02d}/50 {rows[-1]['image_id']}: PSNR={rows[-1]['PSNR_dB']:.4f} LPIPS={rows[-1]['LPIPS']:.5f}",flush=True)
        assert [r['image_id'] for r in rows]==SPLIT['val_ids']
        with (folder/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        means={k:float(np.mean([r[k] for r in rows],dtype=np.float64))
               for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB']}
        baseline = dict(means) if step == 0 else STATE['baseline']
        record={'step':step,**means,'baseline_metrics':baseline,'validation_seconds':time.perf_counter()-started,
                'metrics_dir':folder.relative_to(RUN).as_posix(),'LPIPS_fallbacks_total':LPIPS_FALLBACKS,
                'training_seconds_total':STATE['train_seconds'],
                'mean_train_G_total_since_validation':None if not STATE['training_loss_count'] else
                     STATE['training_loss_sum']/STATE['training_loss_count'],
                'next_lr_g':OPT_G.param_groups[0]['lr'], 'next_lr_d':OPT_D.param_groups[0]['lr']}
        if need_bic:
            json_write(cached_bic,{'config_protocol':CONFIG['primary_protocol'],'manifest_sha256':MANIFEST_SHA,
                'catalog_sha256':CATALOG_SHA,'rows':bic_rows,
                'mean':{k:float(np.mean([r[k] for r in bic_rows])) for k in means}})
        best=STATE['best']
        if best is None or means['LPIPS']<best['metrics']['LPIPS']:
            best={'step':step,'metrics':means,'model':cpu_state(G)}
        proposed={**STATE,'baseline':baseline,'history':STATE['history']+[record],'best':best,'pending_validation':False,
                  'training_loss_sum':0.,'training_loss_count':0}
        save_last(proposed)
        STATE.update(proposed)
        sync_metadata()
        print('Validation đã lưu:',record,'| best tại',STATE['best']['step'],flush=True)
        return record
    finally:
        G.train(was_training)
        VGG.to(DEVICE).eval()

if STATE['pending_validation']:
    evaluate_validation()
else:
    print('Nối phiên tại update',STATE['step'],'; không chạy lại validation đã hoàn tất.')


def train_until_session_end():
    global TRAINING_DIRTY
    if TRAINING_DIRTY:
        raise RuntimeError('Nạp last đã commit trong kernel mới, không nối RAM có G/D update dở.')
    try:
        if STATE['pending_validation']:
            evaluate_validation()
        if STATE['step'] == TOTAL:
            print('Đã hoàn tất400k GAN update và validation cuối.')
            return
        require_time(180)
        loader = DataLoader(TRAIN_DATA, batch_sampler=UpdateBatches(STATE['step'],TOTAL),
                            **training_loader_options(NUM_WORKERS,CONFIG['seed']))
        G.train()
        D.train()
        VGG.eval()
        waited_from = time.perf_counter()
        window_wait = 0.
        window_updates = 0
        window_profile = dict.fromkeys(READER_FIELDS, 0.)
        first = True
        for batch in loader:
            waited = time.perf_counter()-waited_from
            require_time(180)
            started = time.perf_counter()
            TRAINING_DIRTY = True
            lr = batch['lr'].to(DEVICE, non_blocking=True)
            hr = batch['hr'].to(DEVICE, non_blocking=True)
            OPT_G.zero_grad(set_to_none=True)
            OPT_D.zero_grad(set_to_none=True)
            D.requires_grad_(False)
            sr = G(lr)
            pixel_loss = F.l1_loss(sr,hr,reduction='mean')
            with torch.no_grad():
                features_hr = VGG(hr)
            features_sr = VGG(sr)
            perceptual_loss = F.l1_loss(features_sr,features_hr,reduction='mean')
            fake_logits_g = D(sr)
            gan_loss = BCE(fake_logits_g,torch.ones_like(fake_logits_g))
            total_g = .01*pixel_loss + perceptual_loss + .005*gan_loss
            total_g.backward()
            OPT_G.step()
            fake_detached = sr.detach()
            loss_values = [pixel_loss.detach(),perceptual_loss.detach(),gan_loss.detach(),total_g.detach()]
            del sr,features_hr,features_sr,pixel_loss,perceptual_loss,gan_loss,total_g,fake_logits_g
            OPT_G.zero_grad(set_to_none=True)
            D.requires_grad_(True)
            real_logits = D(hr)
            real_loss = BCE(real_logits,torch.ones_like(real_logits))
            real_loss.backward()
            fake_logits = D(fake_detached)
            fake_loss = BCE(fake_logits,torch.zeros_like(fake_logits))
            fake_loss.backward()
            OPT_D.step()
            SCH_G.step()
            SCH_D.step()
            profile = batch['input_profile'].sum(dim=0).tolist()
            loss_values += [real_loss.detach(),fake_loss.detach()]
            values = torch.stack(loss_values).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError('Loss không hữu hạn. Giữ last đã commit, restart kernel rồi resume.')
            STATE['step'] += 1
            STATE['training_loss_sum'] += values[3]
            STATE['training_loss_count'] += 1
            STATE['train_seconds'] += time.perf_counter()-started
            STATE['data_wait_seconds'] += waited
            for name,value in zip(READER_FIELDS,profile):
                SESSION_INPUT_TOTALS[name] += value
                window_profile[name] += value
            TRAINING_DIRTY = False
            OPT_D.zero_grad(set_to_none=True)
            del lr,hr,fake_detached,real_logits,fake_logits,real_loss,fake_loss,loss_values
            window_wait += waited
            window_updates += 1
            step = STATE['step']
            if first or step % 100 == 0:
                hits = window_profile['disk_cache_reads']+window_profile['memory_hits']
                reads = hits+window_profile['png_decodes']
                print(f"update {step:,}/{TOTAL:,} | pixel {values[0]:.5f} VGG {values[1]:.5f} GAN {values[2]:.5f} "
                      f"Dreal {values[4]:.5f} Dfake {values[5]:.5f} | LR G/D {OPT_G.param_groups[0]['lr']:.7g}/{OPT_D.param_groups[0]['lr']:.7g} "
                      f"| chờ batch TB {window_wait/window_updates:.3f}s | cache {100*hits/reads if reads else 0:.1f}% "
                      f"| PNG {int(window_profile['png_decodes'])} | lỗi cache {int(window_profile['cache_errors'])}",flush=True)
                first = False
                window_wait = 0.
                window_updates = 0
                window_profile = dict.fromkeys(READER_FIELDS,0.)
            if step % VAL_EVERY == 0 or step == TOTAL:
                STATE['pending_validation'] = True
                save_last()
                evaluate_validation()
                if step in CONFIG['milestones'] or step == TOTAL:
                    atomic_torch_save({'kind':'lesson25_G_inference','config':CONFIG,'step':step,'model':cpu_state(G)},
                                      RUN/'milestones'/f'G_{step:07d}.pt')
            elif step % SAVE_EVERY == 0:
                save_last()
            waited_from = time.perf_counter()
    except SessionBudgetReached as error:
        if not TRAINING_DIRTY:
            save_last()
            sync_metadata()
        print(error, '| Xuất gói last đã commit ở cell cuối.')
    except BaseException:
        TRAINING_DIRTY = True
        print('Đã ngắt. Xuất checkpoint trên đĩa, rồi restart kernel và resume. Không lưu RAM dở.')
        raise
    else:
        save_last()
        sync_metadata()

RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Đặt RUN_LONG_TRAINING=True rồi chạy cell này để train hoặc nối phiên.')


def export_committed_bundle():
    checkpoint = RUN/'last.pt'
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['kind'] != CONFIG['kind'] or saved['config'] != CONFIG:
        raise ValueError('last.pt trên đĩa khác recipe.')
    committed = saved['state']
    assert saved['scheduler_g']['last_epoch'] == saved['scheduler_d']['last_epoch'] == committed['step']
    assert saved['next_sample_index'] == committed['step']*CONFIG['batch_size']
    sync_metadata(committed)
    json_write(RUN/'runtime.json', saved['runtime'])
    json_write(RUN/'bundle_manifest.json', {'kind':CONFIG['kind'], 'last_sha256':file_sha256(checkpoint),
        'logical_run_id':committed['logical_run_id'], 'step':committed['step'],
        'pending_validation':committed['pending_validation'], 'next_sample_index':saved['next_sample_index']})
    exports = ROOT/'exports'
    exports.mkdir(parents=True, exist_ok=True)
    destination = exports/f"lesson25_{committed['logical_run_id'][:8]}_u{committed['step']:07d}_{uuid4().hex[:8]}.zip"
    del saved
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(RUN.rglob('*')):
            if path.is_file() and not path.name.endswith(('.tmp','.part')):
                archive.write(path,path.relative_to(RUN).as_posix())
    print('Gói Output:',destination,'| update:',committed['step'],'| pending:',committed['pending_validation'])
    print('Tải ZIP từ Output. Không dùng best.pt inference để resume.')
    from IPython.display import FileLink,display
    display(FileLink(str(destination)))
    return destination

BUNDLE_PATH = export_committed_bundle()

