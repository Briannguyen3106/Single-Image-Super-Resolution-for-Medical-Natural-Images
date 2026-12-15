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
