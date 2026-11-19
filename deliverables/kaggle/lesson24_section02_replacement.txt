from collections import OrderedDict

# Danh tính gói DIV2K đã kiểm tra trước khi bàn giao; không quét lại nội dung ảnh trên Kaggle.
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
    # Chỉ chép PNG cần thiết. File .part không được coi là ảnh đã hoàn tất.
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
        raise FileNotFoundError('Gắn gói DIV2K Input đã cung cấp vào Notebook24.')
    if len({item[2] for item in images}) != len(images):
        raise ValueError('Chỉ gắn một gói ảnh DIV2K; đang có nhiều bản ảnh cùng tên trong Input.')
    # Dùng lại thư mục của các bản Notebook24 trước, không đọc CRC từng ảnh.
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

class PairedSamples(Dataset):
    def __init__(self):
        self.images = ImageCache(TRAIN_CACHE_MB)

    def __len__(self):
        return TOTAL * CONFIG['batch_size']

    def __getitem__(self, sample_index):
        digest = hashlib.sha256(f"lesson24:{CONFIG['seed']}:{sample_index}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:16], 'little'))
        image_id = SPLIT['train_ids'][rng.randrange(len(SPLIT['train_ids']))]
        low = self.images.get(LR_DIR/f'{image_id}x4.png')
        x, y = rng.randrange(low.shape[1]-31), rng.randrange(low.shape[0]-31)
        lr = np.array(low[y:y+32,x:x+32], dtype=np.float32)/255
        high = self.images.get(HR_DIR/f'{image_id}.png')
        hr = np.array(high[4*y:4*(y+32),4*x:4*(x+32)], dtype=np.float32)/255
        flips = [rng.random() < .5 for _ in range(3)]
        if flips[0]: lr,hr = lr[:,::-1],hr[:,::-1]
        if flips[1]: lr,hr = lr[::-1],hr[::-1]
        if flips[2]: lr,hr = lr.transpose(1,0,2),hr.transpose(1,0,2)
        return {'lr':torch.from_numpy(lr.transpose(2,0,1).copy()),
                'hr':torch.from_numpy(hr.transpose(2,0,1).copy()),
                'sample_index':sample_index, 'image_id':image_id}

class UpdateBatches(Sampler):
    def __init__(self, completed, target):
        self.completed, self.target = completed, target
    def __iter__(self):
        for update_index in range(self.completed, self.target):
            yield list(range(update_index*16, (update_index+1)*16))
    def __len__(self):
        return self.target-self.completed

HR_DIR, LR_DIR = prepare_data()
TRAIN_DATA = PairedSamples()
DATA_SOURCE = {'hr':str(HR_DIR), 'lr':str(LR_DIR), 'catalog_sha256':CATALOG_SHA,
               'identity_basis':'trusted supplied DIV2K package; no runtime content/header audit'}
print('Dữ liệu sẵn sàng:', HR_DIR, LR_DIR, '| 750 train / 50 validation', sep='\n', flush=True)
