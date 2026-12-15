CURRENT_CORE = TILE_CORE
ASSEMBLE_ON_GPU = True
LPIPS_FALLBACKS = 0
VAL_IMAGES = ImageCache(VAL_CACHE_MB)
LP_GPU = None  # chỉ nạp khi thực sự chấm validation
LP_CPU = None  # chỉ tạo khi thực sự cần fallback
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
    return result  # một lần chuyển ảnh SR hoàn chỉnh khi ghép trên GPU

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
