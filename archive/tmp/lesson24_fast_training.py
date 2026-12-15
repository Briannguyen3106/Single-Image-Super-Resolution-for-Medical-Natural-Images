def train_until_session_end():
    global TRAINING_DIRTY
    if TRAINING_DIRTY:
        raise RuntimeError('RAM có update dở; nạp last.pt đã lưu trước khi tiếp tục.')
    if STATE['pending_validation']:
        evaluate_validation()
    if STATE['step']==TOTAL:
        print('Đã đủ1Mupdate.');return
    loader=DataLoader(TRAIN_DATA,batch_sampler=UpdateBatches(STATE['step'],TOTAL),
        num_workers=NUM_WORKERS,pin_memory=True,persistent_workers=False)
    G.train()
    waiting_started=time.perf_counter()
    try:
        for batch in loader:
            wait=time.perf_counter()-waiting_started
            require_time(180)
            started=time.perf_counter()
            TRAINING_DIRTY=True
            lr=batch['lr'].to(DEVICE,non_blocking=True)
            hr=batch['hr'].to(DEVICE,non_blocking=True)
            OPT.zero_grad(set_to_none=True)
            sr=G(lr)
            loss=F.l1_loss(sr,hr,reduction='mean')
            loss.backward()
            OPT.step();SCHEDULER.step()
            value=float(loss.detach())  # một lần đồng bộ GPU, dùng cho log/thống kê
            if not math.isfinite(value):
                raise RuntimeError('Loss không hữu hạn; nạp lại last.pt đã lưu.')
            STATE['step']+=1
            STATE['training_loss_sum']+=value
            STATE['training_loss_count']+=1
            STATE['train_seconds']+=time.perf_counter()-started
            STATE['data_wait_seconds']=STATE.get('data_wait_seconds',0.)+wait
            TRAINING_DIRTY=False
            step=STATE['step']
            del lr,hr,sr,loss
            if step%100==0:
                print(f"update {step:,}/{TOTAL:,} | L1={value:.6f} | LR={OPT.param_groups[0]['lr']:.8g} | chờ dữ liệu {wait:.2f}s",flush=True)
            if step%VAL_EVERY==0 or step==TOTAL:
                STATE['pending_validation']=True
                save_last()
                evaluate_validation()
                if step%250000==0:
                    atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,'step':step,'model':cpu_state(G)},
                                      RUN/f'G_cycle_{step:07d}.pt')
            elif step%SAVE_EVERY==0:
                save_last()
            waiting_started=time.perf_counter()
    except SessionBudgetReached as error:
        assert not TRAINING_DIRTY
        save_last();sync_metadata()
        print(error,'| đã lưu update',STATE['step'],'| pending',STATE['pending_validation'])
    except BaseException:
        TRAINING_DIRTY=True
        print('Đã ngắt; tiếp tục từ last.pt đã lưu, không ghi trạng thái RAM dở đè checkpoint.')
        raise
    else:
        save_last();sync_metadata()

RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Đặt RUN_LONG_TRAINING=True ở cell này để bắt đầu/tiếp tục training.')
