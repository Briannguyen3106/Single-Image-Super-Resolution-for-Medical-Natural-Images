"""Execute the local pilot notebook, explicitly authorized by the user on31/10."""
import asyncio,json,os,sys,time,traceback
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'lesson_17_srgan_pixel_anchor_pilot.ipynb'
target=ROOT/'lesson_17_srgan_pixel_anchor_local.ipynb'
assert not target.exists(),'Do not overwrite an existing local execution.'
n=nbformat.read(source,as_version=4)
n.cells[0].source+='''

## Thực thi local theo yêu cầu31/10/2026
Người dùng đã cho phép assistant chạy pilot5epoch và tự kiểm tra kết quả.
Giữ batch32/FP32/loss và checkpoints. Local RTX2050/PyTorch có thể khác T4 đối chứng;
ghi runtime và bắt buộc epoch0 parity, không cam kết training bit-for-bit giữa hai môi trường.
Giảm cache validation còn128MiB vì RAM trống hạn chế; không đổi metric.
'''
s=n.cells[2].source
s=s.replace("INPUT_ROOT = Path('/kaggle/input')",'INPUT_ROOT = Path('+repr(str(ROOT/'data'))+')')
s=s.replace("ROOT = Path('/kaggle/working/sr_project')",'ROOT = Path('+repr(str(ROOT))+')')
s=s.replace('INPUT_STATE_PATH = None', 'INPUT_STATE_PATH = ROOT / \'outputs/kaggle_transfer/srgan_start_pixel_anchor_pilot_b32.zip\'')
s=s.replace("Path('/kaggle/temp') / ('srgan_state_'", "(ROOT/'outputs/lesson_17_local_inputs') / ('srgan_state_'")
n.cells[2].source=s
n.cells[4].source=n.cells[4].source.replace("Path('/kaggle/temp/srgan_data')","ROOT/'outputs/local_data_cache'")
n.cells[6].source+='\ntorch.set_num_threads(4)\ntorch.set_num_interop_threads(2)\n'
n.cells[14].source=n.cells[14].source.replace('VAL_CACHE_LIMIT_BYTES=1024*1024*1024','VAL_CACHE_LIMIT_BYTES=128*1024*1024')
n.cells[23].source=n.cells[23].source.replace("Path('/kaggle/working')/", "(ROOT/'outputs/kaggle_transfer')/")
# Source pilot remains unchanged. Persist local cell outputs after each cell/failure.
nbformat.write(n,target)
status_path=ROOT/'outputs/code_audit/lesson17_local_execution_status.json'
log_path=ROOT/'outputs/code_audit/lesson17_local_execution.log'
started=time.time();state={'status':'running','notebook':str(target),'started_unix':started,
    'authorization':'User explicitly requested local training and result inspection31/10/2026',
    'pilot_epochs':5,'batch_size':32,'cell':None}
def persist():
    tmp=status_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(state,indent=2),encoding='utf8');tmp.replace(status_path)
    nbformat.write(n,target)
def log(message):
    print(message,flush=True)
    with log_path.open('a',encoding='utf8') as f:f.write(message+'\n')
def on_start(cell,cell_index,**kwargs):
    state.update(cell=cell_index,elapsed_seconds=time.time()-started);persist()
    log(f'BEGIN CELL {cell_index} ({cell.cell_type})')
def on_done(cell,cell_index,**kwargs):
    state.update(cell=cell_index,elapsed_seconds=time.time()-started);persist()
    log(f'END CELL {cell_index}')
class LoggingClient(NotebookClient):
    def process_message(self,msg,cell,cell_index):
        if msg.get('msg_type')=='stream':log(msg['content'].get('text','').rstrip())
        elif msg.get('msg_type')=='error':log('\n'.join(msg['content'].get('traceback',[])))
        return super().process_message(msg,cell,cell_index)
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
client=LoggingClient(n,timeout=14400,kernel_name='python3',allow_errors=False,
    resources={'metadata':{'path':str(ROOT)}},on_cell_start=on_start,on_cell_executed=on_done)
os.environ['MPLBACKEND']='Agg';os.environ['PYTHONIOENCODING']='utf-8'
persist()
try:
    client.execute()
except BaseException as exc:
    state.update(status='failed',error_type=type(exc).__name__,error=str(exc)[-12000:])
    log('FAILED: '+type(exc).__name__+' '+str(exc)[-2000:])
    raise
else:
    state.update(status='complete')
    log('LOCAL NOTEBOOK COMPLETE; inspect history/checkpoints/images before drawing conclusions.')
finally:
    state['elapsed_seconds']=time.time()-started;persist()
