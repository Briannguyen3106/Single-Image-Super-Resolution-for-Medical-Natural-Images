"""Run the authorized local notebook in-process; save real outputs after each cell."""
import ast,base64,contextlib,io,json,os,sys,time,traceback
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'lesson_17_srgan_pixel_anchor_local.ipynb'
n=nbformat.read(target,as_version=4)
assert all(c.get('execution_count') is None and not c.get('outputs',[]) for c in n.cells if c.cell_type=='code'),'Preserve prior outputs; handle resume explicitly.'
os.environ['MPLBACKEND']='Agg';os.environ['PYTHONIOENCODING']='utf-8'
status_path=ROOT/'outputs/code_audit/lesson17_local_execution_status.json'
log_path=ROOT/'outputs/code_audit/lesson17_local_execution.log'
if status_path.is_file():
    previous=json.loads(status_path.read_text())
    if previous.get('cell') is None:
        previous.update(status='cancelled_kernel_startup',notebook_cells_executed=0,optimizer_updates=0)
        (status_path.parent/'lesson17_local_kernel_start_attempt.json').write_text(json.dumps(previous,indent=2),encoding='utf8')
state={'status':'running','pid':os.getpid(),'notebook':str(target),'started_unix':time.time(),
    'runner':'in_process_notebook_cells','authorization':'User requested local pilot training31/10/2026',
    'batch_size':32,'pilot_epochs':5,'cell':None}
ns={'__name__':'__main__'};original_out=sys.stdout;original_err=sys.stderr;current=None
def persist():
    state['elapsed_seconds']=time.time()-state['started_unix']
    if 'run_dir' in ns:state['run_dir']=str(ns['run_dir'])
    if 'epoch' in ns:state['epoch']=ns['epoch']
    tmp=status_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(state,indent=2),encoding='utf8');tmp.replace(status_path)
    nbformat.write(n,target)
class Tee(io.TextIOBase):
    def __init__(self,name,original):self.name=name;self.original=original
    def write(self,text):
        self.original.write(text);self.original.flush()
        with log_path.open('a',encoding='utf8') as f:f.write(text)
        if current is not None and text:
            if current.outputs and current.outputs[-1].output_type=='stream' and current.outputs[-1].name==self.name:current.outputs[-1].text+=text
            else:current.outputs.append(nbformat.v4.new_output('stream',name=self.name,text=text))
        return len(text)
    def flush(self):self.original.flush()
    def fileno(self):return self.original.fileno()
def display(*objects,**kwargs):
    for obj in objects:
        data={'text/plain':repr(obj)}
        if hasattr(obj,'save') and hasattr(obj,'size'):
            b=io.BytesIO();obj.save(b,format='PNG');data['image/png']=base64.b64encode(b.getvalue()).decode()
        elif hasattr(obj,'_repr_html_'):data['text/html']=obj._repr_html_()
        if current is not None:current.outputs.append(nbformat.v4.new_output('display_data',data=data,metadata={}))
        original_out.write('[DISPLAY] '+repr(obj)+'\n');original_out.flush()
persist()
try:
    import IPython.display as ipdisplay
    ipdisplay.display=display
    count=0
    for i,cell in enumerate(n.cells):
        if cell.cell_type!='code':continue
        current=cell;count+=1;cell.execution_count=count;state['cell']=i;persist()
        print('BEGIN CELL',i,flush=True)
        with contextlib.redirect_stdout(Tee('stdout',original_out)),contextlib.redirect_stderr(Tee('stderr',original_err)):
            exec(compile(cell.source,f'{target.name}:cell{i}','exec'),ns)
        persist();print('END CELL',i,flush=True)
    state['status']='complete'
except BaseException as exc:
    state.update(status='failed',error_type=type(exc).__name__,error=str(exc)[-12000:])
    if current is not None:current.outputs.append(nbformat.v4.new_output('error',ename=type(exc).__name__,evalue=str(exc),traceback=traceback.format_exc().splitlines()))
    traceback.print_exc()
    raise
finally:
    persist()
    if '_cpu_metric_worker' in ns:ns['_cpu_metric_worker'].shutdown(wait=True)
print('LOCAL NOTEBOOK COMPLETE',state,flush=True)
