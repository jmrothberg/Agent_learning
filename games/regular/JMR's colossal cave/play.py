"""Serve JMR's colossal cave and replay the original Adventure interpreter on loopback."""
import os,sys,subprocess,json,threading,re,functools,webbrowser,atexit
from pathlib import Path
from http.server import ThreadingHTTPServer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[2]/'harness'))
from browser_game_host import GameHandler
engine=ROOT/'engine'
binary=engine/'adventure'
if not binary.exists() or any(p.stat().st_mtime>binary.stat().st_mtime for p in engine.glob('*.[ch]')):
    subprocess.run(['sh','build.sh'],cwd=engine,check=True)
lock=threading.Lock()
proc=None
previous=[]
last=None
def close():
    global proc
    if proc:
        if proc.poll() is None: proc.terminate()
        proc.wait()
        proc=None
atexit.register(close)
def read():
    lines=[]
    for line in proc.stdout:
        if line.startswith('@STATE '):
            loc,turns,score,question,dark,lit,limit,objects,dwarves=json.loads(line[7:])
            return dict(loc=loc,turns=turns,score=score,question=question,dark=dark,lit=lit,limit=limit,objects=[None]+objects,dwarves=dwarves,text=''.join(lines).strip())
        lines.append(line)
    if proc.wait()!=0:raise RuntimeError('Adventure stopped unexpectedly')
    return dict(last or {},end=True,question=False,text=''.join(lines).strip())
def run(history):
    global proc,previous,last
    if not proc or previous!=history[:len(previous)] or (last and last.get('end')):
        close()
        proc=subprocess.Popen([str(binary)],cwd=engine,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        previous=[]
        read()
        proc.stdin.write('no\n');proc.stdin.flush();last=read()
    for line in history[len(previous):]:
        proc.stdin.write(line+'\n');proc.stdin.flush();last=read()
        previous.append(line)
        if last.get('end'):break
    return last
class Server(GameHandler):
    def do_POST(self):
        if self.path not in ('/turn','/voice') or self.headers.get('Origin')!=url or self.headers.get('Content-Type')!='application/json':return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=250000:raise ValueError()
            history=json.loads(self.rfile.read(n))
            if self.path=='/voice':
                if not isinstance(history,dict):raise ValueError()
                text,voice,speed=(history.get(k) for k in ('text','voice','speed'))
                if not isinstance(text,str) or not 0<len(text.strip())<=2000:raise ValueError()
                if voice not in ('bf_emma','bf_alice','am_onyx','am_fenrir','af_heart','bm_lewis','bm_george'):raise ValueError()
                if type(speed) not in (int,float) or not 0.5<=speed<=1.5:raise ValueError()
                try:
                    from voices import synthesize
                    data=synthesize(text,voice,speed)
                except Exception as error:
                    print("Kokoro unavailable:",error,flush=True)
                    return self.send_error(503)
                self.send_response(200)
                self.send_header('Content-Type','audio/wav')
                self.send_header('Content-Length',str(len(data)))
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                self.wfile.write(data)
                return
            if not isinstance(history,list) or len(history)>5000 or not all(isinstance(x,str) and re.fullmatch("[a-z0-9][a-z0-9 '-]{0,60}",x) for x in history):raise ValueError()
        except Exception:return self.send_error(400)
        with lock:
            try: data=json.dumps(run(history)).encode()
            except Exception:
                close()
                return self.send_error(500)
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
def open_game(url):
    if '--quiet' in sys.argv:return
    if sys.platform=='darwin' and Path('/Applications/Google Chrome.app').exists():
        subprocess.run(['open','-a','Google Chrome',url],check=True)
    else:webbrowser.open(url)
if __name__=='__main__':
    from urllib.request import urlopen
    url='http://127.0.0.1:18777'
    try:
        server=ThreadingHTTPServer(('127.0.0.1',18777),functools.partial(Server,directory=str(ROOT/'site')))
    except OSError:
        with urlopen(url+'/index.html',timeout=3) as prior:
            if prior.read()!=(ROOT/'site/index.html').read_bytes():raise
        open_game(url+'/index.html')
    else:
        print("JMR's colossal cave  "+url+'/index.html',flush=True)
        print("Keep this window open while playing. Press Control-C to stop.")
        open_game(url+'/index.html')
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:server.server_close()
