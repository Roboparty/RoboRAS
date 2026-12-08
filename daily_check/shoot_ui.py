#!/usr/bin/env python3
"""shoot_ui.py -- 每日检查的网页界面：三路相机实时画面、拍摄、结果表。在 Piper 工控机上运行。

    ./ui.sh                 # 直接弹出一个独立窗口（没有地址栏的应用窗口）；关掉窗口程序就结束
    ./ui.sh --no-window     # 不弹窗口，只起服务（给别的电脑通过 SSH 转发来看时用，见 piper_check.sh）

只在本机（127.0.0.1）监听。和命令行版用同一份拍摄逻辑（shoot_session.py）：不发任何 CAN 指令，不动机械臂。
"""
import argparse, json, os, shutil, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from shoot_session import NotStill, ARMS
import manual_shoot

ROLES = ('left', 'head', 'right')


class App:
    def __init__(self, args):
        self.args, self.s, self.phase, self.error, self.result, self.last = args, None, 'starting', None, None, None
        self.jpeg = {r: None for r in ROLES}; self.markers = {r: None for r in ROLES}; self.moving = {s: None for s in ARMS}; self.adapters = []
        self.busy = threading.Lock(); self.stop = threading.Event(); self.seen = None
        threading.Thread(target=self._views, daemon=True).start(); threading.Thread(target=self._joints, daemon=True).start()
        if getattr(args, 'replay', None): self.replay(Path(args.replay))
        else: self.start()

    def replay(self, run):
        """Show the report of an earlier run without opening any device."""
        try:
            res = json.loads((run / 'check' / 'result.json').read_text()); hp = Path(self.args.history)
            hist = [json.loads(l) for l in hp.read_text().splitlines() if l.strip()][-10:] if hp.is_file() else []
            sj = json.loads((run / 'shoot.json').read_text()) if (run / 'shoot.json').is_file() else {}
            self.result = dict(verdict='FAIL' if sj.get('bus_arm_warnings') else res['verdict'], items=res['items'], notes=res['notes'], history=hist, convention=res.get('convention'),
                               warnings=sj.get('bus_arm_warnings', []), report=str(run / 'check' / 'report.md'), can_tx=dict(before=sj.get('can_tx_before'), after=sj.get('can_tx_after')),
                               time=res.get('time', '')[:16].replace('T', ' ') + '（查看以前的记录）')
            self.phase = 'done'
        except Exception as exc:
            self.error, self.phase = '读不了这次记录：%r' % (exc,), 'error'

    def start(self):
        self.phase, self.error, self.result, self.last = 'starting', None, None, None
        def run():
            try:
                s = manual_shoot.session(self.args, out=manual_shoot.HERE / 'runs' / time.strftime('%Y%m%d-%H%M%S') if (self.s or getattr(self.args, 'replay', None)) else self.args.out); self.adapters = [dict(side=a[0], bus=a[1], serial=a[2], expected=a[3], ok=a[4]) for a in s.adapters()]
                if not all(a['ok'] for a in self.adapters):
                    raise RuntimeError('CAN 适配器与左右臂的对应关系和登记的不一致。先改 hardware.json 里的 buses，或确认适配器是否换到了另一条臂上并更新 arm_adapters.json，再重新打开。')
                s.open(); self.s, self.phase = s, 'shooting'
            except Exception as exc:
                msg = str(exc)
                if 'busy' in msg.lower() or 'resource' in msg.lower() or '出帧' in msg: msg = '相机打不开，可能正被别的程序占用（遥操作、另一个检查窗口）。关掉它再重试。原始信息：' + msg
                self.error, self.phase = msg, 'error'
        threading.Thread(target=run, daemon=True).start()

    def _views(self):
        import cv2
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100), cv2.aruco.DetectorParameters())
        while not self.stop.is_set():
            s = self.s; shown = False
            if s is not None and self.phase == 'shooting':
                for role in ROLES:
                    try:
                        img = s.latest(role)
                        if img is None: continue
                        big = cv2.resize(img, (1280, 720)) if img.shape[1] != 1280 else img
                        corners, ids, _ = det.detectMarkers(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)); small = cv2.resize(big, (640, 360))
                        if ids is not None: cv2.polylines(small, [np.round(c.reshape(4, 2)/2).astype(np.int32) for c in corners], True, (80, 220, 60), 1, cv2.LINE_AA)
                        self.markers[role] = 0 if ids is None else int(len(ids)); self.jpeg[role] = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes(); shown = True
                    except Exception:
                        pass
            time.sleep(.05 if shown else .3)

    def _joints(self):
        prev = {}
        while not self.stop.is_set():
            s = self.s
            if s is not None and self.phase == 'shooting' and not s.lock.locked():
                q = s.joints()
                for a in ARMS:
                    self.moving[a] = None if q[a] is None or prev.get(a) is None else bool(np.max(np.abs(np.asarray(q[a]) - np.asarray(prev[a]))) > 5e-4)
                prev = q
            time.sleep(.3)

    def state(self):
        s = self.s; self.seen = time.monotonic()
        return dict(phase=self.phase, error=self.error, adapters=self.adapters, markers=self.markers, moving=self.moving, last=self.last, target=6, minimum=4,
                    usable=s.usable() if s else dict(left=0, right=0), shots=s.shots if s else [], warnings=s.warnings if s else [], out=str(s.out) if s else None, result=self.result)

    def shoot(self):
        if self.phase != 'shooting': return dict(ok=False, text='现在不能拍：' + self.phase)
        if not self.busy.acquire(blocking=False): return dict(ok=False, text='上一组还在处理')
        try:
            r = self.s.shoot(tries=3)
        except NotStill as exc: r = dict(ok=False, text=str(exc))
        except Exception as exc: r = dict(ok=False, text='拍摄失败：%r' % (exc,))
        finally: self.busy.release()
        self.last = r; return r

    def undo(self):
        if self.phase != 'shooting': return dict(ok=False)
        n = self.s.undo(); self.last = dict(ok=True, text='已撤销第 %d 组' % n) if n else dict(ok=False, text='没有可撤销的组'); return self.last

    def finish(self):
        if self.phase != 'shooting': return dict(ok=False, text='现在不能评分：' + self.phase)
        self.phase = 'scoring'; threading.Thread(target=self._score, daemon=True).start(); return dict(ok=True)

    def _score(self):
        with self.busy:
            s = self.s
            try:
                shots = s.n; code, res = s.finish()
                if res is None: self.result = dict(verdict='NA', empty=True, text='一组都没拍。' if shots == 0 else '没有一组看到标定板，无法评分。', items=[], notes=[], history=[])
                else:
                    hp = Path(s.history); hist = [json.loads(l) for l in hp.read_text().splitlines() if l.strip()][-10:] if hp.is_file() else []
                    self.result = dict(verdict='FAIL' if s.warnings else res['verdict'], items=res['items'], notes=res['notes'], history=hist, convention=res.get('convention'), warnings=s.warnings,
                                       report=str(s.out / 'check' / 'report.md'), can_tx=dict(before=s.tx0, after=s.tx1), time=time.strftime('%Y-%m-%d %H:%M'))
                self.phase = 'done'
            except Exception as exc:
                self.error, self.phase = '评分失败：%r' % (exc,), 'error'

    def shutdown(self):
        self.stop.set()
        if self.s is not None and self.s.opened:
            self.s.close()
            if self.s.n == 0:                      # nothing was shot: leave no empty run folder behind
                import shutil; shutil.rmtree(self.s.out, ignore_errors=True)


def handler(app, page):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False, default=float).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store'); self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError): pass       # the browser went away; nothing to report
        def do_GET(self):
            if self.path == '/':
                self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8'); self.send_header('Content-Length', str(len(page))); self.send_header('Cache-Control', 'no-store'); self.end_headers()
                try: self.wfile.write(page)
                except (BrokenPipeError, ConnectionResetError): pass
            elif self.path.startswith('/state'): self._json(app.state())
            elif self.path.startswith('/stream/') and self.path.split('/')[2].split('?')[0] in ROLES:
                role = self.path.split('/')[2].split('?')[0]; self.send_response(200); self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f'); self.send_header('Cache-Control', 'no-store'); self.end_headers(); sent = None
                try:
                    while not app.stop.is_set() and app.phase in ('starting', 'shooting'):
                        j = app.jpeg[role]
                        if j is not None and j is not sent:
                            self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(j)).encode() + b'\r\n\r\n' + j + b'\r\n'); sent = j
                        time.sleep(.08)
                except (BrokenPipeError, ConnectionResetError): pass
            else: self.send_error(404)
        def do_POST(self):
            if self.headers.get('X-Daily-Check') != '1': return self.send_error(403)       # not reachable from a plain cross-site form
            act = self.path.strip('/')
            if act == 'shoot': self._json(app.shoot())
            elif act == 'undo': self._json(app.undo())
            elif act == 'finish': self._json(app.finish())
            elif act == 'restart':
                if app.phase in ('done', 'error'): app.start()
                self._json(dict(ok=True))
            elif act == 'quit':
                self._json(dict(ok=True)); threading.Thread(target=lambda: (app.shutdown(), self.server.shutdown()), daemon=True).start()
            else: self.send_error(404)
    return H


def open_window(port):
    """Open the interface as a stand-alone application window (no address bar, no tabs). Returns the process or None."""
    env = dict(os.environ)
    if not env.get('DISPLAY') and not env.get('WAYLAND_DISPLAY'):          # started over ssh: use the machine's own screen if there is one
        if not Path('/tmp/.X11-unix/X0').exists(): return None
        env['DISPLAY'] = ':0'; xa = Path('/run/user/%d/gdm/Xauthority' % os.getuid())
        if xa.exists(): env.setdefault('XAUTHORITY', str(xa))
    exe = next((p for p in map(shutil.which, ('microsoft-edge', 'google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser')) if p), None)
    if exe is None: return None
    return subprocess.Popen([exe, '--app=http://localhost:%d' % port, '--user-data-dir=%s' % (manual_shoot.HERE / '.window-profile'), '--no-first-run', '--no-default-browser-check',
                             '--disable-sync', '--disk-cache-size=1', '--window-size=1600,1000', '--class=piper-daily-check'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); manual_shoot.arguments(ap)
    ap.add_argument('--port', type=int, default=8765); ap.add_argument('--replay', help='只查看以前某次拍摄的报告（runs/ 下的目录），不打开相机')
    ap.add_argument('--no-window', action='store_true', help='不弹窗口，只起服务')
    a = ap.parse_args(); page = (Path(__file__).resolve().parent / 'shoot_ui.html').read_bytes(); srv = None
    for port in range(a.port, a.port + 10):
        try: srv = ThreadingHTTPServer(('127.0.0.1', port), None); break
        except OSError: continue
    if srv is None: print('端口 %d–%d 都被占用：是不是已经开着一个检查窗口？先关掉它。' % (a.port, a.port + 9)); return 3
    app = App(a); srv.RequestHandlerClass = handler(app, page); srv.daemon_threads = True
    def interrupt(*_): raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGHUP): signal.signal(sig, interrupt)
    win = None if a.no_window else open_window(port)
    if win is not None:
        print('检查窗口已打开（关掉窗口即结束）。', flush=True)
        threading.Thread(target=lambda: (win.wait(), srv.shutdown()), daemon=True).start()
    else:
        print('界面已启动：在浏览器打开 http://localhost:%d    （Ctrl-C 或页面上的“关闭”结束）' % port, flush=True)
    def watchdog():                                  # the page polls all the time; once it has been seen and then stays away, stop and free the cameras
        while not app.stop.wait(5):
            if app.seen is not None and time.monotonic() - app.seen > 90: print('界面已经 90 秒没有连接，结束。', flush=True); srv.shutdown(); return
    threading.Thread(target=watchdog, daemon=True).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        app.shutdown(); s = app.s
        if win is not None and win.poll() is None: win.terminate()
        if s is not None and s.tx0 is not None and s.tx1 is not None:
            print('\nCAN 发送计数（前 -> 后）：' + '，'.join('%s %d -> %d' % (b, s.tx0[b], s.tx1[b]) for b in s.tx0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
