// Desktop shell of Smart Disease Predictor - LC (research prototype application).
// The application pages are served from a private app:// scheme with cross-origin isolation,
// so ONNX Runtime can use several CPU threads. Nothing is loaded from the internet.
const { app, BrowserWindow, protocol, net, Menu, shell } = require('electron');
const path = require('path'); const { pathToFileURL } = require('url');
protocol.registerSchemesAsPrivileged([{ scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true } }]);
const WEB = path.join(__dirname, 'web');
function createWindow() {
  const win = new BrowserWindow({ width: 1100, height: 860, minWidth: 380, title: 'Smart Disease Predictor - LC', backgroundColor: '#F3F6F5',
    icon: path.join(__dirname, 'web', 'icon.png'), webPreferences: { contextIsolation: true, sandbox: true } });
  win.webContents.setWindowOpenHandler(({ url }) => { shell.openExternal(url); return { action: 'deny' }; });
  win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith('app://')) e.preventDefault(); });
  win.loadURL('app://machine/index.html');
}
app.whenReady().then(() => {
  protocol.handle('app', async req => {
    const u = new URL(req.url); let p = path.normalize(path.join(WEB, decodeURIComponent(u.pathname)));
    if (!p.startsWith(WEB)) return new Response('Forbidden', { status: 403 });
    const r = await net.fetch(pathToFileURL(p).toString());
    const h = new Headers(r.headers);
    h.set('Cross-Origin-Opener-Policy', 'same-origin'); h.set('Cross-Origin-Embedder-Policy', 'require-corp'); h.set('Cross-Origin-Resource-Policy', 'same-origin');
    if (p.endsWith('.mjs') || p.endsWith('.js')) h.set('Content-Type', 'text/javascript'); if (p.endsWith('.wasm')) h.set('Content-Type', 'application/wasm');
    return new Response(r.body, { status: r.status, headers: h });
  });
  Menu.setApplicationMenu(Menu.buildFromTemplate([{ label: 'Machine', submenu: [{ role: 'reload' }, { role: 'togglefullscreen' }, { type: 'separator' }, { role: 'quit' }] },
    { label: 'View', submenu: [{ role: 'zoomIn' }, { role: 'zoomOut' }, { role: 'resetZoom' }] }]));
  createWindow();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
