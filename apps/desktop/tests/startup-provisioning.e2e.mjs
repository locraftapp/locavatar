import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import { createServer } from 'node:http';
import os from 'node:os';
import { resolve, join, extname, sep } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import test from 'node:test';

async function until(fn, label, timeout = 8000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    try { const result = await fn(); if (result) return result; } catch { /* not ready */ }
    await sleep(100);
  }
  throw new Error('Timed out: ' + label);
}

function installTauriFixture() {
  const q = new URLSearchParams(location.search);
  const x = window.fixture = {
    present: q.get('present') === '1',
    fail: q.get('fail') === '1',
    engine: q.get('engine') !== '0',
    statusCalls: 0, pathsCalls: 0, starts: 0, micRequests: 0, messages: [], applied: [],
    sizes: q.has('nano') ? ['288','384','512','288x2','384x2'] : ['288','384','512'],
    size: '288', fit: 'pad',
  };
  if (q.has('customRoot')) localStorage.setItem('locavatar.modelRoot', 'D:/existing-models');
  else localStorage.removeItem('locavatar.modelRoot');
  if (q.has('nativeVoice')) localStorage.setItem('locavatar.voice','Yuewen');
  const voices = q.has('nativeVoice') ? [
    {id:'Junhao',label:'CN 默认男声',group:'Chinese Male',gender:'male',language:'zh'},
    {id:'Yuewen',label:'CN 机车',group:'Chinese Female',gender:'female',language:'zh'},
  ] : [];
  if (q.has('customWork')) localStorage.setItem('locavatar.launcher', JSON.stringify({workDir:'D:/isolated-work'}));
  const listeners = new Map(), callbacks = new Map();
  let next = 0;
  window.__TAURI_INTERNALS__ = {
    transformCallback(fn) { callbacks.set(++next, fn); return next; },
    async invoke(cmd, args) {
      switch (cmd) {
        case 'plugin:event|listen': listeners.set(args.event, args.handler); return args.handler;
        case 'plugin:event|unlisten': return;
        case 'get_default_paths':
          x.pathsCalls++;
          return {project_root:'fixture',model_root:'fixture-models',work_dir:'fixture-work',image_path:'fixture.png',engine_path:'fixture.exe'};
        case 'get_platform_info':
          return {os:'windows',arch:'x64',gpu_summary:'test',recommended_backend:'Local',disk_free_bytes:100,disk_total_bytes:200};
        case 'models_status':
          x.statusCalls++;
          x.scanRoot = args?.modelRoot;
          if (x.delayScan) {
            x.delayScan = false;
            await new Promise(r => { x.releaseScan = r; });
            throw new Error('Stale model error');
          }
          if (q.has('hold') && !x.released) await new Promise(r => { x.release = () => {x.released = true; r();}; });
          if (q.has('checkFail') && x.statusCalls === 1) throw new Error('Test unavailable manifest');
          return {root: x.scanRoot || 'fixture-models', can_download: !q.has('customRoot'),total_bytes:10,present_bytes:x.present?(x.engine?10:5):0,
            ready:x.present && x.engine,engine_available:x.engine,components:[
              {id:'core_video',label:'Fixture video',required:true,size_bytes:5,present_bytes:x.present&&x.engine?5:0,files_done:x.present&&x.engine?1:0,files_total:1,ready:x.present&&x.engine},
              {id:'audio',label:'Fixture audio',required:true,size_bytes:5,present_bytes:x.present?5:0,files_done:x.present?1:0,files_total:1,ready:x.present},
            ]};
        case 'models_download':
          x.downloaded = args.components;
          x.downloadRoot = args.modelRoot;
          return;
        case 'models_cancel':
          x.cancelled = true;
          callbacks.get(listeners.get('models:finished'))({event:'models:finished',payload:{ok:false,error:'cancelled'}});
          return;
        case 'start_backend':
          x.starts++;
          x.workDir = args.args.work_dir;
          x.engineRoot = args.args.model_root;
          if (x.fail) { x.fail=false; throw new Error('Fixture engine failed to start'); }
          return {running:true,endpoint:location.origin,pid:0};
        case 'get_default_poster': return [];
        case 'inspect_models_grouped': return [];
        case 'moss_list_voices': return voices.length
          ? {ready:true,voices,default_voice:'Junhao'} : {ready:false,voices:[],default_voice:''};
        case 'get_backend_state': return {running:false,endpoint:location.origin};
        default: return null;
      }
    },
  };
  // All backend requests stay inside this isolated fixture. Never touch the
  // live installed app on port 18894, even though the production UI references it.
  Object.defineProperty(navigator, 'mediaDevices', {value: {getUserMedia: async () => {
    x.micRequests++;
    if (q.has('micReady')) {
      const track = {readyState:'live',stop(){},addEventListener(){}};
      return {getTracks:()=>[track], getAudioTracks:()=>[track]};
    }
    throw new DOMException('Microphone unavailable', 'NotFoundError');
  }}});
  if (q.has('micReady')) window.AudioContext = class {
    currentTime = 0;
    sampleRate = 48000;
    state = 'running';
    resume() { return Promise.resolve(); }
    close() { return Promise.resolve(); }
    createMediaStreamSource() { return {connect(){},disconnect(){}}; }
    createScriptProcessor() { return {connect(){},disconnect(){},onaudioprocess:null}; }
  };
  window.WebSocket = class {
    static OPEN = 1;
    constructor() {
      this.readyState = 0;
      queueMicrotask(() => { this.readyState = 1; this.onopen?.(); });
    }
    send(s) { x.messages.push(JSON.parse(s)); }
    close() { this.readyState = 3; }
  };
  const nativeFetch = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (x.starts && q.has('respond')) {
      if (q.has('micReady') && url.pathname.endsWith('/voice')) {
        const voice = JSON.parse(init.body).voice;
        (x.voiceChanges ??= []).push(voice);
        return new Promise(resolve => { (x.finishVoice ??= {})[voice] = () => resolve(Response.json({voice})); });
      }
      if (url.pathname.endsWith('/portrait')) {
        x.size = init.body.get('size');
        x.fit = init.body.get('fit');
        x.applied.push({size:x.size,fit:x.fit});
        return Promise.resolve(Response.json({phase:'ready',size:x.size,fit:x.fit}));
      }
      if (url.pathname.endsWith('/status')) {
        if (x.delayStatus) {
          x.delayStatus = false;
          return new Promise(r => { x.releaseStatus = () => r(new Response(null, {status:503})); });
        }
        const scale = x.size.endsWith('x2') ? 2 : 1;
        return Promise.resolve(Response.json({
          phase:'ready',busy:false,size:x.size,sizes:x.sizes,fit:x.fit,voices,voice:voices.length?'Junhao':'',
          avatar_width:288,avatar_height:512,output_width:288*scale,output_height:512*scale
        }));
      }
    }
    if (url.pathname.startsWith('/api/avatar-live/')) return Promise.resolve(new Response(null,{status:503}));
    return nativeFetch(input,init);
  };
  x.complete = () => {
    x.present = true;
    const handler = callbacks.get(listeners.get('models:finished'));
    if (!handler) throw new Error('Model listener not registered');
    handler({event:'models:finished',payload:{ok:true}});
  };
}

test('desktop provisioning, retry, portrait drafts, explicit SR and text without microphone', async () => {
  const dist = resolve('dist');
  await fs.access(join(dist,'index.html'));
  const contentType = {'.html':'text/html','.js':'text/javascript','.css':'text/css','.png':'image/png','.svg':'image/svg+xml'};
  const server = createServer(async (req, res) => {
    const p = resolve(dist, '.' + new URL(req.url, 'http://localhost').pathname);
    const filepath = p === dist ? join(dist,'index.html') : p;
    if (!filepath.startsWith(dist + sep)) return res.writeHead(403).end();
    try { res.writeHead(200, {'Content-Type':contentType[extname(filepath)] || 'application/octet-stream'}).end(await fs.readFile(filepath)); }
    catch { res.end(); }
  });
  await new Promise(r => server.listen(0,'127.0.0.1',r));
  const origin = 'http://127.0.0.1:' + server.address().port;
  const profile = await fs.mkdtemp(join(os.tmpdir(),'LocAvatarStartupBrowser-'));
  const edge = process.env.LOCAVATAR_TEST_EDGE || join(process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)','Microsoft','Edge','Application','msedge.exe');
  const child = spawn(edge,['--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{stdio:'ignore',windowsHide:true});
  let error; child.on('error', e => {error=e;});
  let ws;
  try {
    const port = await until(async () => (await fs.readFile(join(profile,'DevToolsActivePort'),'utf8')).split(/\r?\n/)[0], 'isolated Edge port');
    if (error) throw error;
    const page = await until(async () => (await (await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(p => p.type === 'page'), 'Edge page');
    ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r,j) => {ws.addEventListener('open',r,{once:true});ws.addEventListener('error',j,{once:true});});
    let call = 0;
    function cdp(method,params = {}) {
      return new Promise((r,j) => {
        const id=++call;
        const timer=setTimeout(()=>{ ws.removeEventListener('message',read); j(new Error('CDP '+method)); },6000);
        function read(event) {const m=JSON.parse(event.data); if(m.id!==id)return; clearTimeout(timer); ws.removeEventListener('message',read); m.error?j(new Error(m.error.message)):r(m.result);}
        ws.addEventListener('message',read); ws.send(JSON.stringify({id,method,params}));
      });
    }
    async function value(expression) {
      const v = await cdp('Runtime.evaluate',{expression,returnByValue:true,userGesture:true});
      if (v.exceptionDetails) throw new Error(v.exceptionDetails.text);
      return v.result.value;
    }
    await cdp('Page.enable');
    await cdp('Page.addScriptToEvaluateOnNewDocument',{source:'('+installTauriFixture.toString()+')()'});
    await cdp('Page.navigate',{url:origin+'/?present=0&hold'});
    await until(() => value('typeof window.fixture?.release === "function"'), 'pending scan');
    assert.equal(await value('document.querySelector(".live-layout") === null'),true,'must not show live controls during a pending scan');
    assert.match(await value('document.body.innerText'), /正在检查模型/);
    await value('fixture.release()');
    await until(() => value('window.fixture?.statusCalls && window.fixture?.pathsCalls'), 'missing-model state');
    await sleep(300);
    assert.equal(await value('fixture.starts'),0,'must not start before downloading required models');
    assert.doesNotMatch(await value('document.body.innerText'), /仅语音组件|Speech only/);
    await value('fixture.complete()');
    await until(() => value('fixture.starts===1'), 'one start after completion');
    await value('fixture.complete()');
    await sleep(300);
    assert.equal(await value('fixture.starts'),1,'repeated model events must not spawn a second engine');
    await cdp('Page.navigate',{url:origin+'/?present=1&fail=1'});
    await until(() => value('window.fixture?.present && window.fixture.starts===1 && document.querySelector("[data-engine-retry]") !== null'), 'retry after a failed cold start');
    await value('document.querySelector("[data-engine-retry]").click()');
    await until(() => value('fixture.starts===2'), 'explicit retry');
    await sleep(300);
    assert.equal(await value('fixture.starts'),2,'manual retry must not loop');

    await cdp('Page.navigate',{url:origin+'/?present=0&engine=0'});
    await until(() => value('location.search.includes("engine=0") && window.fixture?.statusCalls && document.body.innerText.includes("推理引擎")'), 'missing engine');
    assert.equal(await value('fixture.starts'),0);
    assert.doesNotMatch(await value('document.body.innerText'), /Fixture video/);
    await value('document.querySelector(".startup-actions .lc-btn-primary").click()');
    await until(() => value('fixture.downloaded?.length===1'), 'only missing supported models requested');
    assert.deepEqual(await value('fixture.downloaded'),['audio']);
    assert.equal(await value('fixture.downloadRoot'), await value('fixture.scanRoot'));
    await value('[...document.querySelectorAll(".startup-actions button")].find(b => b.textContent === "取消").click()');
    await until(() => value('fixture.cancelled && document.body.innerText.includes("cancelled")'), 'cancel returns to setup');
    assert.equal(await value('fixture.starts'),0);

    await cdp('Page.navigate',{url:origin+'/?present=0&customRoot&respond'});
    await until(() => value('location.search.includes("customRoot") && !!document.querySelector(".startup-actions")'), 'existing selected root');
    assert.equal(await value('fixture.scanRoot'),'D:/existing-models','scan the model directory actually used at launch');
    assert.match(await value('document.body.innerText'), /D:\/existing-models/);
    assert.equal(await value('document.querySelector(".startup-actions .lc-btn-primary:not(:disabled)") === null'),true,'custom model roots are read only');
    await value('document.querySelector(".startup-actions .lc-btn-secondary").click()');
    await until(() => value('!!document.querySelector(".deferred-models")'), 'defer and edit model path');
    await value('fixture.delayScan = true; fixture.complete()');
    await until(() => value('typeof fixture.releaseScan === "function"'), 'older scan in flight');
    await value('document.querySelector("[aria-label=设置]").click()');
    await until(() => value('!!document.querySelector(".settings-sheet .lc-input")'), 'models tab');
    await value('const pathField = document.querySelector(".settings-sheet .lc-input"); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(pathField,"D:/client-models"); pathField.dispatchEvent(new Event("input",{bubbles:true}))');
    await until(() => value('localStorage.getItem("locavatar.modelRoot")==="D:/client-models"'), 'new model path');
    await value('document.querySelector(".modal-backdrop").click()');
    await value('document.querySelector(".deferred-models button").click()');
    await until(() => value('fixture.starts===1 && fixture.scanRoot==="D:/client-models"'), 'new root passed');
    await value('fixture.releaseScan()');
    await sleep(150);
    assert.equal(await value('fixture.engineRoot'),'D:/client-models');
    assert.equal(await value('document.querySelector(".startup-gate") === null'),true,'late scan must not replace selected root');
    assert.equal(await value('fixture.downloaded === undefined'),true);

    await cdp('Page.navigate',{url:origin+'/?present=1&checkFail&respond'});
    await until(() => value('document.querySelector("[data-retry-scan]") !== null'), 'failed scan, no engine');
    assert.match(await value('document.body.innerText'), /Test unavailable manifest/);
    assert.equal(await value('fixture.starts'),0);
    await value('document.querySelector("[data-retry-scan]").click()');
    await until(() => value('document.querySelector("[data-upscale]")?.disabled && !document.querySelector("form input")?.disabled'), 'ready but no upscaler');
    assert.match(await value('document.body.innerText'), /NanoVSR 未安装/);
    assert.equal(await value('fixture.micRequests'),0);
    await value('document.querySelector("[aria-label=输入方式] button:last-child").click()');
    await until(() => value('fixture.micRequests===1 && document.querySelector("form input") !== null'), 'no microphone returns to text');

    await cdp('Page.navigate',{url:origin+'/?present=1&respond&nano&customWork&nativeVoice'});
    await until(() => value('location.search.includes("nano") && document.querySelector("[data-upscale]")?.disabled===false'), 'optional SR available');
    assert.equal(await value('fixture.workDir'), 'D:/isolated-work', 'start engine in the chosen work directory');
    assert.deepEqual(await value('Array.from(document.querySelector("[data-native-size]").options,o=>o.value)'), ['288','384','512']);
    assert.equal(await value('document.querySelector("[data-upscale]").checked'),false);
    assert.equal(await value('document.querySelector("[data-apply-portrait]").disabled'),true);
    await value('document.querySelector("[data-upscale]").click()');
    await until(() => value('document.querySelector("[data-apply-portrait]").disabled === false'), 'pending change');
    assert.match(await value('document.querySelector("[data-current-output]").innerText'), /288 × 512/);
    assert.match(await value('document.body.innerText'), /待应用.*2×.*重载/);
    await value('document.querySelector("[data-reset-portrait]").click()');
    await until(() => value('!document.querySelector("[data-upscale]").checked && document.querySelector("[data-apply-portrait]").disabled'), 'discard settings without reload');
    await value('document.querySelector("[data-upscale]").click()');
    assert.deepEqual(await value('fixture.applied'),[]);
    await value('fixture.delayStatus = true');
    await until(() => value('typeof fixture.releaseStatus === "function"'), 'slow status before apply');
    await value('document.querySelector("[data-apply-portrait]").click()');
    await until(() => value('document.querySelector("[data-current-output]").innerText.includes("576 × 1024")'), 'actual output after apply');
    assert.deepEqual(await value('fixture.applied'),[{size:'288x2',fit:'pad'}]);
    await value('fixture.releaseStatus()');
    await sleep(150);
    assert.equal(await value('document.querySelector("[data-upscale]")?.disabled'),false,'late failure cannot revert successful portrait refresh');
    assert.equal(await value('document.querySelector("[data-apply-portrait]").disabled'),true);
    await value('const select = document.querySelector("[data-native-size]"); select.value="512"; select.dispatchEvent(new Event("change",{bubbles:true}))');
    await until(() => value('document.querySelector("[data-upscale]").disabled && !document.querySelector("[data-upscale]").checked'), 'unsupported native preset forces native only');
    await value('document.querySelector("[data-reset-portrait]").click()');
    await value('const fileInput = document.querySelector("input[type=file]"); const dt = new DataTransfer(); dt.items.add(new File(["invalid"],"bad.png",{type:"image/png"})); fileInput.files = dt.files; fileInput.dispatchEvent(new Event("change",{bubbles:true}))');
    await until(() => value('document.body.innerText.includes("无法读取图片") && document.querySelector("[data-apply-portrait]").disabled'), 'invalid thumbnail never submitted');
    await value('document.querySelector("[data-reset-portrait]").click()');
    await until(() => value('!document.body.innerText.includes("无法读取图片") && document.querySelector("[data-upscale]").checked'), 'clear invalid image');
    await value('document.querySelector("[data-upscale]").click()');
    await value('document.querySelector("form input").focus()');
    await cdp('Input.insertText',{text:'你好'});
    await cdp('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});
    await until(() => value('fixture.messages.some(m=>m.type==="text" && m.text==="你好")'), 'keyboard submission');
    assert.equal(await value('fixture.micRequests'),0,'text must not acquire microphone');
    assert.equal(await value('fixture.messages.find(m=>m.type==="start" && m.mode==="text")?.voice'),
      'Yuewen','saved UI voice must be part of the native text start even when the engine starts with Junhao');
    assert.equal(await value('document.querySelector("[data-apply-portrait]").disabled'),true,'do not interrupt active session');
    assert.equal(await value('fixture.starts'),1);
    await cdp('Page.navigate',{url:origin+'/?present=1&respond&nativeVoice&micReady'});
    await until(() => value('location.search.includes("micReady") && document.querySelector("[aria-label=输入方式] button:last-child")?.disabled===false'), 'simulated mic ready');
    await value('document.querySelector("[aria-label=输入方式] button:last-child").click()');
    await until(() => value('fixture.messages.some(m=>m.type==="start" && m.mode==="voice")'), 'native voice mode sends configuration');
    assert.equal(await value('fixture.messages.find(m=>m.type==="start" && m.mode==="voice")?.voice'),'Yuewen');
    assert.equal(await value('fixture.micRequests'),1);
    await value('document.querySelector("[aria-label=设置]").click()');
    await until(() => value('[...document.querySelectorAll(".settings-tab-btn")].some(b=>b.textContent.trim().startsWith("音色库"))'), 'voice library tab present');
    await value('[...document.querySelectorAll(".settings-tab-btn")].find(b=>b.textContent.trim().startsWith("音色库")).click()');
    for (const id of ['Junhao','Yuewen']) {
      await until(() => value('[...document.querySelectorAll(".cards-grid .lc-card")].find(c=>c.innerText.includes("ID: '+id+'"))?.querySelector("button")?.disabled===false'), 'voice library permits change');
      await value('[...document.querySelectorAll(".cards-grid .lc-card")].find(c=>c.innerText.includes("ID: '+id+'")).querySelector("button").click()');
      await until(() => value('fixture.messages.some(m=>m.type==="voice" && m.voice==="'+id+'")'), 'native voice updates without waiting for legacy HTTP');
    }
    await value('fixture.finishVoice.Yuewen(); fixture.finishVoice.Junhao()');
    await sleep(200);
    assert.deepEqual(await value('fixture.messages.filter(m=>m.type==="voice").map(m=>m.voice)'),['Junhao','Yuewen']);
    assert.equal(await value('localStorage.getItem("locavatar.voice")'),'Yuewen','late legacy response cannot restore stale voice choice');

    await cdp('Page.navigate',{url:origin+'/?present=1&engine=0'});
    await until(() => value('window.fixture?.engine === false && window.fixture.starts === 1'), 'speech starts without a video engine or video model');
    assert.equal(await value('document.querySelector(".startup-gate") === null'),true,'missing unusable video weights must not block speech');
  } finally {
    ws?.close();
    child.kill();
    server.close();
    await fs.rm(profile,{force:true,recursive:true,maxRetries:8,retryDelay:200});
  }
});
