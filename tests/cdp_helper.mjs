// Local, disposable Chromium QA sessions. Node 22+; no npm dependencies.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

export class Browser {
  constructor(socket, child) {
    this.socket=socket; this.child=child; this.next=0; this.pending=new Map(); this.listeners=new Map();
    socket.addEventListener('message', event => {
      const message=JSON.parse(event.data);
      if (message.id) {
        const pending=this.pending.get(message.id); if (!pending) return;
        clearTimeout(pending.timer); this.pending.delete(message.id);
        if (message.error) pending.reject(new Error(JSON.stringify(message.error))); else pending.resolve(message.result);
      } else for (const listener of this.listeners.get(`${message.sessionId??''}:${message.method}`)??[]) listener(message.params);
    });
    socket.addEventListener('close',()=>{for (const pending of this.pending.values()) {clearTimeout(pending.timer);pending.reject(new Error('Browser closed'));}this.pending.clear();});
  }
  static async launch() {
    const executable=process.env.NEURA_BROWSER??[
      'C:/Program Files/Google/Chrome/Application/chrome.exe',
      'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
      '/usr/bin/chromium','/usr/bin/google-chrome',
    ].find(existsSync);
    if (!executable) throw new Error('Set NEURA_BROWSER to an installed Chromium executable');
    const profile=resolve('target/browser-qa',`profile-${process.pid}-${Date.now()}`); mkdirSync(profile,{recursive:true});
    const child=spawn(executable,['--headless=new','--disable-gpu','--remote-debugging-port=0',`--user-data-dir=${profile}`,'--no-first-run','--no-default-browser-check','--autoplay-policy=no-user-gesture-required','about:blank'],{stdio:['ignore','ignore','pipe'],windowsHide:true});
    child.stderr.on('data',data=>{if(process.env.NEURA_CDP_DEBUG)process.stderr.write(data);});
    let startupError; child.on('error',error=>{startupError=error;});
    try {
      const portFile=resolve(profile,'DevToolsActivePort');
      const deadline=Date.now()+20000;
      let port,path;
      while (!port || !path) {
        if (startupError) throw startupError;
        if (child.exitCode!==null) throw new Error(`Local QA browser exited: ${child.exitCode}`);
        if (Date.now()>deadline) throw new Error('Timed out starting local QA browser');
        // Chromium can still hold its newly-created file open on Windows.
        // Existence alone does not mean the endpoint has been written/released.
        try {
          const values=readFileSync(portFile,'utf8').trim().split(/\r?\n/);
          if (/^\d+$/.test(values[0]) && values[1]?.startsWith('/devtools/')) [port,path]=values;
        } catch(error) {if(!['ENOENT','EBUSY','EPERM','EACCES'].includes(error.code))throw error;}
        if (!port || !path) await sleep(100);
      }
      const socket=new WebSocket(`ws://127.0.0.1:${port}${path}`);
      await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
      return new Browser(socket,child);
    } catch(error) {child.kill();child.stderr.destroy();throw error;}
  }
  send(method,params={},sessionId='') {
    if(this.socket.readyState!==WebSocket.OPEN)return Promise.reject(new Error('Browser connection is closed'));
    if(process.env.NEURA_CDP_DEBUG)console.error('CDP',method);
    const id=++this.next;
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{this.pending.delete(id);reject(new Error(`CDP timeout: ${method}`));},20000);
      this.pending.set(id,{resolve,reject,timer});
      this.socket.send(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})}));
    });
  }
  on(sessionId,method,callback) {
    const key=`${sessionId}:${method}`; if (!this.listeners.has(key)) this.listeners.set(key,new Set());
    this.listeners.get(key).add(callback); return ()=>this.listeners.get(key)?.delete(callback);
  }
  async newPage(viewport={width:1440,height:1000}) {
    const {targetId}=await this.send('Target.createTarget',{url:'about:blank'});
    const {sessionId}=await this.send('Target.attachToTarget',{targetId,flatten:true});
    const page=new Page(this,sessionId); await page.send('Page.enable'); await page.send('Runtime.enable'); await page.setViewport(viewport); return page;
  }
  async close() {try {await this.send('Browser.close');}catch {} this.socket.close();this.child.kill();}
}
class Page {
  constructor(browser,sessionId) {
    this.browser=browser;this.sessionId=sessionId;this.consoleErrors=[];
    browser.on(sessionId,'Runtime.exceptionThrown',event=>this.consoleErrors.push(event.exceptionDetails.exception?.description??event.exceptionDetails.text));
    browser.on(sessionId,'Runtime.consoleAPICalled',event=>{if(event.type==='error')this.consoleErrors.push(event.args.map(arg=>arg.value??arg.description??'').join(' '));});
  }
  send(method,params) {return this.browser.send(method,params,this.sessionId);}
  async setViewport({width,height,mobile=false}) {await this.send('Emulation.setDeviceMetricsOverride',{width,height,mobile,deviceScaleFactor:1});await this.send('Emulation.setTouchEmulationEnabled',{enabled:mobile});}
  async goto(url) {
    const loaded=new Promise((resolve,reject)=>{const timer=setTimeout(()=>{off();reject(new Error('Page load timed out'));},20000);const off=this.browser.on(this.sessionId,'Page.loadEventFired',()=>{clearTimeout(timer);off();resolve();});});
    await this.send('Page.navigate',{url}); await loaded;
  }
  async eval(fn,argument) {
    const expression=typeof fn==='function'?`(${fn.toString()})(${argument===undefined?'undefined':JSON.stringify(argument)})`:fn;
    const result=await this.send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,userGesture:true});
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description??result.exceptionDetails.text);
    return result.result.value;
  }
  async screenshot({path,format='png'}) {const result=await this.send('Page.captureScreenshot',{format,captureBeyondViewport:false});writeFileSync(path,Buffer.from(result.data,'base64'));}
  async wheel(deltaY,{step=240,pauseMs=35,x,y}={}) {
    if(!Number.isFinite(deltaY)||!Number.isFinite(step)||step<=0)throw new Error('Wheel delta and positive step must be finite');
    const center=await this.eval(()=>({x:innerWidth/2,y:innerHeight/2}));
    const position={x:x??center.x,y:y??center.y};
    await this.send('Input.dispatchMouseEvent',{type:'mouseMoved',...position});
    let remaining=deltaY;
    while(remaining!==0){const amount=Math.sign(remaining)*Math.min(Math.abs(remaining),step);await this.send('Input.dispatchMouseEvent',{type:'mouseWheel',...position,deltaX:0,deltaY:amount});remaining-=amount;if(pauseMs>0)await sleep(pauseMs);}
  }
}
